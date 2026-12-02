//! Experimental first-pass Nemotron target scorer. The helper supplies final
//! prompt + draft embeddings and consumes greedy next-token IDs over pipes.
use anyhow::{Context, Result, bail, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{cell::RefCell, collections::HashMap, fs, io, path::Path, ptr::NonNull, time::Instant};

mod cache;
mod encoder;
mod expert_replay;
mod mlx_dense;
mod prefix;
mod resident;
mod routed;
mod scratch_arena;

use crate::blocked_bank;
use cache::{Cache, Layer, Mamba, Window};
use encoder::Encoder;
use scratch_arena::ScratchArena;

type Metal<T> = Retained<ProtocolObject<T>>;
type Buffer = Metal<dyn MTLBuffer>;

const BLOCKS_PER_COMMAND: usize = 4;

fn terminal_expert_banks(
    requested: bool,
    concurrent_arena: bool,
    replay: Option<&expert_replay::Replay>,
) -> bool {
    requested && concurrent_arena && replay.is_none()
}

enum BlockState<'a> {
    Fresh,
    Cached(&'a mut Layer),
    FixedPrefix(&'a prefix::Boundary, Option<usize>),
}

struct Submission {
    command: Metal<dyn MTLCommandBuffer>,
    profile: Option<(f64, usize)>,
}

impl Submission {
    fn check(&self) -> Result<()> {
        if let Some(error) = self.command.error() {
            bail!("Metal command failed: {error}");
        }
        Ok(())
    }

    fn log(&self, stage: &str) {
        if let Some((submit_ms, allocated_bytes)) = self.profile {
            let gpu_ms = (self.command.GPUEndTime() - self.command.GPUStartTime()) * 1000.0;
            eprintln!(
                "[nvr1] {stage} submit_ms={submit_ms:.3} gpu_ms={gpu_ms:.3} allocated_bytes={allocated_bytes}"
            );
        }
    }
}

const ROUTED_SCALE_VALUES: usize = 128 * 256;
const ROUTED_SCALE_BYTES: usize = ROUTED_SCALE_VALUES * size_of::<f32>();

struct Verifier {
    device: Metal<dyn MTLDevice>,
    queue: Metal<dyn MTLCommandQueue>,
    pipelines: HashMap<String, Metal<dyn MTLComputePipelineState>>,
    weights: HashMap<String, Buffer>,
    blocked_experts: bool,
    blocks: Vec<u8>,
    profile: bool,
    concurrent: bool,
    expert_waves: bool,
    parallel_routing: bool,
    static_tile_descriptors: bool,
    fused_routed_activation: bool,
    prune_last_expert: bool,
    terminal_scan_vector: bool,
    scratch_arena: Option<RefCell<ScratchArena>>,
    reuse_expert_scratch: bool,
    silu_tables: Option<[Buffer; 2]>,
    routed_scale_tables: Vec<Option<[Buffer; 2]>>,
    packed_projections: HashMap<String, [Buffer; 3]>,
    packed_attention: bool,
    mlx_dense: Option<mlx_dense::Dense>,
    expert_replay: Option<expert_replay::Replay>,
}
fn size(x: usize, y: usize, z: usize) -> MTLSize {
    MTLSize {
        width: x,
        height: y,
        depth: z,
    }
}
fn fuse_routed_activation(mut source: String) -> Result<String> {
    // Preserve the BF16 projection round before applying the old relu2 math.
    const ACTIVATE: &str = r#"
      {
        using OutputTile = NAXTile<AccumType, TM, TN>;
        STEEL_PRAGMA_UNROLL
        for (short frag_idx = 0; frag_idx < OutputTile::kNumFrags; ++frag_idx) {
          STEEL_PRAGMA_UNROLL
          for (short element = 0; element < OutputTile::kElemsPerFrag; ++element) {
            float v = max(float(bfloat(Dtile.val_frags[frag_idx][element])), 0.f);
            Dtile.val_frags[frag_idx][element] = v * v;
          }
        }
      }
"#;
    // The small register tile and staged dense tile have separate epilogues.
    for (anchor, offset) in [
        ("      });\n      if (sgp_sm == SM) {", "      });\n".len()),
        ("      // Store results to device memory\n", 0),
    ] {
        let mut matches = source.match_indices(anchor);
        let (start, _) = matches
            .next()
            .context("missing routed projection epilogue")?;
        ensure!(
            matches.next().is_none(),
            "ambiguous routed projection epilogue"
        );
        source.insert_str(start + offset, ACTIVATE);
    }
    Ok(source)
}

impl Verifier {
    fn buffer(&self, bytes: &[u8]) -> Result<Buffer> {
        ensure!(!bytes.is_empty(), "empty input buffer");
        // Metal copies this byte slice while it is borrowed.
        unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .context("Metal input allocation")
    }
    fn scratch(&self, bytes: usize) -> Result<Buffer> {
        self.scratch_output(bytes, None)
    }
    fn scratch_output(&self, bytes: usize, expert_slot: Option<usize>) -> Result<Buffer> {
        let allocate = || {
            self.device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .context("Metal scratch allocation")
        };
        match &self.scratch_arena {
            Some(arena) => arena.borrow_mut().allocate(bytes, expert_slot, allocate),
            None => allocate(),
        }
    }
    fn new(dir: &Path, cached: bool, expert_replay: Option<expert_replay::Replay>) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("Metal unavailable")?;
        ensure!(
            device.name().to_string() == "Apple M5 Max",
            "requires Apple M5 Max"
        );
        let queue = device.newCommandQueue().context("Metal queue")?;
        let blocks = fs::read(dir.join("blocks"))?;
        ensure!(
            blocks == b"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "unsupported block layout"
        );
        if let Some(replay) = &expert_replay {
            replay.validate_layer(&blocks)?;
        }
        let packed = std::env::var_os("NEMO_RUST_VERIFIER_PACKED_SHARED");
        let packed_attention = packed
            .as_ref()
            .is_some_and(|dir| Path::new(dir).join("attention").is_file());
        let mlx_dense = std::env::var_os("NEMO_RUST_VERIFIER_MLX_METALLIB")
            .map(|path| {
                mlx_dense::Dense::load(
                    &device,
                    Path::new(&path),
                    packed.is_some(),
                    packed_attention,
                )
            })
            .transpose()?;
        let concurrent =
            std::env::var_os("NEMO_RUST_VERIFIER_CONCURRENT").is_some_and(|value| value == "1");
        let fixed_prefix = !cached
            && concurrent
            && packed_attention
            && std::env::var_os("NEMO_RUST_VERIFIER_PREFIX_EMBEDDINGS").is_some();
        let build_silu_tables = fixed_prefix
            && std::env::var_os("NEMO_RUST_VERIFIER_SILU_TABLE").is_some_and(|value| value == "1");
        let fc1 = fs::read_to_string(dir.join("1856.metal"))?;
        let fc2 = fs::read_to_string(dir.join("2688.metal"))?;
        let request_routed_scale_tables = fixed_prefix
            && std::env::var_os("NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT")
                .is_some_and(|value| value == "1");
        let lut_sources = if request_routed_scale_tables {
            routed::scale_lut_sources(&fc1, &fc2)?
        } else {
            None
        };
        let build_routed_scale_tables = lut_sources.is_some();
        let parallel_routing = fixed_prefix
            && std::env::var_os("NEMO_RUST_VERIFIER_PARALLEL_ROUTING")
                .is_some_and(|value| value == "1");
        let static_tile_descriptors = parallel_routing
            && build_routed_scale_tables
            && std::env::var_os("NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS")
                .is_some_and(|value| value == "1");
        let blocked_experts = blocked_bank::requested();
        ensure!(
            !blocked_experts || expert_replay.is_none(),
            "N8 bank cannot export canonical row-major expert weights"
        );
        let mut this = Self {
            device,
            queue,
            pipelines: HashMap::new(),
            weights: HashMap::new(),
            blocked_experts,
            blocks,
            mlx_dense,
            expert_replay,
            packed_projections: HashMap::new(),
            packed_attention,
            profile: std::env::var_os("NEMO_RUST_VERIFIER_PROFILE").is_some(),
            concurrent,
            expert_waves: std::env::var_os("NEMO_RUST_VERIFIER_EXPERT_WAVES")
                .is_some_and(|value| value == "1"),
            parallel_routing,
            static_tile_descriptors,
            fused_routed_activation: fixed_prefix
                && std::env::var_os("NEMO_RUST_VERIFIER_FUSE_ROUTED_ACTIVATION")
                    .is_some_and(|value| value == "1"),
            prune_last_expert: std::env::var_os("NEMO_RUST_VERIFIER_PRUNE_LAST_EXPERT")
                .is_some_and(|value| value == "1"),
            terminal_scan_vector: std::env::var_os("NEMO_RUST_VERIFIER_TERMINAL_SCAN")
                .is_some_and(|value| value == "vector"),
            scratch_arena: (fixed_prefix
                && std::env::var_os("NEMO_RUST_VERIFIER_SCRATCH_ARENA")
                    .is_some_and(|value| value == "1"))
            .then(|| RefCell::new(ScratchArena::new())),
            reuse_expert_scratch: std::env::var_os(
                "NEMO_RUST_VERIFIER_TERMINAL_EXPERT_SCRATCH_BANKS",
            )
            .is_some_and(|value| value == "1"),
            silu_tables: None,
            routed_scale_tables: Vec::new(),
        };
        if this.terminal_scan_vector {
            eprintln!("[nvr-scan] terminal kernel=scan_terminal_vector");
        }
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        options.setMathMode(MTLMathMode::Safe);
        let fused_fc1 = this
            .fused_routed_activation
            .then(|| fuse_routed_activation(fc1.clone()))
            .transpose()?
            .map(|source| (source, "project:fc1_fused"));
        if fused_fc1.is_some() {
            eprintln!("[nvr1] routed activation fused");
        }
        let verify = include_str!("verify.metal");
        let parallel_routing = this
            .parallel_routing
            .then(|| routed::parallel_source(verify))
            .transpose()?
            .map(|source| (source, "route:route_parallel bucket:bucket_parallel"));
        if parallel_routing.is_some() {
            eprintln!("[nvr1] parallel expert routing enabled");
        }
        let mut descriptor_pipelines = None;
        let lut_pipelines = if let Some([lut_fc1, lut_fc2]) = lut_sources {
            let lut_fc1 = if this.fused_routed_activation {
                fuse_routed_activation(lut_fc1)?
            } else {
                lut_fc1
            };
            let lut_fc1 = if this.parallel_routing {
                eprintln!("[nvr1] mapped FC1 input enabled");
                routed::mapped_fc1_source(lut_fc1)?
            } else {
                lut_fc1
            };
            if static_tile_descriptors {
                descriptor_pipelines = Some([
                    (
                        include_str!("routed-bucket-descriptors.metal").to_owned(),
                        "bucket_descriptors",
                    ),
                    (
                        routed::descriptor_source(lut_fc1.clone())?,
                        "project:fc1_lut_descriptors",
                    ),
                    (
                        routed::descriptor_source(lut_fc2.clone())?,
                        "project:fc2_lut_descriptors",
                    ),
                ]);
                eprintln!("[nvr1] static tile descriptors enabled");
            }
            Some([
                (lut_fc1, "project:fc1_lut build_routed_scale_lut"),
                (lut_fc2, "project:fc2_lut"),
            ])
        } else {
            None
        };
        for (source, names) in [
            (
                verify.to_owned(),
                "linear norm convolution convolution_silu_table build_silu_tables scan_parameters scan scan_terminal_vector keep_history append_kv gate_norm gate_norm_silu_table attention route bucket pack packed_source_offsets combine relu2 residual greedy copy_tail cast_f32 scale_bf16",
            ),
            (fc1, "project:fc1"),
            (fc2, "project:fc2"),
        ]
        .into_iter()
        .chain(fused_fc1)
        .chain(parallel_routing)
        .chain(lut_pipelines.into_iter().flatten())
        .chain(descriptor_pipelines.into_iter().flatten())
        {
            let source = if this.blocked_experts && names.starts_with("project:") {
                blocked_bank::shader(source)?
            } else {
                source
            };
            let lib = this
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for entry in names.split_whitespace() {
                let (name, key) = entry.split_once(':').unwrap_or((entry, entry));
                if !build_silu_tables
                    && matches!(
                        name,
                        "build_silu_tables" | "convolution_silu_table" | "gate_norm_silu_table"
                    )
                {
                    continue;
                }
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .context("missing Metal function")?;
                let p = this
                    .device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if let Some(replay) = &mut this.expert_replay
                    && matches!(key.split('_').next(), Some("fc1" | "fc2"))
                {
                    replay.record_source(key, &source);
                }
                this.pipelines.insert(key.into(), p);
            }
        }
        // Validate each expected buffer size before it can enter a GPU dispatch.
        let mut entries = vec![
            ("final_norm".into(), 2688 * 2),
            ("head".into(), 131072 * 2688 * 2),
        ];
        for (i, kind) in this.blocks.iter().enumerate() {
            let mut add = |key: &str, n| entries.push((format!("{i}.{key}"), n));
            add("norm", 2688 * 2);
            match kind {
                b'M' => {
                    for (key, n) in [
                        ("conv", 6144 * 4),
                        ("bias", 6144),
                        ("dt", 64),
                        ("a", 64),
                        ("skip", 64),
                        ("gate_norm", 4096),
                        ("in", 10304 * 2688),
                        ("out", 2688 * 4096),
                    ] {
                        add(key, n * 2);
                    }
                }
                b'*' => {
                    for (key, n) in [
                        ("q", 4096 * 2688),
                        ("k", 256 * 2688),
                        ("v", 256 * 2688),
                        ("o", 2688 * 4096),
                    ] {
                        add(key, n * 4);
                        add(&format!("{key}.scale"), 4);
                    }
                }
                b'E' => {
                    add("router", 128 * 2688 * 4);
                    add("correction", 128 * 4);
                    for key in ["up", "down"] {
                        add(key, 3712 * 2688 * 4);
                        add(&format!("{key}.scale"), 4);
                    }
                    for key in ["fc1", "fc2"] {
                        add(key, 128 * 2688 * 1856 / 2);
                        add(&format!("{key}.scales"), 128 * 2688 * 1856 / 16);
                        add(&format!("{key}.factor"), 128 * 4);
                    }
                }
                _ => unreachable!(),
            }
        }
        if let Some(packed) = packed {
            ensure!(
                this.mlx_dense.is_some(),
                "packed NVFP4 requires the MLX metallib"
            );
            let packed = Path::new(&packed);
            ensure!(
                fs::read(packed.join("source.json"))? == fs::read(dir.join("source.json"))?,
                "packed shared projections and base bank must come from the same checkpoint"
            );
            for (i, kind) in this.blocks.iter().enumerate() {
                let keys: &[&str] = match *kind {
                    b'E' => &["up", "down"],
                    b'*' if packed_attention => &["q", "k", "v", "o"],
                    _ => &[],
                };
                for key in keys {
                    let elements = match *key {
                        "k" | "v" => 256 * 2688,
                        "q" | "o" => 4096 * 2688,
                        _ => 3712 * 2688,
                    };
                    let key = format!("{i}.{key}");
                    let load = |extension, bytes| {
                        let file = packed.join(format!("{key}.{extension}"));
                        let data = fs::read(&file).with_context(|| file.display().to_string())?;
                        ensure!(
                            data.len() == bytes,
                            "invalid packed weight {}",
                            file.display()
                        );
                        this.buffer(&data)
                    };
                    this.packed_projections.insert(
                        key.clone(),
                        [
                            load("w", elements / 2)?,
                            load("scales", elements / 16)?,
                            load("global", 4)?,
                        ],
                    );
                }
            }
        }
        let (mut blocked_count, mut blocked_bytes) = (0usize, 0usize);
        let mut pack_time = std::time::Duration::ZERO;
        for (key, len) in entries {
            let path = dir.join(&key);
            ensure!(
                fs::metadata(&path).with_context(|| key.clone())?.len() == len as u64,
                "invalid weight {key}"
            );
            let raw = fs::read(path)?;
            let buffer = match this
                .blocked_experts
                .then(|| blocked_bank::Layout::for_key(&key))
                .flatten()
            {
                Some(layout) => {
                    let start = Instant::now();
                    let out = layout.write(&this.device, &raw)?;
                    pack_time += start.elapsed();
                    blocked_count += 1;
                    blocked_bytes += raw.len();
                    out
                }
                None => this.buffer(&raw)?,
            };
            this.weights.insert(key, buffer);
        }
        if this.blocked_experts {
            ensure!(
                blocked_count == this.blocks.iter().filter(|&&kind| kind == b'E').count() * 4,
                "not every routed projection was replaced exactly once"
            );
            eprintln!(
                "[shared-expert-n8] buffers={blocked_count} bytes={blocked_bytes} repack_ms={:.3}",
                pack_time.as_secs_f64() * 1000.0,
            );
        }
        this.weights
            .insert("one".into(), this.buffer(&1f32.to_le_bytes())?);
        if build_silu_tables {
            this.silu_tables = Some(this.build_silu_tables()?);
            eprintln!("[nvr1] legacy SiLU tables ready");
        }
        if build_routed_scale_tables {
            let started = Instant::now();
            this.routed_scale_tables = this.build_routed_scale_tables()?;
            let tables = this.routed_scale_tables.iter().flatten().count() * 2;
            eprintln!(
                "[nvr1] routed scale LUT ready tables={tables} bytes={} startup_ms={:.3}",
                tables * ROUTED_SCALE_BYTES,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(this)
    }

    fn build_routed_scale_tables(&self) -> Result<Vec<Option<[Buffer; 2]>>> {
        let mut tables = Vec::with_capacity(self.blocks.len());
        for &kind in &self.blocks {
            tables.push(if kind == b'E' {
                Some([
                    self.scratch(ROUTED_SCALE_BYTES)?,
                    self.scratch(ROUTED_SCALE_BYTES)?,
                ])
            } else {
                None
            });
        }
        let (_, submission) = self.submit(false, |enc| {
            for (i, tables) in tables.iter().enumerate() {
                if let Some([up, down]) = tables {
                    for (key, table) in [("fc1", up), ("fc2", down)] {
                        let factors = &self.weights[&format!("{i}.{key}.factor")];
                        self.run(
                            enc,
                            "build_routed_scale_lut",
                            (&[factors, table], &[1]),
                            &[],
                            size(ROUTED_SCALE_VALUES, 1, 1),
                            size(128, 1, 1),
                        );
                    }
                }
            }
            Ok(())
        })?;
        submission.command.waitUntilCompleted();
        submission.check()?;
        Ok(tables)
    }

    fn build_silu_tables(&self) -> Result<[Buffer; 2]> {
        let values = 1 << 16;
        let conv = self.scratch(values * 2)?;
        let gate = self.scratch(values * 4)?;
        let (_, submission) = self.submit(false, |e| {
            self.run(
                e,
                "build_silu_tables",
                (&[&conv, &gate], &[0, 1]),
                &[],
                size(values, 1, 1),
                size(128, 1, 1),
            );
            Ok(())
        })?;
        submission.command.waitUntilCompleted();
        submission.check()?;
        Ok([conv, gate])
    }

    fn run(
        &self,
        enc: &Encoder,
        name: &str,
        (bufs, writes): (&[&Buffer], &[usize]),
        params: &[u32],
        grid: MTLSize,
        group: MTLSize,
    ) {
        enc.setComputePipelineState(&self.pipelines[name]);
        for (i, b) in bufs.iter().enumerate() {
            unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) }
        }
        if !params.is_empty() {
            unsafe {
                enc.setBytes_length_atIndex(
                    NonNull::new(params.as_ptr().cast_mut().cast()).unwrap(),
                    std::mem::size_of_val(params),
                    bufs.len(),
                )
            }
        }
        enc.prepare(bufs, writes);
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
    }
    fn packed_weights(&self, key: &str, rows: usize) -> Option<&[Buffer; 3]> {
        // Match MLX's wide-vector path and the row range in which both
        // shared matrices use one NAX K partition. Attention K/V may split K.
        if rows > 128 || (2..25).contains(&rows) {
            self.packed_projections.get(key)
        } else {
            None
        }
    }

    fn cast_packed(&self, e: &Encoder, x: &Buffer, rows: usize, width: usize) -> Result<Buffer> {
        let input = self.scratch(rows * width * 4)?;
        self.run(
            e,
            "cast_f32",
            (&[x, &input], &[1]),
            &[],
            size(rows * width, 1, 1),
            size(128, 1, 1),
        );
        Ok(input)
    }

    fn multiply_packed(
        &self,
        e: &Encoder,
        input: &Buffer,
        [weight, scales, _]: &[Buffer; 3],
        [rows, plan_rows, inputs, columns]: [usize; 4],
    ) -> Result<Buffer> {
        let projected = self.scratch(rows * columns * 4)?;
        let dense = self.mlx_dense.as_ref().expect("packed NVFP4 requires MLX");
        let partitions = if rows >= 25 {
            mlx_dense::quantized_split_k(plan_rows, inputs, columns)
        } else {
            1
        };
        if partitions > 1 {
            let intermediate = self.scratch(partitions * rows * columns * 4)?;
            dense.split_projection(
                e,
                [input, weight, scales, &intermediate, &projected],
                [rows, inputs, columns, partitions],
            );
        } else {
            dense.shared_projection(
                e,
                [input, weight, scales, &projected],
                [rows, inputs, columns],
            );
        }
        Ok(projected)
    }

    fn store_packed(&self, e: &Encoder, [projected, factor, out]: [&Buffer; 3], elements: usize) {
        self.run(
            e,
            "scale_bf16",
            (&[projected, factor, out], &[2]),
            &[],
            size(elements, 1, 1),
            size(128, 1, 1),
        );
    }

    fn activate_experts(&self, e: &Encoder, x: &Buffer, elements: usize) {
        self.run(
            e,
            "relu2",
            (&[x], &[0]),
            &[],
            size(elements, 1, 1),
            size(128, 1, 1),
        );
    }

    fn linear(
        &self,
        e: &Encoder,
        x: &Buffer,
        key: &str,
        r: usize,
        k: usize,
        n: usize,
    ) -> Result<Buffer> {
        self.linear_for_shape(e, x, key, k, n, [r, r])
    }

    fn linear_for_shape(
        &self,
        e: &Encoder,
        x: &Buffer,
        key: &str,
        k: usize,
        n: usize,
        [r, plan_rows]: [usize; 2],
    ) -> Result<Buffer> {
        let out = self.scratch(r * n * 2)?;
        if let Some(weights) = self.packed_weights(key, plan_rows) {
            let input = self.cast_packed(e, x, r, k)?;
            let projected = self.multiply_packed(e, &input, weights, [r, plan_rows, k, n])?;
            self.store_packed(e, [&projected, &weights[2], &out], r * n);
            return Ok(out);
        }
        let scale = self.weights.get(&format!("{key}.scale"));
        if r > 1
            && scale.is_none()
            && let Some(dense) = &self.mlx_dense
        {
            dense.dispatch(&self.device, e, [x, &self.weights[key], &out], [r, k, n])?;
            return Ok(out);
        }
        e.setComputePipelineState(&self.pipelines["linear"]);
        let params = [r as u32, k as u32, n as u32, scale.is_some() as u32];
        unsafe {
            for (i, b) in [
                (0, x),
                (1, &self.weights[key]),
                (2, &out),
                (4, scale.unwrap_or(&self.weights["one"])),
            ] {
                e.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            e.setBytes_length_atIndex(NonNull::from(&params).cast(), 16, 3);
        }
        e.prepare(
            &[
                x,
                &self.weights[key],
                &out,
                scale.unwrap_or(&self.weights["one"]),
            ],
            &[2],
        );
        e.dispatchThreadgroups_threadsPerThreadgroup(size(n / 8, r.div_ceil(8), 1), size(32, 1, 1));
        Ok(out)
    }
    fn submit<T>(
        &self,
        concurrent: bool,
        work: impl FnOnce(&Encoder) -> Result<T>,
    ) -> Result<(T, Submission)> {
        self.submit_labeled(concurrent, None, work)
    }
    fn submit_labeled<T>(
        &self,
        concurrent: bool,
        label: Option<&NSString>,
        work: impl FnOnce(&Encoder) -> Result<T>,
    ) -> Result<(T, Submission)> {
        autoreleasepool(|_| {
            let started = self.profile.then(Instant::now);
            let command = self.queue.commandBuffer().context("command buffer")?;
            if let Some(label) = label {
                command.setLabel(Some(label));
            }
            let metal_encoder = if concurrent {
                command.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            } else {
                command.computeCommandEncoder()
            }
            .context("encoder")?;
            if let Some(label) = label {
                metal_encoder.setLabel(Some(label));
            }
            let encoder = Encoder::new(metal_encoder, concurrent);
            let value = work(&encoder)?;
            encoder.endEncoding();
            command.commit();
            let profile = started.map(|started| {
                (
                    started.elapsed().as_secs_f64() * 1000.0,
                    self.device.currentAllocatedSize(),
                )
            });
            Ok((value, Submission { command, profile }))
        })
    }
    fn run_expert_projection(
        &self,
        encoder: &Encoder,
        pipeline: &str,
        [input, weights, scales, factors, schedule, output]: [&Buffer; 6],
        source_offsets: Option<&Buffer>,
        geometry: expert_replay::Geometry,
    ) {
        let buffers = [
            input,
            weights,
            scales,
            factors,
            schedule,
            output,
            source_offsets.unwrap_or(input),
        ];
        let count = if source_offsets.is_some() { 7 } else { 6 };
        self.run(
            encoder,
            pipeline,
            (&buffers[..count], &[5]),
            &[geometry.rows as u32],
            geometry.grid(),
            geometry.group(),
        );
    }
    fn block(
        &self,
        e: &Encoder,
        hidden: &Buffer,
        i: usize,
        [r, plan_rows]: [usize; 2],
        window: Window,
        state: BlockState<'_>,
    ) -> Result<Buffer> {
        let w = |key: &str| &self.weights[&format!("{i}.{key}")];
        let (layer, boundary, expert_slot) = match state {
            BlockState::Fresh => (None, None, None),
            BlockState::Cached(layer) => (Some(layer), None, None),
            BlockState::FixedPrefix(boundary, expert_slot) => (None, Some(boundary), expert_slot),
        };
        let linear = |x: &Buffer, key: &str, k, n| {
            self.linear_for_shape(e, x, &format!("{i}.{key}"), k, n, [r, plan_rows])
        };
        let x = self.scratch(r * 2688 * 2)?;
        self.run(
            e,
            "norm",
            (&[hidden, w("norm"), &x], &[2]),
            &[2688],
            size(r * 672, 1, 1),
            size(672, 1, 1),
        );
        let y = match self.blocks[i] {
            b'M' => {
                let hold = match layer {
                    Some(Layer::Mamba(slot)) => Some(slot),
                    _ => None,
                };
                let mut initial = None;
                let mut history = None;
                let dummy = &self.weights["one"];
                let state_bytes = 64 * 64 * 128 * 4;
                if let Some(prefix::Boundary::Mamba {
                    state,
                    history: stored,
                }) = boundary
                {
                    initial = Some(state.clone());
                    history = Some(stored.clone());
                } else if let Some(prior) = hold.as_deref().and_then(Option::as_ref) {
                    initial = if !window.rejected {
                        Some(prior.end.clone())
                    } else if window.keep == 0 {
                        prior.initial.clone()
                    } else {
                        let state = self.scratch(state_bytes)?;
                        self.run(
                            e,
                            "scan",
                            (
                                &[
                                    &prior.convolution,
                                    &prior.scan_parameters,
                                    w("skip"),
                                    dummy,
                                    prior.initial.as_ref().unwrap_or(dummy),
                                    &state,
                                ],
                                &[5],
                            ),
                            &[
                                window.keep as u32,
                                u32::from(prior.initial.is_some()),
                                0,
                                1,
                                prior.convolution_rows,
                            ],
                            size(32, 64, 64),
                            size(32, 8, 1),
                        );
                        Some(state)
                    };
                    let tail = self.scratch(3 * 6144 * 2)?;
                    self.run(
                        e,
                        "keep_history",
                        (&[&prior.history, &prior.projection, &tail], &[2]),
                        &[window.keep as u32],
                        size(6144, 3, 1),
                        size(64, 1, 1),
                    );
                    history = Some(tail);
                }
                let projected = linear(&x, "in", 2688, 10304)?;
                let conv = self.scratch(r * 6144 * 2)?;
                let silu_tables = self
                    .silu_tables
                    .as_ref()
                    .filter(|_| e.is_concurrent() && boundary.is_some() && hold.is_none());
                let convolution = [
                    &projected,
                    w("conv"),
                    w("bias"),
                    &conv,
                    history.as_ref().unwrap_or(dummy),
                ];
                let params = [u32::from(history.is_some()), r as u32];
                if let Some([table, _]) = silu_tables {
                    let [x, weights, bias, output, history] = convolution;
                    self.run(
                        e,
                        "convolution_silu_table",
                        (&[x, weights, bias, output, history, table], &[3]),
                        &params,
                        size(6144, r, 1),
                        size(64, 1, 1),
                    );
                } else {
                    self.run(
                        e,
                        "convolution",
                        (&convolution, &[3]),
                        &params,
                        size(6144, r, 1),
                        size(64, 1, 1),
                    );
                }
                let scan_parameters = self.scratch(r * 64 * 8)?;
                self.run(
                    e,
                    "scan_parameters",
                    (&[&projected, w("a"), w("dt"), &scan_parameters], &[3]),
                    &[],
                    size(64, r, 1),
                    size(64, 1, 1),
                );
                let scan = self.scratch(r * 4096 * 2)?;
                let end = hold
                    .is_some()
                    .then(|| self.scratch(state_bytes))
                    .transpose()?;
                let scan_kernel = if self.terminal_scan_vector && hold.is_none() {
                    "scan_terminal_vector"
                } else {
                    "scan"
                };
                self.run(
                    e,
                    scan_kernel,
                    (
                        &[
                            &conv,
                            &scan_parameters,
                            w("skip"),
                            &scan,
                            initial.as_ref().unwrap_or(dummy),
                            end.as_ref().unwrap_or(dummy),
                        ],
                        if end.is_some() { &[3, 5] } else { &[3] },
                    ),
                    &[
                        r as u32,
                        u32::from(initial.is_some()),
                        1,
                        u32::from(end.is_some()),
                        r as u32,
                    ],
                    size(32, 64, 64),
                    size(32, 8, 1),
                );
                let gate = self.scratch(r * 4096 * 2)?;
                if let Some([_, table]) = silu_tables {
                    self.run(
                        e,
                        "gate_norm_silu_table",
                        (&[&scan, &projected, w("gate_norm"), &gate, table], &[3]),
                        &[],
                        size(8 * 32, r, 1),
                        size(32, 1, 1),
                    );
                } else {
                    self.run(
                        e,
                        "gate_norm",
                        (&[&scan, &projected, w("gate_norm"), &gate], &[3]),
                        &[],
                        size(8 * 32, r, 1),
                        size(32, 1, 1),
                    );
                }
                let output = linear(&gate, "out", 4096, 2688)?;
                if let Some(slot) = hold {
                    *slot = Some(Mamba {
                        projection: projected,
                        convolution: conv,
                        convolution_rows: r as u32,
                        scan_parameters,
                        history: history.map_or_else(|| self.buffer(&[0; 3 * 6144 * 2]), Ok)?,
                        initial,
                        end: end.expect("state allocated for cached pass"),
                    });
                }
                output
            }
            b'*' => {
                let q = linear(&x, "q", 2688, 4096)?;
                let k = linear(&x, "k", 2688, 256)?;
                let v = linear(&x, "v", 2688, 256)?;
                let (keys, values) = if let Some(prefix::Boundary::Attention { keys, values }) =
                    boundary
                {
                    let request_keys = self.scratch((r + window.prefix) * 256 * 2)?;
                    let request_values = self.scratch((r + window.prefix) * 256 * 2)?;
                    for (key, value, start, count) in
                        [(keys, values, 0, window.prefix), (&k, &v, window.prefix, r)]
                    {
                        self.run(
                            e,
                            "append_kv",
                            (&[key, value, &request_keys, &request_values], &[2, 3]),
                            &[start as u32],
                            size(count * 256, 1, 1),
                            size(64, 1, 1),
                        );
                    }
                    (request_keys, request_values)
                } else if let Some(Layer::Attention(slot)) = layer {
                    if slot.is_none() {
                        *slot = Some((self.scratch(512 * 256 * 2)?, self.scratch(512 * 256 * 2)?));
                    }
                    let (keys, values) = slot.as_ref().expect("attention cache allocated");
                    self.run(
                        e,
                        "append_kv",
                        (&[&k, &v, keys, values], &[2, 3]),
                        &[window.prefix as u32],
                        size(r * 256, 1, 1),
                        size(64, 1, 1),
                    );
                    (keys.clone(), values.clone())
                } else {
                    (k, v)
                };
                let att = self.scratch(r * 4096 * 2)?;
                self.run(
                    e,
                    "attention",
                    (&[&q, &keys, &values, &att], &[3]),
                    &[window.prefix as u32],
                    size(32 * 32, r, 1),
                    size(32, 1, 1),
                );
                linear(&att, "o", 4096, 2688)?
            }
            b'E' => {
                let replay = self
                    .expert_replay
                    .as_ref()
                    .filter(|replay| replay.active(i));
                let shared_weights = if self.expert_waves && e.is_concurrent() {
                    self.packed_weights(&format!("{i}.up"), plan_rows)
                        .zip(self.packed_weights(&format!("{i}.down"), plan_rows))
                } else {
                    None
                };
                // Interleave independent shared and routed operations. The
                // first producer/consumer conflict opens each new encoder epoch.
                let shared_input = shared_weights
                    .map(|_| self.cast_packed(e, &x, r, 2688))
                    .transpose()?;
                let fixed_prefix = boundary.is_some() && e.is_concurrent();
                let (route, bucket, bucket_width) = if fixed_prefix && self.parallel_routing {
                    ("route_parallel", "bucket_parallel", 128 * 32)
                } else {
                    ("route", "bucket", 128)
                };
                let tables = if fixed_prefix {
                    self.routed_scale_tables.get(i).and_then(Option::as_ref)
                } else {
                    None
                };
                let descriptors = self.static_tile_descriptors
                    && tables.is_some()
                    && routed::descriptor_geometry(plan_rows, r);
                let rows = r * 6;
                let ids = self.scratch(rows * 4)?;
                let scores = self.scratch(rows * 4)?;
                // The descriptor writer owns floor(rows / 32) + 128 slots.
                // Reuse the existing binding and arena ordinal in both modes.
                let schedule_bytes = if descriptors {
                    (rows / 32 + 128) * 4
                } else {
                    512
                };
                let schedule = self.scratch(schedule_bytes)?;
                let inverse = self.scratch(rows * 4)?;
                self.run(
                    e,
                    route,
                    (&[&x, w("router"), w("correction"), &ids, &scores], &[3, 4]),
                    &[],
                    size(r * 128, 1, 1),
                    size(128, 1, 1),
                );
                let shared_projected = shared_weights
                    .zip(shared_input.as_ref())
                    .map(|((up, _), input)| {
                        self.multiply_packed(e, input, up, [r, plan_rows, 2688, 3712])
                    })
                    .transpose()?;
                self.run(
                    e,
                    if descriptors {
                        "bucket_descriptors"
                    } else {
                        bucket
                    },
                    (&[&ids, &schedule, &inverse], &[1, 2]),
                    &[rows as u32],
                    size(bucket_width, 1, 1),
                    size(32, 1, 1),
                );
                let shared_hidden = if let Some(((up, _), projected)) =
                    shared_weights.zip(shared_projected.as_ref())
                {
                    let hidden = self.scratch(r * 3712 * 2)?;
                    self.store_packed(e, [projected, &up[2], &hidden], r * 3712);
                    Some(hidden)
                } else {
                    None
                };
                let mapped = tables.is_some() && self.parallel_routing;
                let prepared = if mapped {
                    let offsets = self.scratch(rows * size_of::<u32>())?;
                    self.run(
                        e,
                        "packed_source_offsets",
                        (&[&inverse, &offsets], &[1]),
                        &[],
                        size(rows, 1, 1),
                        size(64, 1, 1),
                    );
                    offsets
                } else {
                    let packed = self.scratch(rows * 2688 * 2)?;
                    self.run(
                        e,
                        "pack",
                        (&[&x, &inverse, &packed], &[2]),
                        &[],
                        size(2688, rows, 1),
                        size(64, 1, 1),
                    );
                    packed
                };
                let fused = self.fused_routed_activation && fixed_prefix;
                let project =
                    |key: &'static str,
                     pipeline: &'static str,
                     inp: &Buffer,
                     source_offsets: Option<&Buffer>,
                     n: usize,
                     table: Option<&Buffer>|
                     -> Result<(Buffer, Option<expert_replay::Projection>)> {
                        let weights = [
                            w(key),
                            w(&format!("{key}.scales")),
                            table.unwrap_or_else(|| w(&format!("{key}.factor"))),
                        ];
                        let slot = expert_slot.map(|first| first + (key == "fc2") as usize);
                        let out = self.scratch_output(rows * n * 2, slot)?;
                        let geometry = expert_replay::Geometry { rows, columns: n };
                        self.run_expert_projection(
                            e,
                            pipeline,
                            [inp, weights[0], weights[1], weights[2], &schedule, &out],
                            source_offsets,
                            geometry,
                        );
                        let projection = if replay.is_some() {
                            let output = if key == "fc1" && !fused {
                                // Unfused FC1 activation writes in-place. Keep the BF16
                                // projection boundary before relu2 overwrites it.
                                let snapshot = self.scratch(rows * n * 2)?;
                                self.run(
                                    e,
                                    "copy_tail",
                                    (&[&out, &snapshot], &[1]),
                                    &[],
                                    size(rows * n, 1, 1),
                                    size(64, 1, 1),
                                );
                                snapshot
                            } else {
                                out.clone()
                            };
                            Some(expert_replay::Projection {
                                name: key,
                                pipeline,
                                geometry,
                                input: inp.clone(),
                                source_offsets: source_offsets.cloned(),
                                output,
                                weights: weights.map(Clone::clone),
                                scale_table: table.is_some(),
                            })
                        } else {
                            None
                        };
                        Ok((out, projection))
                    };
                if let Some(hidden) = &shared_hidden {
                    self.activate_experts(e, hidden, r * 3712);
                }
                let fc1 = if descriptors {
                    "fc1_lut_descriptors"
                } else if tables.is_some() {
                    "fc1_lut"
                } else if fused {
                    "fc1_fused"
                } else {
                    "fc1"
                };
                let (up, captured_fc1) = project(
                    "fc1",
                    fc1,
                    if mapped { &x } else { &prepared },
                    mapped.then_some(&prepared),
                    1856,
                    tables.map(|pair| &pair[0]),
                )?;
                let shared_down_input = shared_hidden
                    .as_ref()
                    .map(|hidden| self.cast_packed(e, hidden, r, 3712))
                    .transpose()?;
                if !fused {
                    self.activate_experts(e, &up, rows * 1856);
                }
                let shared_down_projected = shared_weights
                    .zip(shared_down_input.as_ref())
                    .map(|((_, down), input)| {
                        self.multiply_packed(e, input, down, [r, plan_rows, 3712, 2688])
                    })
                    .transpose()?;
                let fc2 = if descriptors {
                    "fc2_lut_descriptors"
                } else if tables.is_some() {
                    "fc2_lut"
                } else {
                    "fc2"
                };
                let (down, captured_fc2) =
                    project("fc2", fc2, &up, None, 2688, tables.map(|pair| &pair[1]))?;
                if let (Some(replay), Some(fc1), Some(fc2)) = (replay, captured_fc1, captured_fc2) {
                    replay.capture(expert_replay::Layer {
                        original_rows: plan_rows,
                        block_rows: r,
                        descriptors,
                        concurrent: e.is_concurrent(),
                        fused_fc1: fused,
                        prefix_admitted: boundary.is_some(),
                        ids,
                        schedule,
                        projections: [fc1, fc2],
                    });
                }
                let shared = if let Some(((_, down), projected)) =
                    shared_weights.zip(shared_down_projected.as_ref())
                {
                    let shared = self.scratch(r * 2688 * 2)?;
                    self.store_packed(e, [projected, &down[2], &shared], r * 2688);
                    shared
                } else {
                    let shared = linear(&x, "up", 2688, 3712)?;
                    self.activate_experts(e, &shared, r * 3712);
                    linear(&shared, "down", 3712, 2688)?
                };
                let out = self.scratch(r * 2688 * 2)?;
                self.run(
                    e,
                    "combine",
                    (&[&down, &inverse, &scores, &shared, hidden, &out], &[5]),
                    &[],
                    size(2688, r, 1),
                    size(64, 1, 1),
                );
                return Ok(out);
            }
            _ => unreachable!(),
        };
        self.run(
            e,
            "residual",
            (&[&y, hidden], &[0]),
            &[],
            size(r * 2688, 1, 1),
            size(128, 1, 1),
        );
        Ok(y)
    }
    fn copy_tail(&self, e: &Encoder, hidden: &Buffer, rows: usize, heads: usize) -> Result<Buffer> {
        let tail = self.scratch(heads * 2688 * 2)?;
        e.setComputePipelineState(&self.pipelines["copy_tail"]);
        unsafe {
            e.setBuffer_offset_atIndex(Some(hidden), (rows - heads) * 2688 * 2, 0);
            e.setBuffer_offset_atIndex(Some(&tail), 0, 1);
        }
        e.prepare(&[hidden, &tail], &[1]);
        e.dispatchThreads_threadsPerThreadgroup(size(heads * 2688, 1, 1), size(64, 1, 1));
        Ok(tail)
    }

    fn forward_fixed_prefix(
        &self,
        suffix: &[u8],
        rows: usize,
        heads: usize,
        boundary: &[prefix::Boundary],
        prime_started: Option<Instant>,
    ) -> Result<Vec<u8>> {
        let arena = self.scratch_arena.as_ref().filter(|_| self.concurrent);
        if let Some(arena) = arena {
            arena.borrow_mut().begin();
        }
        let result = self.forward(
            suffix,
            rows - prefix::ROWS,
            heads,
            None,
            Window {
                prefix: prefix::ROWS,
                ..Window::default()
            },
            Some(boundary),
        );
        if let Some(arena) = arena {
            // Forward has waited for the final command and copied out the IDs
            // before the serial pipe loop or startup can admit another pass.
            arena
                .borrow_mut()
                .finish(rows, heads, result.is_ok(), prime_started);
        }
        result
    }

    fn forward(
        &self,
        bytes: &[u8],
        r: usize,
        heads: usize,
        mut cache: Option<&mut Cache>,
        window: Window,
        boundaries: Option<&[prefix::Boundary]>,
    ) -> Result<Vec<u8>> {
        if self.profile {
            eprintln!("[nvr1] pass rows={r} heads={heads}");
        }
        // Cached replay and prefix seed preparation stay serial.
        let concurrent = self.concurrent && cache.is_none();
        if self.silu_tables.is_some() && concurrent && boundaries.is_some() {
            eprintln!("[nvr1] SiLU lookups rows={r} heads={heads}");
        }
        let plan_rows = if boundaries.is_some() {
            r + window.prefix
        } else {
            r
        };
        // Shorten only the bank-admitted NVR1 shapes used in parity replay.
        let prune_last = self.prune_last_expert
            && boundaries.is_some()
            && cache.is_none()
            && self.blocks.last() == Some(&b'E')
            && self.packed_attention
            && plan_rows > 128
            && (25..r).contains(&heads);
        let output_rows = if prune_last { heads } else { r };
        if self.static_tile_descriptors
            && concurrent
            && boundaries.is_some()
            && routed::descriptor_geometry(plan_rows, r)
        {
            let last = routed::descriptor_geometry(plan_rows, output_rows);
            eprintln!(
                "[nvr1] static tile descriptors applied plan_rows={plan_rows} heads={heads} last={last}"
            );
        }
        if prune_last {
            eprintln!("[nvr1] pruned last expert rows={r} heads={heads} plan_rows={plan_rows}");
        }
        let mut hidden = self.buffer(bytes)?;
        let mut submissions = Vec::with_capacity(self.blocks.len().div_ceil(BLOCKS_PER_COMMAND));
        let expert_banks = terminal_expert_banks(
            self.reuse_expert_scratch,
            concurrent && self.scratch_arena.is_some(),
            self.expert_replay.as_ref(),
        );
        let last = self.blocks.len() - 1;
        // Tracked buffers carry the dependency between commands on this queue.
        // Leave the GPU running while the host encodes the next group.
        for (group, kinds) in self.blocks.chunks(BLOCKS_PER_COMMAND).enumerate() {
            let (output, submission) = self.submit(concurrent, |encoder| {
                let mut expert_ordinal = 0;
                for (offset, &kind) in kinds.iter().enumerate() {
                    let index = group * BLOCKS_PER_COMMAND + offset;
                    let state = if let Some(boundaries) = boundaries {
                        let expert_slot = if expert_banks && kind == b'E' && index != last {
                            // Up and down are consumed inside this expert block.
                            // Adjacent groups and experts inside a group use
                            // different tracked buffers on the terminal queue.
                            let slot = 2 * ((group % 2) * BLOCKS_PER_COMMAND + expert_ordinal);
                            expert_ordinal += 1;
                            Some(slot)
                        } else {
                            // Preserve the last expert's ordinary slots: pruning inserts
                            // a copy before this block and omits one in the head.
                            None
                        };
                        BlockState::FixedPrefix(&boundaries[index], expert_slot)
                    } else if let Some(cache) = cache.as_deref_mut() {
                        BlockState::Cached(&mut cache.layers[index])
                    } else {
                        BlockState::Fresh
                    };
                    let block_rows = if prune_last && index + 1 == self.blocks.len() {
                        hidden = self.copy_tail(encoder, &hidden, r, heads)?;
                        heads
                    } else {
                        r
                    };
                    hidden = self.block(
                        encoder,
                        &hidden,
                        index,
                        [block_rows, plan_rows],
                        window,
                        state,
                    )?;
                }
                Ok(hidden)
            })?;
            hidden = output;
            submissions.push(submission);
        }
        let (ids, head) = self.submit(concurrent, |e| {
            let norm = self.scratch(output_rows * 2688 * 2)?;
            self.run(
                e,
                "norm",
                (&[&hidden, &self.weights["final_norm"], &norm], &[2]),
                &[2688],
                size(output_rows * 672, 1, 1),
                size(672, 1, 1),
            );
            // A shortened expert output already has exactly the scored rows.
            let tail = if prune_last {
                norm
            } else {
                self.copy_tail(e, &norm, r, heads)?
            };
            let logits = self.linear(e, &tail, "head", heads, 2688, 131072)?;
            let ids = self.scratch(heads * 4)?;
            if let Some(mlx) = &self.mlx_dense {
                mlx.argmax(e, &logits, &ids, heads, 131072);
            } else {
                self.run(
                    e,
                    "greedy",
                    (&[&logits, &ids], &[1]),
                    &[],
                    size(heads, 1, 1),
                    size(1, 1, 1),
                );
            }
            Ok(ids)
        })?;
        let waiting = self.profile.then(Instant::now);
        head.command.waitUntilCompleted();
        if let Some(start) = waiting {
            eprintln!(
                "[nvr1] readback wait_ms={:.3}",
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
        for submission in &submissions {
            submission.check()?;
            submission.log("blocks");
        }
        head.check()?;
        head.log("head");
        // GPU writes are complete; storage is shared on this device.
        Ok(
            unsafe { std::slice::from_raw_parts(ids.contents().as_ptr().cast(), heads * 4) }
                .to_vec(),
        )
    }
}

#[cfg(test)]
mod expert_scratch_tests {
    use super::{expert_replay, terminal_expert_banks};

    #[test]
    fn export_and_serial_paths_keep_independent_projection_outputs() {
        let replay = expert_replay::Replay::parse(["1", "0", "1", "2"].into_iter().map(Into::into))
            .expect("valid expert replay selector");
        assert!(terminal_expert_banks(true, true, None));
        assert!(!terminal_expert_banks(true, true, Some(&replay)));
        assert!(!terminal_expert_banks(true, false, None));
        assert!(!terminal_expert_banks(false, true, None));
    }
}
pub struct Worker {
    engine: Verifier,
    prefix: Option<prefix::Bank>,
    residency: Option<resident::Weights>,
}

impl Worker {
    pub fn new(path: &Path) -> Result<Self> {
        let engine = Verifier::new(path, false, None)?;
        let residency = std::env::var_os("NEMO_RUST_VERIFIER_RESIDENCY")
            .is_some_and(|value| value == "1")
            .then(|| {
                let mut expanded: Vec<_> = engine.weights.iter().collect();
                expanded.sort_by_key(|(key, _)| *key);
                let mut packed: Vec<_> = engine.packed_projections.iter().collect();
                packed.sort_by_key(|(key, _)| *key);
                let selected = expanded
                    .into_iter()
                    .filter(|(key, _)| !engine.packed_projections.contains_key(*key))
                    .map(|(_, buffer)| buffer)
                    .chain(packed.into_iter().flat_map(|(_, buffers)| buffers));
                resident::Weights::attach(&engine.device, &engine.queue, selected)
            })
            .transpose()?;
        let prefix = prefix::Bank::load(&engine)?;
        Ok(Self {
            engine,
            prefix,
            residency,
        })
    }

    pub fn prime(&self) -> Result<()> {
        if self.engine.concurrent
            && self.engine.scratch_arena.is_some()
            && std::env::var_os("NEMO_RUST_VERIFIER_SCRATCH_ARENA_PRIME")
                .is_some_and(|value| value == "1")
            && let Some((rows, boundary)) = self.prefix.as_ref().and_then(prefix::Bank::largest)
        {
            let started = Instant::now();
            let suffix = vec![0; (rows - prefix::ROWS) * 2688 * 2];
            drop(
                self.engine
                    .forward_fixed_prefix(&suffix, rows, 1, boundary, Some(started))?,
            );
        }
        Ok(())
    }

    pub fn bank(&self) -> crate::BankRef<'_> {
        crate::BankRef {
            blocked_experts: self.engine.blocked_experts,
            device: &self.engine.device,
            blocks: &self.engine.blocks,
            weights: &self.engine.weights,
            packed: &self.engine.packed_projections,
        }
    }

    pub fn share_residency(&self, queue: &Metal<dyn MTLCommandQueue>) {
        if let Some(residency) = &self.residency {
            residency.add_to_queue(queue);
        }
    }

    pub fn remove_residency(&self, queue: &Metal<dyn MTLCommandQueue>) {
        if let Some(residency) = &self.residency {
            residency.remove_from_queue(queue);
        }
    }

    pub fn wait(&self, pipe: i32) -> io::Result<()> {
        if let Some(residency) = &self.residency {
            residency.wait_for_request(pipe)?;
        }
        Ok(())
    }

    pub fn score(&self, payload: &[u8], rows: usize, heads: usize) -> Result<Vec<u8>> {
        let boundary = self
            .prefix
            .as_ref()
            .and_then(|bank| bank.lookup(payload, rows, heads))
            .context("proof terminal shape did not use qualified NVR1 prefix")?;
        eprintln!("[nvr-prefix] applied rows={rows} heads={heads}");
        self.engine.forward_fixed_prefix(
            &payload[prefix::ROWS * 2688 * 2..],
            rows,
            heads,
            boundary,
            None,
        )
    }
}
