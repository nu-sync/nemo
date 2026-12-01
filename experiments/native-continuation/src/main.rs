//! Experimental first-pass Nemotron target scorer. The helper supplies final
//! prompt + draft embeddings and consumes greedy next-token IDs over pipes.
use anyhow::{Context, Result, bail, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{
    collections::HashMap,
    fs,
    io::{self, BufReader, Read, Write},
    os::fd::{AsFd, AsRawFd},
    path::Path,
    ptr::NonNull,
    time::Instant,
};

mod cache;
mod mlx_dense;
mod resident;

use cache::{Cache, Layer, Mamba, Window};

type Metal<T> = Retained<ProtocolObject<T>>;
type Buffer = Metal<dyn MTLBuffer>;
type Encoder = Metal<dyn MTLComputeCommandEncoder>;

const BLOCKS_PER_COMMAND: usize = 4;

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

struct Verifier {
    device: Metal<dyn MTLDevice>,
    queue: Metal<dyn MTLCommandQueue>,
    pipelines: HashMap<String, Metal<dyn MTLComputePipelineState>>,
    weights: HashMap<String, Buffer>,
    blocks: Vec<u8>,
    profile: bool,
    packed_projections: HashMap<String, [Buffer; 3]>,
    mlx_dense: Option<mlx_dense::Dense>,
}
fn size(x: usize, y: usize, z: usize) -> MTLSize {
    MTLSize {
        width: x,
        height: y,
        depth: z,
    }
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
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .context("Metal scratch allocation")
    }
    fn new(dir: &Path) -> Result<Self> {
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
        let mut this = Self {
            device,
            queue,
            pipelines: HashMap::new(),
            weights: HashMap::new(),
            blocks,
            mlx_dense,
            packed_projections: HashMap::new(),
            profile: std::env::var_os("NEMO_RUST_VERIFIER_PROFILE").is_some(),
        };
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        options.setMathMode(MTLMathMode::Safe);
        for (source, names, key) in [
            (
                include_str!("verify.metal").to_owned(),
                "linear norm convolution scan_parameters scan keep_history append_kv gate_norm attention route route_logits bucket pack combine combine_precise relu2 residual greedy copy_tail cast_f32 scale_bf16",
                "",
            ),
            (
                fs::read_to_string(dir.join("1856.metal"))?,
                "project",
                "fc1",
            ),
            (
                fs::read_to_string(dir.join("2688.metal"))?,
                "project",
                "fc2",
            ),
        ] {
            let lib = this
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for name in names.split_whitespace() {
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .context("missing Metal function")?;
                let p = this
                    .device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                this.pipelines
                    .insert(if key.is_empty() { name } else { key }.into(), p);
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
        for (key, len) in entries {
            let path = dir.join(&key);
            ensure!(
                fs::metadata(&path).with_context(|| key.clone())?.len() == len as u64,
                "invalid weight {key}"
            );
            this.weights.insert(key, this.buffer(&fs::read(path)?)?);
        }
        this.weights
            .insert("one".into(), this.buffer(&1f32.to_le_bytes())?);
        Ok(this)
    }
    fn run(
        &self,
        enc: &Encoder,
        name: &str,
        bufs: &[&Buffer],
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
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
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
        let out = self.scratch(r * n * 2)?;
        // Match MLX's wide-vector path and the row range in which both
        // shared matrices use one NAX K partition. Attention K/V may split K.
        if (r > 128 || (2..25).contains(&r))
            && let Some([weight, scales, factor]) = self.packed_projections.get(key)
        {
            let input = self.scratch(r * k * 4)?;
            let projected = self.scratch(r * n * 4)?;
            self.run(
                e,
                "cast_f32",
                &[x, &input],
                &[],
                size(r * k, 1, 1),
                size(128, 1, 1),
            );
            let dense = self.mlx_dense.as_ref().expect("packed NVFP4 requires MLX");
            let partitions = if r >= 25 {
                mlx_dense::quantized_split_k(r, k, n)
            } else {
                1
            };
            if partitions > 1 {
                let intermediate = self.scratch(partitions * r * n * 4)?;
                dense.split_projection(
                    e,
                    [&input, weight, scales, &intermediate, &projected],
                    [r, k, n, partitions],
                );
            } else {
                dense.shared_projection(e, [&input, weight, scales, &projected], [r, k, n]);
            }
            self.run(
                e,
                "scale_bf16",
                &[&projected, factor, &out],
                &[],
                size(r * n, 1, 1),
                size(128, 1, 1),
            );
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
        e.dispatchThreadgroups_threadsPerThreadgroup(size(n / 8, r.div_ceil(8), 1), size(32, 1, 1));
        Ok(out)
    }
    fn submit<T>(&self, work: impl FnOnce(&Encoder) -> Result<T>) -> Result<(T, Submission)> {
        autoreleasepool(|_| {
            let started = self.profile.then(Instant::now);
            let command = self.queue.commandBuffer().context("command buffer")?;
            let encoder = command.computeCommandEncoder().context("encoder")?;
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
    fn block(
        &self,
        e: &Encoder,
        hidden: &Buffer,
        i: usize,
        r: usize,
        window: Window,
        layer: Option<&mut Layer>,
    ) -> Result<Buffer> {
        let w = |key: &str| &self.weights[&format!("{i}.{key}")];
        let linear =
            |x: &Buffer, key: &str, k, n| self.linear(e, x, &format!("{i}.{key}"), r, k, n);
        let x = self.scratch(r * 2688 * 2)?;
        self.run(
            e,
            "norm",
            &[hidden, w("norm"), &x],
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
                if let Some(prior) = hold.as_deref().and_then(Option::as_ref) {
                    initial = if !window.rejected {
                        Some(prior.end.clone())
                    } else if window.keep == 0 {
                        prior.initial.clone()
                    } else {
                        let state = self.scratch(state_bytes)?;
                        self.run(
                            e,
                            "scan",
                            &[
                                &prior.convolution,
                                &prior.scan_parameters,
                                w("skip"),
                                dummy,
                                prior.initial.as_ref().unwrap_or(dummy),
                                &state,
                            ],
                            &[window.keep as u32, u32::from(prior.initial.is_some()), 0, 1],
                            size(32, 64, 64),
                            size(32, 8, 1),
                        );
                        Some(state)
                    };
                    let tail = self.scratch(3 * 6144 * 2)?;
                    self.run(
                        e,
                        "keep_history",
                        &[&prior.history, &prior.projection, &tail],
                        &[window.keep as u32],
                        size(6144, 3, 1),
                        size(64, 1, 1),
                    );
                    history = Some(tail);
                }
                let projected = linear(&x, "in", 2688, 10304)?;
                let conv = self.scratch(r * 6144 * 2)?;
                self.run(
                    e,
                    "convolution",
                    &[
                        &projected,
                        w("conv"),
                        w("bias"),
                        &conv,
                        history.as_ref().unwrap_or(dummy),
                    ],
                    &[u32::from(history.is_some())],
                    size(6144, r, 1),
                    size(64, 1, 1),
                );
                let scan_parameters = self.scratch(r * 64 * 8)?;
                self.run(
                    e,
                    "scan_parameters",
                    &[&projected, w("a"), w("dt"), &scan_parameters],
                    &[],
                    size(64, r, 1),
                    size(64, 1, 1),
                );
                let scan = self.scratch(r * 4096 * 2)?;
                let end = hold
                    .is_some()
                    .then(|| self.scratch(state_bytes))
                    .transpose()?;
                self.run(
                    e,
                    "scan",
                    &[
                        &conv,
                        &scan_parameters,
                        w("skip"),
                        &scan,
                        initial.as_ref().unwrap_or(dummy),
                        end.as_ref().unwrap_or(dummy),
                    ],
                    &[
                        r as u32,
                        u32::from(initial.is_some()),
                        1,
                        u32::from(end.is_some()),
                    ],
                    size(32, 64, 64),
                    size(32, 8, 1),
                );
                let gate = self.scratch(r * 4096 * 2)?;
                self.run(
                    e,
                    "gate_norm",
                    &[&scan, &projected, w("gate_norm"), &gate],
                    &[],
                    size(8 * 128, r, 1),
                    size(128, 1, 1),
                );
                let output = linear(&gate, "out", 4096, 2688)?;
                if let Some(slot) = hold {
                    *slot = Some(Mamba {
                        projection: projected,
                        convolution: conv,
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
                let (keys, values) = if let Some(Layer::Attention(slot)) = layer {
                    if slot.is_none() {
                        *slot = Some((self.scratch(512 * 256 * 2)?, self.scratch(512 * 256 * 2)?));
                    }
                    let (keys, values) = slot.as_ref().expect("attention cache allocated");
                    self.run(
                        e,
                        "append_kv",
                        &[&k, &v, keys, values],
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
                    &[&q, &keys, &values, &att],
                    &[window.prefix as u32],
                    size(32 * 32, r, 1),
                    size(32, 1, 1),
                );
                linear(&att, "o", 4096, 2688)?
            }
            b'E' => {
                let rows = r * 6;
                let ids = self.scratch(rows * 4)?;
                let scores = self.scratch(rows * 4)?;
                let offsets = self.scratch(512)?;
                let inverse = self.scratch(rows * 4)?;
                if i == 1 && r > 128 && std::env::var_os("NEMO_RUST_VERIFIER_PACKED_SHARED").is_some()
                    && let Some(mlx) = &self.mlx_dense
                {
                    let input = self.scratch(r * 2688 * 4)?;
                    let partial = self.scratch(r * 128 * 8)?;
                    let logits = self.scratch(r * 128 * 4)?;
                    self.run(
                        e,
                        "cast_f32",
                        &[&x, &input],
                        &[],
                        size(r * 2688, 1, 1),
                        size(128, 1, 1),
                    );
                    mlx.router_projection(e, [&input, w("router"), &partial, &logits], r);
                    self.run(
                        e,
                        "route_logits",
                        &[&logits, w("correction"), &ids, &scores],
                        &[],
                        size(r * 128, 1, 1),
                        size(128, 1, 1),
                    );
                } else {
                    self.run(
                        e,
                        "route",
                        &[&x, w("router"), w("correction"), &ids, &scores],
                        &[],
                        size(r * 128, 1, 1),
                        size(128, 1, 1),
                    );
                }
                self.run(
                    e,
                    "bucket",
                    &[&ids, &offsets, &inverse],
                    &[rows as u32],
                    size(128, 1, 1),
                    size(32, 1, 1),
                );
                let packed = self.scratch(rows * 2688 * 2)?;
                self.run(
                    e,
                    "pack",
                    &[&x, &inverse, &packed],
                    &[],
                    size(2688, rows, 1),
                    size(64, 1, 1),
                );
                let project = |key: &str, inp: &Buffer, n: usize| -> Result<Buffer> {
                    let out = self.scratch(rows * n * 2)?;
                    self.run(
                        e,
                        key,
                        &[
                            inp,
                            w(key),
                            w(&format!("{key}.scales")),
                            w(&format!("{key}.factor")),
                            &offsets,
                            &out,
                        ],
                        &[rows as u32],
                        size(n / 64 * 32, rows.min(rows.div_ceil(32) + 127) * 2, 2),
                        size(32, 2, 2),
                    );
                    Ok(out)
                };
                let up = project("fc1", &packed, 1856)?;
                self.run(
                    e,
                    "relu2",
                    &[&up],
                    &[],
                    size(rows * 1856, 1, 1),
                    size(128, 1, 1),
                );
                let down = project("fc2", &up, 2688)?;
                let shared = linear(&x, "up", 2688, 3712)?;
                self.run(
                    e,
                    "relu2",
                    &[&shared],
                    &[],
                    size(r * 3712, 1, 1),
                    size(128, 1, 1),
                );
                let shared = linear(&shared, "down", 3712, 2688)?;
                let out = self.scratch(r * 2688 * 2)?;
                self.run(
                    e,
                    if i == 1 && r > 128 { "combine_precise" } else { "combine" },
                    &[&down, &inverse, &scores, &shared, hidden, &out],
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
            &[&y, hidden],
            &[],
            size(r * 2688, 1, 1),
            size(128, 1, 1),
        );
        Ok(y)
    }
    fn forward(
        &self,
        bytes: &[u8],
        r: usize,
        heads: usize,
        mut cache: Option<&mut Cache>,
        window: Window,
    ) -> Result<(Buffer, Buffer)> {
        if self.profile {
            eprintln!("[nvr1] pass rows={r} heads={heads}");
        }
        let mut hidden = self.buffer(bytes)?;
        let mut submissions = Vec::with_capacity(self.blocks.len().div_ceil(BLOCKS_PER_COMMAND));
        // Tracked buffers carry the dependency between commands on this queue.
        // Leave the GPU running while the host encodes the next group.
        for (group, kinds) in self.blocks.chunks(BLOCKS_PER_COMMAND).enumerate() {
            let (output, submission) = self.submit(|encoder| {
                for offset in 0..kinds.len() {
                    let index = group * BLOCKS_PER_COMMAND + offset;
                    let layer = cache.as_deref_mut().map(|cache| &mut cache.layers[index]);
                    hidden = self.block(encoder, &hidden, index, r, window, layer)?;
                }
                Ok(hidden)
            })?;
            hidden = output;
            submissions.push(submission);
        }
        let ((ids, norm), head) = self.submit(|e| {
            let norm = self.scratch(r * 2688 * 2)?;
            self.run(
                e,
                "norm",
                &[&hidden, &self.weights["final_norm"], &norm],
                &[2688],
                size(r * 672, 1, 1),
                size(672, 1, 1),
            );
            // Output head consumes only the last draft length + 1 positions.
            let tail = self.scratch(heads * 2688 * 2)?;
            e.setComputePipelineState(&self.pipelines["copy_tail"]);
            unsafe {
                e.setBuffer_offset_atIndex(Some(&norm), (r - heads) * 2688 * 2, 0);
                e.setBuffer_offset_atIndex(Some(&tail), 0, 1);
            }
            e.dispatchThreads_threadsPerThreadgroup(size(heads * 2688, 1, 1), size(64, 1, 1));
            let logits = self.linear(e, &tail, "head", heads, 2688, 131072)?;
            let ids = self.scratch(heads * 4)?;
            if let Some(mlx) = &self.mlx_dense {
                mlx.argmax(e, &logits, &ids, heads, 131072);
            } else {
                self.run(
                    e,
                    "greedy",
                    &[&logits, &ids],
                    &[],
                    size(heads, 1, 1),
                    size(1, 1, 1),
                );
            }
            Ok((ids, norm))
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
        Ok((ids, norm))
    }
}
fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected prepared target weights")?;
    let engine = Verifier::new(Path::new(&path))?;
    let residency = std::env::var_os("NEMO_RUST_VERIFIER_RESIDENCY")
        .is_some_and(|value| value == "1")
        .then(|| {
            let mut expanded: Vec<_> = engine.weights.iter().collect();
            expanded.sort_by_key(|(key, _)| *key);
            let mut packed: Vec<_> = engine.packed_projections.iter().collect();
            packed.sort_by_key(|(key, _)| *key);
            // Prefer packed weights when available. The expanded copies also
            // serve as fallbacks for shapes outside the packed dispatch.
            let selected = expanded
                .into_iter()
                .filter(|(key, _)| !engine.packed_projections.contains_key(*key))
                .map(|(_, buffer)| buffer)
                .chain(packed.into_iter().flat_map(|(_, buffers)| buffers));
            resident::Weights::attach(&engine.device, &engine.queue, selected)
        })
        .transpose()?;
    let input = fs::File::from(io::stdin().as_fd().try_clone_to_owned()?);
    let mut rx = BufReader::new(input);
    let mut tx = io::stdout().lock();
    let mode = std::env::args_os().nth(2);
    let hidden = mode.as_deref().is_some_and(|arg| arg == "--cached-hidden");
    let cached = hidden || mode.as_deref().is_some_and(|arg| arg == "--cached");
    tx.write_all(if hidden {
        b"NVR3"
    } else if cached {
        b"NVR2"
    } else {
        b"NVR1"
    })?;
    tx.flush()?;
    let mut cache = Cache::new(&engine.blocks);
    loop {
        if let Some(residency) = &residency
            && rx.buffer().is_empty()
        {
            residency.wait_for_request(rx.get_ref().as_raw_fd())?;
        }
        let mut header = [0u8; 8];
        if rx.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        rx.read_exact(&mut header[1..])?;
        let rows = u32::from_le_bytes(header[..4].try_into()?) as usize;
        let heads = u32::from_le_bytes(header[4..].try_into()?) as usize;
        ensure!(
            (1..=512).contains(&rows) && (1..=rows).contains(&heads),
            "invalid verifier request"
        );
        let window = if cached {
            let mut prefix = [0u8; 4];
            rx.read_exact(&mut prefix)?;
            let prefix = u32::from_le_bytes(prefix) as usize;
            if prefix == 0 {
                cache = Cache::new(&engine.blocks);
            }
            cache.advance(prefix, rows)?
        } else {
            Window::default()
        };
        let mut x = vec![0; rows * 2688 * 2];
        rx.read_exact(&mut x)?;
        let (ids, norm) = engine.forward(&x, rows, heads, cached.then_some(&mut cache), window)?;
        // GPU writes are complete and the Metal buffers use shared storage.
        let ids = unsafe { std::slice::from_raw_parts(ids.contents().as_ptr().cast(), heads * 4) };
        tx.write_all(ids)?;
        if hidden {
            let state = unsafe {
                std::slice::from_raw_parts(norm.contents().as_ptr().cast(), rows * 2688 * 2)
            };
            tx.write_all(state)?;
        }
        tx.flush()?;
    }
}
