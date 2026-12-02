//! Experimental first-pass Nemotron target scorer. The helper supplies final
//! prompt + draft embeddings and consumes greedy next-token IDs over pipes.
use anyhow::{Context, Result, bail, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    ptr::NonNull,
    time::Instant,
};

mod cache;
mod cached_ssd;
mod expert_waves;
mod mapped_fc1;
mod mlx_dense;
mod mlx_expert;
mod mlx_sdpa;
mod mlx_short_sdpa;
mod prepared_prefix;

use cache::{Cache, Layer, Mamba, Window};

type Metal<T> = Retained<ProtocolObject<T>>;
type Buffer = Metal<dyn MTLBuffer>;
type Encoder = Metal<dyn MTLComputeCommandEncoder>;

const BLOCKS_PER_COMMAND: usize = 4;

struct AttentionInputs {
    norm: Buffer,
    q: Buffer,
    keys: Buffer,
    values: Buffer,
}

impl AttentionInputs {
    fn with_output<'a>(&'a self, output: &'a Buffer) -> [&'a Buffer; 4] {
        [&self.q, &self.keys, &self.values, output]
    }
}

struct BlockState<'a> {
    layer: Option<&'a mut Layer>,
    prepared: Option<&'a prepared_prefix::Boundary>,
    sdpa_trace: &'a mut Vec<(&'static str, Buffer)>,
    expert_trace: Option<&'a mut expert_waves::Trace>,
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

struct Verifier {
    device: Metal<dyn MTLDevice>,
    queue: Metal<dyn MTLCommandQueue>,
    pipelines: HashMap<String, Metal<dyn MTLComputePipelineState>>,
    weights: HashMap<String, Buffer>,
    blocks: Vec<u8>,
    profile: bool,
    packed_projections: HashMap<String, [Buffer; 3]>,
    mlx_dense: Option<mlx_dense::Dense>,
    short_expert: Option<mlx_expert::GatherQmv>,
    cached_ssd: cached_ssd::Mode,
    async_ssd: bool,
    vector_prefill_scan: bool,
    expert_waves: bool,
    share_expert_wave_cast: bool,
    fuse_expert_wave_staging: bool,
    expert_staging_trace: Option<PathBuf>,
    expert_wave_trace: Option<PathBuf>,
    sdpa_trace: Option<PathBuf>,
    short_sdpa: Option<mlx_short_sdpa::ShortSdpa>,
}
fn prefill_scan_pipeline(enabled: bool, prepared_hit: bool) -> &'static str {
    if enabled && prepared_hit {
        "scan_prefill_vector"
    } else {
        "scan"
    }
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
    fn new(dir: &Path, bank: &crate::BankRef<'_>) -> Result<Self> {
        let device = bank.device.clone();
        ensure!(
            device.name().to_string() == "Apple M5 Max",
            "requires Apple M5 Max"
        );
        let async_ssd =
            std::env::var_os("NEMO_RUST_VERIFIER_MLX_SSM_ASYNC").is_some_and(|value| value == "1");
        let queue = if async_ssd {
            cached_ssd::shared_queue()?
        } else {
            device.newCommandQueue().context("Metal queue")?
        };
        let blocks = fs::read(dir.join("blocks"))?;
        ensure!(
            blocks == b"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "unsupported block layout"
        );
        let packed = std::env::var_os("NEMO_RUST_VERIFIER_PACKED_SHARED");
        let packed_attention = packed
            .as_ref()
            .is_some_and(|dir| Path::new(dir).join("attention").is_file());
        let sdpa_trace = std::env::var_os("NEMO_RUST_VERIFIER_TRACE_SDPA").map(PathBuf::from);
        let pinned_sdpa = sdpa_trace.is_some()
            || std::env::var_os("NEMO_RUST_VERIFIER_PINNED_SDPA").is_some_and(|value| value == "1");
        let mlx_dense = std::env::var_os("NEMO_RUST_VERIFIER_MLX_METALLIB")
            .map(|path| {
                mlx_dense::Dense::load(
                    &device,
                    Path::new(&path),
                    packed.is_some(),
                    packed_attention,
                    pinned_sdpa,
                )
            })
            .transpose()?;
        ensure!(
            !pinned_sdpa || mlx_dense.is_some(),
            "pinned SDPA requires MLX metallib"
        );
        let short_sdpa = if pinned_sdpa {
            std::env::var_os("NEMO_RUST_VERIFIER_MLX_C")
                .map(|path| mlx_short_sdpa::ShortSdpa::load(Path::new(&path)))
                .transpose()?
        } else {
            None
        };
        let pinned_short = std::env::var_os("NEMO_RUST_VERIFIER_PINNED_SHORT_EXPERTS")
            .is_some_and(|flag| flag == "1");
        let short_expert = pinned_short
            .then(|| -> Result<_> {
                let dense = mlx_dense
                    .as_ref()
                    .context("short experts require MLX metallib")?;
                ensure!(
                    packed.is_some(),
                    "short experts require packed shared projections",
                );
                if bank.blocked_experts {
                    mlx_expert::GatherQmv::load_n8(&device)
                } else {
                    mlx_expert::GatherQmv::load(&device, &dense.library)
                }
            })
            .transpose()?;
        let mut this = Self {
            device,
            queue,
            pipelines: HashMap::new(),
            weights: HashMap::new(),
            blocks,
            mlx_dense,
            short_expert,
            cached_ssd: cached_ssd::Mode::from_env()?,
            async_ssd,
            expert_waves: std::env::var_os("NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES")
                .is_some_and(|value| value == "1"),
            share_expert_wave_cast: std::env::var_os("NEMO_RUST_VERIFIER_SHARE_EXPERT_WAVE_CAST")
                .is_some_and(|value| value == "1"),
            fuse_expert_wave_staging: std::env::var_os(
                "NEMO_RUST_VERIFIER_FUSE_EXPERT_WAVE_STAGING",
            )
            .is_some_and(|value| value == "1"),
            expert_staging_trace: std::env::var_os("NEMO_RUST_VERIFIER_TRACE_EXPERT_STAGING")
                .map(PathBuf::from),
            expert_wave_trace: std::env::var_os("NEMO_RUST_VERIFIER_TRACE_EXPERT_WAVES")
                .map(PathBuf::from),
            vector_prefill_scan: std::env::var_os("NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN")
                .is_some_and(|value| value == "1"),
            sdpa_trace,
            short_sdpa,
            packed_projections: HashMap::new(),
            profile: std::env::var_os("NEMO_RUST_VERIFIER_PROFILE").is_some(),
        };
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        options.setMathMode(MTLMathMode::Safe);
        for (source, names, key) in [
            (
                include_str!("verify.metal").to_owned(),
                "linear norm convolution scan_parameters scan keep_history append_kv gate_norm attention sdpa_vector_rows route route_logits bucket bucket_prepared pack packed_source_offsets combine combine_precise relu2 residual greedy copy_tail cast_f32 scale_bf16",
                "",
            ),
            (
                mapped_fc1::mapped_fc1_source(fs::read_to_string(dir.join("1856.metal"))?)?,
                "project",
                "mapped_fc1",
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
            let source = if bank.blocked_experts && matches!(key, "mapped_fc1" | "fc1" | "fc2") {
                crate::blocked_bank::shader(source)?
            } else {
                source
            };
            let lib = this
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let vector_scan =
                (key.is_empty() && this.vector_prefill_scan).then_some("scan_prefill_vector");
            let expert_staging =
                (key.is_empty() && this.fuse_expert_wave_staging).then_some("shared_up_stage_f32");
            for name in names
                .split_whitespace()
                .chain(vector_scan)
                .chain(expert_staging)
            {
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
        ensure!(this.blocks == bank.blocks, "shared block layout changed");
        ensure!(
            this.queue.device().registryID() == this.device.registryID(),
            "continuation queue belongs to another Metal device"
        );
        this.weights = bank.weights.clone();
        this.packed_projections = bank.packed.clone();
        bank.check_handles(&this.weights, &this.packed_projections)?;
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
        self.linear_for_plan(e, x, key, [r, r], k, n)
    }

    fn linear_for_plan(
        &self,
        e: &Encoder,
        x: &Buffer,
        key: &str,
        [r, plan_rows]: [usize; 2],
        k: usize,
        n: usize,
    ) -> Result<Buffer> {
        let out = self.scratch(r * n * 2)?;
        // Match MLX's wide-vector path and the row range in which both
        // shared matrices use one NAX K partition. Attention K/V may split K.
        if (plan_rows > 128 || (2..25).contains(&plan_rows))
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
            let partitions = if plan_rows >= 25 {
                mlx_dense::quantized_split_k(plan_rows, k, n)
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
        self.submit_command(|command| {
            let encoder = command.computeCommandEncoder().context("encoder")?;
            let value = work(&encoder);
            encoder.endEncoding();
            value
        })
    }

    fn submit_command<T>(
        &self,
        work: impl FnOnce(&Metal<dyn MTLCommandBuffer>) -> Result<T>,
    ) -> Result<(T, Submission)> {
        autoreleasepool(|_| {
            let started = self.profile.then(Instant::now);
            let command = self.queue.commandBuffer().context("command buffer")?;
            let value = work(&command)?;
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
        [r, plan_rows]: [usize; 2],
        window: Window,
        BlockState {
            layer,
            prepared,
            sdpa_trace,
            mut expert_trace,
        }: BlockState<'_>,
    ) -> Result<Buffer> {
        let w = |key: &str| &self.weights[&format!("{i}.{key}")];
        let linear = |x: &Buffer, key: &str, k, n| {
            self.linear_for_plan(e, x, &format!("{i}.{key}"), [r, plan_rows], k, n)
        };
        let x = self.block_norm(e, hidden, i, r)?;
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
                if let Some(prepared_prefix::Boundary::Mamba {
                    state,
                    history: tail,
                }) = prepared
                {
                    initial = Some(state.clone());
                    history = Some(tail.clone());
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
                    prefill_scan_pipeline(self.vector_prefill_scan, prepared.is_some()),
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
                let inputs = self.attention_inputs(
                    e,
                    x,
                    i,
                    [r, plan_rows, window.prefix],
                    (layer, prepared),
                )?;
                let att = self.scratch(r * 4096 * 2)?;
                let sdpa = self
                    .mlx_dense
                    .as_ref()
                    .and_then(|dense| dense.sdpa.as_ref());
                if let Some(sdpa) = sdpa {
                    if r == 2 {
                        let heads_first = self.scratch(r * 4096 * 2)?;
                        sdpa.dispatch(e, inputs.with_output(&heads_first), r, window.prefix);
                        self.run(
                            e,
                            "sdpa_vector_rows",
                            &[&heads_first, &att],
                            &[r as u32],
                            size(r * 4096, 1, 1),
                            size(128, 1, 1),
                        );
                    } else {
                        sdpa.dispatch(e, inputs.with_output(&att), r, window.prefix);
                    }
                } else {
                    self.serial_attention(e, &inputs, &att, r, window.prefix);
                }
                if i == 5 && self.sdpa_trace.is_some() {
                    self.capture_attention(
                        e,
                        hidden,
                        &inputs,
                        &att,
                        (r, window.prefix),
                        sdpa_trace,
                    )?;
                }
                self.attention_output(e, i, [r, plan_rows], &att, sdpa_trace)?
            }
            b'E' => {
                let short = self.short_expert.as_ref().filter(|_| {
                    prepared.is_none() && window.prefix > 0 && r > 1 && r <= mlx_expert::MAX_ROWS
                });
                let rows = r * 6;
                let ids = self.scratch(rows * 4)?;
                let scores = self.scratch(rows * 4)?;
                let precise_router = self.mlx_dense.as_ref().filter(|_| {
                    (plan_rows > 128 || short.is_some())
                        && std::env::var_os("NEMO_RUST_VERIFIER_PACKED_SHARED").is_some()
                });
                if let Some(mlx) = precise_router {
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
                    mlx.router_projection(e, [&input, w("router"), &partial, &logits], r, false);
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
                let (inverse, down) = if let Some(short) = short {
                    let up = self.scratch(rows * 1856 * 2)?;
                    short.project(
                        e,
                        [w("fc1"), w("fc1.scales"), w("fc1.factor"), &x, &ids, &up],
                        r,
                        true,
                    );
                    self.trace_expert_fc1(e, &up, &mut expert_trace)?;
                    self.run(
                        e,
                        "relu2",
                        &[&up],
                        &[],
                        size(rows * 1856, 1, 1),
                        size(128, 1, 1),
                    );
                    let down = self.scratch(rows * 2688 * 2)?;
                    short.project(
                        e,
                        [w("fc2"), w("fc2.scales"), w("fc2.factor"), &up, &ids, &down],
                        r,
                        false,
                    );
                    (short.slots.clone(), down)
                } else {
                    let offsets = self.scratch(512)?;
                    let inverse = self.scratch(rows * 4)?;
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
                        self.wave_large_projection(e, i, key, [inp, &offsets, &out], [rows, n]);
                        Ok(out)
                    };
                    let up = project("fc1", &packed, 1856)?;
                    self.trace_expert_fc1(e, &up, &mut expert_trace)?;
                    self.run(
                        e,
                        "relu2",
                        &[&up],
                        &[],
                        size(rows * 1856, 1, 1),
                        size(128, 1, 1),
                    );
                    let down = project("fc2", &up, 2688)?;
                    (inverse, down)
                };
                if let Some(trace) = expert_trace {
                    trace.push(("fc2.bf16", down.clone()));
                }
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
                    if precise_router.is_some() {
                        "combine_precise"
                    } else {
                        "combine"
                    },
                    &[&down, &inverse, &scores, &shared, hidden, &out],
                    &[],
                    size(2688, r, 1),
                    size(64, 1, 1),
                );
                return Ok(out);
            }
            _ => unreachable!(),
        };
        self.add_residual(e, &y, hidden, r);
        Ok(y)
    }

    fn block_norm(&self, e: &Encoder, hidden: &Buffer, i: usize, r: usize) -> Result<Buffer> {
        let x = self.scratch(r * 2688 * 2)?;
        self.run(
            e,
            "norm",
            &[hidden, &self.weights[&format!("{i}.norm")], &x],
            &[2688],
            size(r * 672, 1, 1),
            size(672, 1, 1),
        );
        Ok(x)
    }

    fn attention_inputs(
        &self,
        e: &Encoder,
        norm: Buffer,
        i: usize,
        [r, plan_rows, prefix]: [usize; 3],
        (layer, prepared): (Option<&mut Layer>, Option<&prepared_prefix::Boundary>),
    ) -> Result<AttentionInputs> {
        let projection =
            |key, n| self.linear_for_plan(e, &norm, &format!("{i}.{key}"), [r, plan_rows], 2688, n);
        let q = projection("q", 4096)?;
        let k = projection("k", 256)?;
        let v = projection("v", 256)?;
        let (keys, values) = if let Some(Layer::Attention(slot)) = layer {
            if slot.is_none() {
                *slot = Some((self.scratch(512 * 256 * 2)?, self.scratch(512 * 256 * 2)?));
            }
            let (keys, values) = slot.as_ref().expect("attention cache allocated");
            if let Some(prepared_prefix::Boundary::Attention {
                keys: saved_k,
                values: saved_v,
            }) = prepared
            {
                self.run(
                    e,
                    "append_kv",
                    &[saved_k, saved_v, keys, values],
                    &[0],
                    size(prepared_prefix::ROWS * 256, 1, 1),
                    size(64, 1, 1),
                );
            }

            self.run(
                e,
                "append_kv",
                &[&k, &v, keys, values],
                &[prefix as u32],
                size(r * 256, 1, 1),
                size(64, 1, 1),
            );
            (keys.clone(), values.clone())
        } else {
            (k, v)
        };
        Ok(AttentionInputs {
            norm,
            q,
            keys,
            values,
        })
    }

    fn serial_attention(
        &self,
        e: &Encoder,
        inputs: &AttentionInputs,
        output: &Buffer,
        r: usize,
        prefix: usize,
    ) {
        self.run(
            e,
            "attention",
            &inputs.with_output(output),
            &[prefix as u32],
            size(32 * 32, r, 1),
            size(32, 1, 1),
        );
    }

    fn capture_attention(
        &self,
        e: &Encoder,
        hidden: &Buffer,
        inputs: &AttentionInputs,
        att: &Buffer,
        (r, prefix): (usize, usize),
        trace: &mut Vec<(&'static str, Buffer)>,
    ) -> Result<()> {
        let serial = self.scratch(r * 4096 * 2)?;
        self.serial_attention(e, inputs, &serial, r, prefix);
        trace.extend(
            [
                ("in", hidden),
                ("norm", &inputs.norm),
                ("q", &inputs.q),
                ("keys", &inputs.keys),
                ("values", &inputs.values),
                ("att", att),
                ("serial", &serial),
            ]
            .into_iter()
            .map(|(stage, buffer)| (stage, buffer.clone())),
        );
        Ok(())
    }

    fn attention_output(
        &self,
        e: &Encoder,
        i: usize,
        [r, plan_rows]: [usize; 2],
        att: &Buffer,
        trace: &mut Vec<(&'static str, Buffer)>,
    ) -> Result<Buffer> {
        let output = self.linear_for_plan(e, att, &format!("{i}.o"), [r, plan_rows], 4096, 2688)?;
        if i == 5 && self.sdpa_trace.is_some() {
            // Residual addition modifies output in place, so retain the pre-residual values.
            let projected = self.scratch(r * 2688 * 2)?;
            self.run(
                e,
                "copy_tail",
                &[&output, &projected],
                &[],
                size(r * 2688, 1, 1),
                size(64, 1, 1),
            );
            trace.push(("projected", projected));
        }
        Ok(output)
    }

    fn add_residual(&self, e: &Encoder, y: &Buffer, hidden: &Buffer, r: usize) {
        self.run(
            e,
            "residual",
            &[y, hidden],
            &[],
            size(r * 2688, 1, 1),
            size(128, 1, 1),
        );
    }

    fn short_attention(
        &self,
        hidden: &Buffer,
        i: usize,
        r: usize,
        window: Window,
        BlockState {
            layer,
            prepared: _,
            sdpa_trace,
            expert_trace: _,
        }: BlockState<'_>,
    ) -> Result<(Buffer, Submission)> {
        let mlx = self
            .short_sdpa
            .as_ref()
            .context("pinned SDPA for 3..=8 rows requires NEMO_RUST_VERIFIER_MLX_C")?;
        let (inputs, before) = self.submit(|e| {
            let norm = self.block_norm(e, hidden, i, r)?;
            self.attention_inputs(e, norm, i, [r, r, window.prefix], (layer, None))
        })?;
        before.command.waitUntilCompleted();
        before.check()?;
        before.log("short attention projections");
        let att = self.scratch(r * 4096 * 2)?;
        mlx.dispatch(inputs.with_output(&att), r, window.prefix)?;
        self.submit(|e| {
            if i == 5 && self.sdpa_trace.is_some() {
                self.capture_attention(e, hidden, &inputs, &att, (r, window.prefix), sdpa_trace)?;
            }
            let output = self.attention_output(e, i, [r, r], &att, sdpa_trace)?;
            self.add_residual(e, &output, hidden, r);
            if i == 5 && self.sdpa_trace.is_some() {
                sdpa_trace.push(("out", output.clone()));
            }
            Ok(output)
        })
    }

    fn rewind_prepared_prefix(&self, cache: &mut Cache, keep: usize) -> Result<()> {
        let (_, submission) = self.submit(|e| {
            for (i, layer) in cache.layers.iter_mut().enumerate() {
                let Layer::Mamba(Some(prior)) = layer else {
                    continue;
                };
                let boundary = prior
                    .initial
                    .as_ref()
                    .context("missing seeded Mamba state")?;
                let end = self.scratch(64 * 64 * 128 * 4)?;
                let dummy = &self.weights["one"];
                self.run(
                    e,
                    "scan",
                    &[
                        &prior.convolution,
                        &prior.scan_parameters,
                        &self.weights[&format!("{i}.skip")],
                        dummy,
                        boundary,
                        &end,
                    ],
                    &[keep as u32, 1, 0, 1],
                    size(32, 64, 64),
                    size(32, 8, 1),
                );
                prior.end = end;
            }
            Ok(())
        })?;
        submission.command.waitUntilCompleted();
        submission.check()?;
        Ok(())
    }

    fn forward(
        &self,
        bytes: &[u8],
        r: usize,
        heads: usize,
        cache: Option<&mut Cache>,
        window: Window,
        prepared: Option<&prepared_prefix::Plan>,
    ) -> Result<(Buffer, Buffer)> {
        let result = self.forward_score(bytes, r, heads, cache, window, prepared);
        if self.async_ssd && result.is_err() {
            // Earlier layers might already have committed GPU graph work.
            // Keep the same queue alive until that work drains or fails.
            let _ = cached_ssd::check_graphs();
        }
        result
    }

    fn forward_score(
        &self,
        bytes: &[u8],
        r: usize,
        heads: usize,
        mut cache: Option<&mut Cache>,
        window: Window,
        prepared: Option<&prepared_prefix::Plan>,
    ) -> Result<(Buffer, Buffer)> {
        if self.profile {
            eprintln!("[nvr1] pass rows={r} heads={heads}");
        }
        let plan_rows = r + prepared.map_or(0, |_| prepared_prefix::ROWS);
        if window.rewind_native_prefill && window.rejected && window.keep > 0 {
            self.rewind_prepared_prefix(
                cache.as_deref_mut().context("missing prepared cache")?,
                window.keep,
            )?;
        }
        let mut sdpa_trace = Vec::new();
        let block_trace = std::env::var_os("NEMO_RUST_VERIFIER_TRACE_BLOCKS");
        let mut block_outputs = Vec::new();
        let mut mamba_outputs = Vec::new();
        let mut expert_outputs = Vec::new();
        let mut staged_operands = Vec::new();
        let mut hidden = self.buffer(bytes)?;
        let mut submissions = Vec::with_capacity(self.blocks.len().div_ceil(BLOCKS_PER_COMMAND));
        // Tracked buffers carry the dependency between commands on this queue.
        // Leave the GPU running while the host encodes the next group.
        let pinned_short = (3..=8).contains(&r)
            && self
                .mlx_dense
                .as_ref()
                .is_some_and(|dense| dense.sdpa.is_some());
        let pinned_ssd = prepared.is_none() && cache.is_some() && self.cached_ssd.applies(window);
        let mut start = 0;
        while start < self.blocks.len() {
            let mut end = (start + BLOCKS_PER_COMMAND).min(self.blocks.len());
            if let Some(offset) = self.blocks[start..end]
                .iter()
                .position(|&kind| (pinned_ssd && kind == b'M') || (pinned_short && kind == b'*'))
            {
                if offset == 0 {
                    let layer = cache.as_deref_mut().map(|cache| &mut cache.layers[start]);
                    let (output, submission) = if self.blocks[start] == b'M' {
                        let Some(Layer::Mamba(slot)) = layer else {
                            anyhow::bail!("missing cached Mamba state");
                        };
                        let result =
                            self.mamba_ssd(&hidden, start, r, window, slot, &mut submissions)?;
                        if block_trace.is_some() && start == 0 {
                            let state = slot.as_ref().expect("Mamba updated");
                            let stages = [
                                ("mamba-initial.f32", state.initial.as_ref()),
                                ("mamba-end.f32", Some(&state.end)),
                                ("mamba-project.bf16", Some(&state.projection)),
                                ("mamba-conv.bf16", Some(&state.convolution)),
                            ];
                            for (name, buffer) in stages {
                                if let Some(buffer) = buffer {
                                    mamba_outputs.push((name, buffer.clone()));
                                }
                            }
                        }
                        result
                    } else {
                        self.short_attention(
                            &hidden,
                            start,
                            r,
                            window,
                            BlockState {
                                layer,
                                prepared: None,
                                sdpa_trace: &mut sdpa_trace,
                                expert_trace: None,
                            },
                        )?
                    };
                    hidden = output;
                    if block_trace.is_some() {
                        block_outputs.push(hidden.clone());
                    }
                    submissions.push(submission);
                    start += 1;
                    continue;
                }
                end = start + offset;
            }
            let (output, submission) = self.submit_command(|command| {
                let mut serial: Option<Encoder> = None;
                for index in start..end {
                    let expert_trace = (index == 3 && self.expert_wave_trace.is_some())
                        .then_some(&mut expert_outputs);
                    if self.expert_wave_applies(index, plan_rows, prepared.is_some()) {
                        if let Some(encoder) = serial.take() {
                            encoder.endEncoding();
                        }
                        let encoder = command
                            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                            .context("concurrent expert encoder")?;
                        let result = self.expert_wave(
                            &encoder,
                            &hidden,
                            index,
                            r,
                            expert_trace,
                            self.expert_staging_trace
                                .is_some()
                                .then_some(&mut staged_operands),
                        );
                        encoder.endEncoding();
                        hidden = result?;
                    } else {
                        if serial.is_none() {
                            serial = Some(command.computeCommandEncoder().context("encoder")?);
                        }
                        let layer = cache.as_deref_mut().map(|cache| &mut cache.layers[index]);
                        hidden = self.block(
                            serial.as_ref().expect("serial encoder"),
                            &hidden,
                            index,
                            [r, plan_rows],
                            window,
                            BlockState {
                                layer,
                                prepared: prepared.map(|plan| &plan.layers[index]),
                                sdpa_trace: &mut sdpa_trace,
                                expert_trace,
                            },
                        )?;
                    }
                    if block_trace.is_some() {
                        block_outputs.push(hidden.clone());
                    }
                    if index == 5 && self.sdpa_trace.is_some() {
                        sdpa_trace.push(("out", hidden.clone()));
                    }
                }
                if let Some(encoder) = serial {
                    encoder.endEncoding();
                }
                Ok(hidden)
            })?;
            hidden = output;
            submissions.push(submission);
            start = end;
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
        if self.async_ssd {
            cached_ssd::check_graphs()?;
        }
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
        if let Some(path) = &self.expert_staging_trace {
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            writeln!(file, "request {r} {heads} {}", staged_operands.len())?;
            for (layer, stage, buffer) in staged_operands {
                let bytes = unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), buffer.length())
                };
                writeln!(
                    file,
                    "{layer} {stage} {} {:x}",
                    bytes.len(),
                    Sha256::digest(bytes)
                )?;
            }
        }
        if let Some(dir) = &self.expert_wave_trace {
            for (stage, buffer) in expert_outputs {
                let bytes = unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), buffer.length())
                };
                fs::write(dir.join(stage), bytes)?;
            }
        }
        if let Some(dir) = &self.sdpa_trace {
            for (stage, buffer) in sdpa_trace {
                let bytes = unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), buffer.length())
                };
                fs::write(dir.join(stage), bytes)?;
            }
        }
        if let Some(dir) = &block_trace {
            for (name, buffer) in mamba_outputs {
                let bytes = unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), buffer.length())
                };
                fs::write(Path::new(dir).join(name), bytes)?;
            }
            for (index, buffer) in block_outputs.iter().enumerate() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), buffer.length())
                };
                fs::write(Path::new(dir).join(format!("{index:02}.out")), bytes)?;
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(norm.contents().as_ptr().cast(), norm.length())
            };
            fs::write(Path::new(dir).join("normalized"), bytes)?;
        }
        if let Some(cache) = cache
            && let Some(trace) = std::env::var_os("NEMO_PREFILL_STATE_TRACE")
        {
            let dir = Path::new(&trace);
            for (index, layer) in cache.layers.iter().enumerate() {
                let write = |label: &str, buffer: &Buffer, length: usize| -> Result<()> {
                    ensure!(length <= buffer.length(), "invalid prefill trace length");
                    let bytes = unsafe {
                        std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), length)
                    };
                    fs::write(dir.join(format!("{index:02}.{label}")), bytes)?;
                    Ok(())
                };
                match layer {
                    Layer::Mamba(Some(state)) => {
                        write("end.f32", &state.end, state.end.length())?;
                        write(
                            "projection.bf16",
                            &state.projection,
                            state.projection.length(),
                        )?;
                        write(
                            "convolution.bf16",
                            &state.convolution,
                            state.convolution.length(),
                        )?;
                    }
                    Layer::Attention(Some((keys, values))) => {
                        write("keys.bf16", keys, (window.prefix + r) * 256 * 2)?;
                        write("values.bf16", values, (window.prefix + r) * 256 * 2)?;
                    }
                    _ => (),
                }
            }
        }
        Ok((ids, norm))
    }
}
pub struct Worker {
    engine: Verifier,
    prepared: Option<prepared_prefix::Bank>,
    cache: Option<Cache>,
}

impl Worker {
    pub fn new(path: &Path, bank: &crate::BankRef<'_>) -> Result<Self> {
        Ok(Self {
            engine: Verifier::new(path, bank)?,
            prepared: None,
            cache: None,
        })
    }

    pub fn queue(&self) -> &Metal<dyn MTLCommandQueue> {
        &self.engine.queue
    }

    pub fn prepare(&mut self) -> Result<()> {
        self.prepared = prepared_prefix::Bank::load(&self.engine)?;
        Ok(())
    }

    pub fn release(&mut self) -> Result<()> {
        ensure!(
            self.cache.take().is_some(),
            "continuation cache already released"
        );
        Ok(())
    }

    pub fn score(
        &mut self,
        x: &[u8],
        rows: usize,
        heads: usize,
        prefix: usize,
        tx: &mut impl Write,
    ) -> Result<()> {
        let prepared = if prefix == 0 {
            self.prepared
                .as_ref()
                .and_then(|bank| bank.lookup(x, rows, heads))
        } else {
            None
        };
        let skip = prepared.map_or(0, |_| prepared_prefix::ROWS);
        if prefix == 0 {
            ensure!(self.cache.is_none(), "continuation cache still leased");
            let mut cache = Cache::new(&self.engine.blocks);
            if skip != 0 {
                cache.seed_prefix(skip);
            }
            self.cache = Some(cache);
        }
        let cache = self.cache.as_mut().context("missing continuation cache")?;
        let window = cache.advance(prefix + skip, rows - skip)?;
        if prepared.is_some() {
            eprintln!("[nvr3-prefix] applied rows={rows} heads={heads}");
        }
        let (ids, norm) = self.engine.forward(
            &x[skip * 2688 * 2..],
            rows - skip,
            heads,
            Some(cache),
            window,
            prepared,
        )?;
        // Forward completed its Metal work before returning shared-storage views.
        let ids = unsafe { std::slice::from_raw_parts(ids.contents().as_ptr().cast(), heads * 4) };
        tx.write_all(ids)?;
        if let Some(prepared) = prepared {
            tx.write_all(&prepared.normalized)?;
        }
        let state = unsafe {
            std::slice::from_raw_parts(norm.contents().as_ptr().cast(), (rows - skip) * 2688 * 2)
        };
        tx.write_all(state)?;
        Ok(())
    }
}
