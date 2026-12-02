//! Pinned MLX 0.32.4 scan arithmetic for the experimental native cache.
use crate::continuation::{Buffer, Encoder, Mamba, Metal, Submission, Verifier, Window, size};
use anyhow::{Context, Result, bail, ensure};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};
use std::{ffi::c_void, ptr::null};

const STATE_FLOATS: usize = 64 * 64 * 128;
const CONV_ROW_BYTES: usize = 6144 * 2;

unsafe extern "C" {
    fn nemo_cached_ssd(
        rows: i32,
        projection: *const u16,
        convolution: *const u16,
        a: *const u16,
        bias: *const u16,
        skip: *const u16,
        initial: *const f32,
        output: *mut u16,
        end: *mut f32,
        cpu: bool,
    ) -> i32;
    fn nemo_mamba_project(
        rows: i32,
        input: *mut c_void,
        norm: *mut c_void,
        weight: *mut c_void,
        history: *mut c_void,
        conv_weight: *mut c_void,
        conv_bias: *mut c_void,
        projected: *mut u16,
        convolved: *mut u16,
    ) -> i32;
    fn nemo_mamba_merge(
        rows: i32,
        scan: *mut c_void,
        projection: *mut c_void,
        residual: *mut c_void,
        norm: *mut c_void,
        weight: *mut c_void,
        output: *mut u16,
    ) -> i32;
    fn nemo_mamba_queue() -> *mut c_void;
    fn nemo_mamba_enqueue(scan: &AsyncScan, blit_command: &mut *mut c_void) -> i32;
    fn nemo_mamba_graph_barrier() -> i32;
}

fn metal_pointer(buffer: &Buffer) -> *mut c_void {
    objc2::rc::Retained::as_ptr(buffer).cast_mut().cast()
}

pub(crate) fn shared_queue() -> Result<Metal<dyn MTLCommandQueue>> {
    // The bridge transfers an owning reference to the pinned GPU stream's queue.
    unsafe { objc2::rc::Retained::from_raw(nemo_mamba_queue().cast()) }
        .context("pinned MLX Metal queue")
}

pub(crate) fn check_graphs() -> Result<()> {
    ensure!(
        unsafe { nemo_mamba_graph_barrier() } == 0,
        "asynchronous MLX Mamba graph failed"
    );
    Ok(())
}

#[repr(C)]
struct AsyncScan {
    rows: i32,
    replay_rows: i32,
    prior_rows: i32,
    projection: *mut c_void,
    convolution: *mut c_void,
    a: *mut c_void,
    bias: *mut c_void,
    skip: *mut c_void,
    prior_projection: *mut c_void,
    prior_convolution: *mut c_void,
    initial: *mut c_void,
    rolled: *mut c_void,
    output: *mut c_void,
    end: *mut c_void,
}

pub(crate) enum Mode {
    Off,
    Repair,
    All,
}

impl Mode {
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("NEMO_RUST_VERIFIER_MLX_SSM").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(Self::Off),
            Ok("repair") => Ok(Self::Repair),
            Ok("1") => Ok(Self::All),
            _ => bail!("NEMO_RUST_VERIFIER_MLX_SSM must be 0, repair, or 1"),
        }
    }

    pub(crate) fn repair_only(&self) -> bool {
        matches!(self, Self::Repair)
    }

    pub(crate) fn applies(&self, window: Window) -> bool {
        matches!(self, Self::All) || matches!(self, Self::Repair) && window.prefix > 0
    }
}

struct Scan<'a> {
    a: &'a Buffer,
    bias: &'a Buffer,
    skip: &'a Buffer,
}

impl Scan<'_> {
    fn run(
        &self,
        rows: usize,
        projection: &Buffer,
        conv: &Buffer,
        initial: Option<&Buffer>,
        output: Option<&Buffer>,
        end: &Buffer,
    ) -> Result<()> {
        // The native producer commands have completed. The buffers are
        // shared and MLX evaluates/copies all outputs before returning.
        let status = unsafe {
            nemo_cached_ssd(
                rows as i32,
                projection.contents().as_ptr().cast(),
                conv.contents().as_ptr().cast(),
                self.a.contents().as_ptr().cast(),
                self.bias.contents().as_ptr().cast(),
                self.skip.contents().as_ptr().cast(),
                initial.map_or(null(), |b| b.contents().as_ptr().cast()),
                output.map_or(std::ptr::null_mut(), |b| b.contents().as_ptr().cast()),
                end.contents().as_ptr().cast(),
                false,
            )
        };
        ensure!(status == 0, "pinned MLX Mamba scan failed");
        Ok(())
    }
}

impl Verifier {
    fn short_mamba_projection(
        &self,
        encoder: &Encoder,
        input: &Buffer,
        weights: &Buffer,
        dims: [usize; 3],
    ) -> Result<Buffer> {
        let output = self.scratch(dims[0] * dims[2] * 2)?;
        let dense = self
            .mlx_dense
            .as_ref()
            .context("native short Mamba requires MLX metallib")?;
        dense.dispatch_mamba(&self.device, encoder, [input, weights, &output], dims)?;
        Ok(output)
    }

    pub(crate) fn mamba_ssd(
        &self,
        hidden: &Buffer,
        i: usize,
        r: usize,
        window: Window,
        slot: &mut Option<Mamba>,
        gpu_submissions: &mut Vec<Submission>,
    ) -> Result<(Buffer, Submission)> {
        let w = |key: &str| &self.weights[&format!("{i}.{key}")];
        let dummy = &self.weights["one"];
        let state_bytes = STATE_FLOATS * size_of::<f32>();
        let scan = Scan {
            a: w("a"),
            bias: w("dt"),
            skip: w("skip"),
        };
        let prior = slot.as_ref();
        let exact = r <= 64
            && std::env::var_os("NEMO_RUST_VERIFIER_MLX_SSM_DENSE")
                .is_some_and(|value| value == "1");
        let native = std::env::var("NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE");
        let native_pre = exact && matches!(native.as_deref(), Ok("1" | "pre"));
        let native_post = exact && matches!(native.as_deref(), Ok("1" | "post"));
        let ffi_pre = exact && !native_pre;
        let ffi_post = exact && !native_post;
        let asynchronous = self.async_ssd && !ffi_pre && !ffi_post;

        let ((projection, conv, history), submitted) = self.submit(|e| {
            let history = prior
                .map(|prior| {
                    let tail = self.scratch(3 * CONV_ROW_BYTES)?;
                    self.run(
                        e,
                        "keep_history",
                        &[&prior.history, &prior.projection, &tail],
                        &[window.keep as u32],
                        size(6144, 3, 1),
                        size(64, 1, 1),
                    );
                    Ok::<_, anyhow::Error>(tail)
                })
                .transpose()?;
            let conv = self.scratch(r * CONV_ROW_BYTES)?;
            let projection = if ffi_pre {
                self.scratch(r * 10304 * 2)?
            } else {
                let x = self.scratch(r * 2688 * 2)?;
                self.run(
                    e,
                    "norm",
                    &[hidden, w("norm"), &x],
                    &[2688],
                    size(r * 672, 1, 1),
                    size(672, 1, 1),
                );
                let projection = if native_pre {
                    self.short_mamba_projection(e, &x, w("in"), [r, 2688, 10304])?
                } else {
                    self.linear(e, &x, &format!("{i}.in"), r, 2688, 10304)?
                };
                self.run(
                    e,
                    "convolution",
                    &[
                        &projection,
                        w("conv"),
                        w("bias"),
                        &conv,
                        history.as_ref().unwrap_or(dummy),
                    ],
                    &[u32::from(history.is_some())],
                    size(6144, r, 1),
                    size(64, 1, 1),
                );
                projection
            };
            Ok((projection, conv, history))
        })?;
        if !asynchronous {
            submitted.command.waitUntilCompleted();
            submitted.check()?;
            submitted.log("mamba_projection");
        }
        if ffi_pre {
            // The preceding native command and convolution history are complete.
            // The library retains no buffer past the synchronous call.
            let status = unsafe {
                nemo_mamba_project(
                    r as i32,
                    metal_pointer(hidden),
                    metal_pointer(w("norm")),
                    metal_pointer(w("in")),
                    history.as_ref().map_or(std::ptr::null_mut(), metal_pointer),
                    metal_pointer(w("conv")),
                    metal_pointer(w("bias")),
                    projection.contents().as_ptr().cast(),
                    conv.contents().as_ptr().cast(),
                )
            };
            ensure!(status == 0, "pinned MLX Mamba input projection failed");
        }

        let prewound = window.rewind_native_prefill && window.keep != 0;
        let initial = prior.and_then(|prior| {
            if window.rejected && !prewound {
                prior.initial.clone()
            } else {
                Some(prior.end.clone())
            }
        });
        let replay = prior.filter(|_| window.rejected && window.keep > 0 && !prewound);
        let rolled = replay.map(|_| self.scratch(state_bytes)).transpose()?;
        let out = self.scratch(r * 4096 * 2)?;
        let end = self.scratch(state_bytes)?;
        let initial = if asynchronous {
            let pointer =
                |buffer: Option<&Buffer>| buffer.map_or(std::ptr::null_mut(), metal_pointer);
            let invocation = AsyncScan {
                rows: r as i32,
                replay_rows: replay.map_or(0, |_| window.keep as i32),
                prior_rows: replay
                    .map_or(0, |prior| (prior.projection.length() / (10304 * 2)) as i32),
                projection: metal_pointer(&projection),
                convolution: metal_pointer(&conv),
                a: metal_pointer(scan.a),
                bias: metal_pointer(scan.bias),
                skip: metal_pointer(scan.skip),
                prior_projection: pointer(replay.map(|prior| &prior.projection)),
                prior_convolution: pointer(replay.map(|prior| &prior.convolution)),
                initial: pointer(initial.as_ref()),
                rolled: pointer(rolled.as_ref()),
                output: metal_pointer(&out),
                end: metal_pointer(&end),
            };
            // The MLX graph and the blit are committed on the producer's Metal
            // queue. The Rust buffers track GPU hazards across command buffers.
            let mut blit = std::ptr::null_mut();
            let status = unsafe { nemo_mamba_enqueue(&invocation, &mut blit) };
            ensure!(status == 0, "asynchronous Mamba graph submission failed");
            gpu_submissions.push(Submission {
                command: submitted.command.clone(),
                profile: submitted.profile,
            });
            if let Some(command) = unsafe { objc2::rc::Retained::from_raw(blit.cast()) } {
                gpu_submissions.push(Submission {
                    command,
                    profile: None,
                });
            }
            rolled.or(initial)
        } else {
            if let Some((prior, state)) = replay.zip(rolled.as_ref()) {
                scan.run(
                    window.keep,
                    &prior.projection,
                    &prior.convolution,
                    initial.as_ref(),
                    None,
                    state,
                )?;
            }
            let initial = rolled.or(initial);
            scan.run(r, &projection, &conv, initial.as_ref(), Some(&out), &end)?;
            initial
        };
        let history = history.map_or_else(|| self.buffer(&[0; 3 * CONV_ROW_BYTES]), Ok)?;
        let (y, submitted) = if ffi_post {
            let y = self.scratch(r * 2688 * 2)?;
            let status = unsafe {
                nemo_mamba_merge(
                    r as i32,
                    metal_pointer(&out),
                    metal_pointer(&projection),
                    metal_pointer(hidden),
                    metal_pointer(w("gate_norm")),
                    metal_pointer(w("out")),
                    y.contents().as_ptr().cast(),
                )
            };
            ensure!(status == 0, "pinned MLX Mamba output projection failed");
            (y, submitted)
        } else {
            self.submit(|e| {
                let gate = self.scratch(r * 4096 * 2)?;
                self.run(
                    e,
                    "gate_norm",
                    &[&out, &projection, w("gate_norm"), &gate],
                    &[],
                    size(8 * 128, r, 1),
                    size(128, 1, 1),
                );
                let y = if native_post {
                    self.short_mamba_projection(e, &gate, w("out"), [r, 4096, 2688])?
                } else {
                    self.linear(e, &gate, &format!("{i}.out"), r, 4096, 2688)?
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
            })?
        };
        *slot = Some(Mamba {
            projection,
            convolution: conv,
            scan_parameters: dummy.clone(),
            history,
            initial,
            end,
        });
        Ok((y, submitted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nine_row_scan_preserves_skip_and_advances_state_on_cpu() {
        let rows = 9;
        let projection = vec![0u16; rows * 10304];
        let mut conv = vec![0u16; rows * 6144];
        for row in conv.chunks_exact_mut(6144) {
            row[..4096].fill(0x3f80);
        }
        let a = [0u16; 64];
        let bias = [0u16; 64];
        let skip = [0x3f80u16; 64];
        let prior = vec![1.0f32; STATE_FLOATS];
        let mut y = vec![0u16; rows * 4096];
        let mut next = vec![0.0f32; STATE_FLOATS];
        let status = unsafe {
            nemo_cached_ssd(
                rows as i32,
                projection.as_ptr(),
                conv.as_ptr(),
                a.as_ptr(),
                bias.as_ptr(),
                skip.as_ptr(),
                prior.as_ptr(),
                y.as_mut_ptr(),
                next.as_mut_ptr(),
                true,
            )
        };
        assert_eq!(status, 0);
        assert!(y.iter().all(|&x| x == 0x3f80));
        assert!(next.iter().all(|&x| (x - 1.0 / 512.0).abs() < 1e-7));
    }
}
