//! 100% native Rust + Apple Accelerate DPDFNet2 48 kHz HR speech denoiser.
//!
//! Directly parses `dpdfnet2_48khz_hr.onnx` and executes all 493 graph nodes
//! using Apple Accelerate (`cblas_sgemm`, `cblas_sgemv`, `vDSP_DFT_zrop`) with
//! zero ONNX Runtime / sherpa-onnx C++ dependencies and zero per-frame heap
//! allocations.

mod accelerate;
mod graph;
mod onnx;
mod simd;
mod stft;

use anyhow::{Context, Result, ensure};
use graph::{CompiledGraph, Workspace};
use std::path::Path;
use stft::{FREQ_BINS, StreamingStft};

pub const SAMPLE_RATE: u32 = 48_000;
pub const HOP_SAMPLES: usize = stft::HOP;
pub const FFT_SAMPLES: usize = stft::N_FFT;

pub struct DpdfNet2 {
    graph: CompiledGraph,
    workspace: Workspace,
    stft: StreamingStft,
    initial_state: Vec<f32>,
    state: Vec<f32>,
    next_state: Vec<f32>,
}

impl DpdfNet2 {
    /// Load and compile `dpdfnet2_48khz_hr.onnx` once. Reusable across recordings via `reset()`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Load and compile from in-memory ONNX bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let model = onnx::parse_onnx(bytes)?;

        let state_size: usize = model
            .metadata
            .get("state_size")
            .context("ONNX metadata missing state_size")?
            .parse()?;
        let erb_norm_size: usize = model
            .metadata
            .get("erb_norm_state_size")
            .context("ONNX metadata missing erb_norm_state_size")?
            .parse()?;
        let spec_norm_size: usize = model
            .metadata
            .get("spec_norm_state_size")
            .context("ONNX metadata missing spec_norm_state_size")?
            .parse()?;

        let erb_init = parse_csv_f32(
            model
                .metadata
                .get("erb_norm_init")
                .context("ONNX metadata missing erb_norm_init")?,
        )?;
        let spec_init = parse_csv_f32(
            model
                .metadata
                .get("spec_norm_init")
                .context("ONNX metadata missing spec_norm_init")?,
        )?;
        ensure!(
            erb_init.len() == erb_norm_size && spec_init.len() == spec_norm_size,
            "Norm state init size mismatch"
        );
        ensure!(
            erb_norm_size + spec_norm_size <= state_size,
            "Norm state exceeds total state_size"
        );

        let mut initial_state = vec![0.0f32; state_size];
        initial_state[..erb_norm_size].copy_from_slice(&erb_init);
        initial_state[erb_norm_size..erb_norm_size + spec_norm_size].copy_from_slice(&spec_init);

        let graph = CompiledGraph::compile(&model, FREQ_BINS * 2, state_size)?;
        let workspace = graph.new_workspace();
        let stft = StreamingStft::new()?;
        let state = initial_state.clone();
        let next_state = vec![0.0f32; state_size];

        Ok(Self {
            graph,
            workspace,
            stft,
            initial_state,
            state,
            next_state,
        })
    }

    /// Reset STFT overlap-add buffers and recurrent state to initial values (< 0.05 ms).
    pub fn reset(&mut self) {
        self.stft.reset();
        self.state.copy_from_slice(&self.initial_state);
    }

    /// Process 48 kHz mono `f32` audio samples, appending denoised samples to `out`.
    /// Set `end = true` on the final call to flush remaining buffered audio.
    pub fn process(&mut self, input: &[f32], end: bool, out: &mut Vec<f32>) -> Result<()> {
        let graph = &self.graph;
        let ws = &mut self.workspace;
        let state = &mut self.state;
        let next_state = &mut self.next_state;

        self.stft
            .push_and_process(input, end, out, |spec_in, spec_out| {
                graph.run_frame(ws, spec_in, state, spec_out, next_state);
                std::mem::swap(state, next_state);
                Ok(())
            })
    }

    /// Run a single raw STFT spectrum frame `[481 * 2]` through the neural network.
    pub fn run_raw_frame(
        &mut self,
        spec_in: &[f32; FREQ_BINS * 2],
        spec_out: &mut [f32; FREQ_BINS * 2],
    ) {
        self.graph.run_frame(
            &mut self.workspace,
            spec_in,
            &self.state,
            spec_out,
            &mut self.next_state,
        );
        std::mem::swap(&mut self.state, &mut self.next_state);
    }

    pub fn profile_ops(&mut self, iters: usize) -> Vec<(&'static str, f64, usize)> {
        let spec = [0.01f32; FREQ_BINS * 2];
        self.graph
            .profile_frame(&mut self.workspace, &spec, &self.state, iters)
    }
}

fn parse_csv_f32(s: &str) -> Result<Vec<f32>> {
    s.split(',')
        .map(|tok| tok.trim().parse::<f32>().map_err(Into::into))
        .collect()
}
