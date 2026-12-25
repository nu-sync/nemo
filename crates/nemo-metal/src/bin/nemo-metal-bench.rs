use anyhow::Result;
use clap::Parser;
use nemo_metal::encoder::{HIDDEN, MetalEncoder, NUM_LAYERS};
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Path to Nemo's pre-quantized w8a8 safetensors cache file.
    #[arg(long)]
    weights: PathBuf,
    /// Input [T, 1280] f32 binary file.
    #[arg(long)]
    input: PathBuf,
    /// Output [T, 1280] f32 binary file.
    #[arg(long)]
    output: PathBuf,
    /// Sequence length T.
    #[arg(long)]
    t_len: usize,
    /// Number of timed cold-SLC rounds.
    #[arg(long, default_value_t = 5)]
    rounds: usize,
    /// Number of warmup runs.
    #[arg(long, default_value_t = 2)]
    warmup: usize,
    /// Layers per command buffer (0 = all 48 in one CB).
    #[arg(long, default_value_t = 0)]
    chunk_layers: usize,
    /// Optional layer count override (default 48; set 1 for single-layer parity debug).
    #[arg(long, default_value_t = NUM_LAYERS)]
    num_layers: usize,
    /// Skip final out_norm (useful when num_layers < 48).
    #[arg(long, default_value_t = false)]
    no_out_norm: bool,
    /// Print pipeline occupancy stats and cold-SLC per-stage GPU breakdown.
    #[arg(long, default_value_t = false)]
    profile: bool,
}

#[derive(Serialize)]
struct BenchReport {
    t_len: usize,
    num_layers: usize,
    load_ms: f64,
    wall_median_ms: f64,
    gpu_median_ms: f64,
    wall_samples_ms: Vec<f64>,
    gpu_samples_ms: Vec<f64>,
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn main() -> Result<()> {
    let args = Args::parse();

    let t_load0 = Instant::now();
    let max_t = args.t_len.max(448);
    let mut enc = MetalEncoder::open(&args.weights, max_t)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let raw_in = fs::read(&args.input)?;
    let expected_bytes = args.t_len * HIDDEN * 4;
    anyhow::ensure!(
        raw_in.len() == expected_bytes,
        "input size {} != expected {}",
        raw_in.len(),
        expected_bytes
    );
    let input_f32: Vec<f32> = raw_in
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let apply_out_norm = !args.no_out_norm;

    for _ in 0..args.warmup {
        enc.load_input_f32(&input_f32, args.t_len)?;
        enc.run_layers(
            args.t_len,
            args.num_layers,
            apply_out_norm,
            args.chunk_layers,
            None,
        )?;
    }

    let mut wall_ms = Vec::with_capacity(args.rounds);
    let mut gpu_ms = Vec::with_capacity(args.rounds);

    for _ in 0..args.rounds {
        enc.load_input_f32(&input_f32, args.t_len)?;
        enc.evict_slc()?;
        let t0 = Instant::now();
        let g_ms = enc.run_layers(
            args.t_len,
            args.num_layers,
            apply_out_norm,
            args.chunk_layers,
            None,
        )?;
        let w_ms = t0.elapsed().as_secs_f64() * 1000.0;
        wall_ms.push(w_ms);
        gpu_ms.push(g_ms);
    }

    // Re-run once cleanly on input and dump output for parity verification.
    enc.load_input_f32(&input_f32, args.t_len)?;
    enc.run_layers(
        args.t_len,
        args.num_layers,
        apply_out_norm,
        args.chunk_layers,
        None,
    )?;
    let out_f32 = enc.read_output_f32(args.t_len, apply_out_norm)?;
    let mut out_bytes = Vec::with_capacity(out_f32.len() * 4);
    for v in out_f32 {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&args.output, out_bytes)?;

    if args.profile {
        enc.load_input_f32(&input_f32, args.t_len)?;
        enc.profile_stages(args.t_len)?;
    }

    let report = BenchReport {
        t_len: args.t_len,
        num_layers: args.num_layers,
        load_ms,
        wall_median_ms: median(wall_ms.clone()),
        gpu_median_ms: median(gpu_ms.clone()),
        wall_samples_ms: wall_ms,
        gpu_samples_ms: gpu_ms,
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
