use anyhow::{Result, ensure};
use libloading::Library;
use nemo_voice_cleanup::{DpdfNet2, HOP_SAMPLES, SAMPLE_RATE};
use std::ffi::{CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[repr(C)]
struct DpdfNetConfig {
    model: *const c_char,
    attenuation_limit_db: f32,
}

#[repr(C)]
struct SherpaConfig {
    gtcrn: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    dpdfnet: DpdfNetConfig,
    voxlock: [*const c_char; 3],
}

#[repr(C)]
struct SherpaAudio {
    samples: *const f32,
    n: i32,
    sample_rate: i32,
}

type Handle = *const c_void;
type CreateFn = unsafe extern "C" fn(*const SherpaConfig) -> Handle;
type RunFn = unsafe extern "C" fn(Handle, *const f32, i32, i32) -> *const SherpaAudio;
type FlushFn = unsafe extern "C" fn(Handle) -> *const SherpaAudio;
type FreeFn = unsafe extern "C" fn(*const SherpaAudio);
type DestroyFn = unsafe extern "C" fn(Handle);

struct SherpaDenoiser {
    handle: Handle,
    run: RunFn,
    flush: FlushFn,
    free: FreeFn,
    destroy: DestroyFn,
    _lib: Library,
}

impl SherpaDenoiser {
    fn open(dylib: &Path, model: &Path) -> Result<Self> {
        let model_c = CString::new(model.as_os_str().as_encoded_bytes())?;
        let cfg = SherpaConfig {
            gtcrn: c"".as_ptr(),
            num_threads: 1,
            debug: 0,
            provider: c"cpu".as_ptr(),
            dpdfnet: DpdfNetConfig {
                model: model_c.as_ptr(),
                attenuation_limit_db: 0.0,
            },
            voxlock: [c"".as_ptr(); 3],
        };
        unsafe {
            let lib = Library::new(dylib)?;
            let create = *lib.get::<CreateFn>(b"SherpaOnnxCreateOnlineSpeechDenoiser")?;
            let run = *lib.get::<RunFn>(b"SherpaOnnxOnlineSpeechDenoiserRun")?;
            let flush = *lib.get::<FlushFn>(b"SherpaOnnxOnlineSpeechDenoiserFlush")?;
            let free = *lib.get::<FreeFn>(b"SherpaOnnxDestroyDenoisedAudio")?;
            let destroy = *lib.get::<DestroyFn>(b"SherpaOnnxDestroyOnlineSpeechDenoiser")?;
            let handle = create(&cfg);
            ensure!(
                !handle.is_null(),
                "SherpaOnnxCreateOnlineSpeechDenoiser failed"
            );
            Ok(Self {
                handle,
                run,
                flush,
                free,
                destroy,
                _lib: lib,
            })
        }
    }

    fn process(&mut self, input: &[f32], end: bool, out: &mut Vec<f32>) -> Result<()> {
        unsafe {
            if !input.is_empty() {
                let res = (self.run)(
                    self.handle,
                    input.as_ptr(),
                    input.len() as i32,
                    SAMPLE_RATE as i32,
                );
                self.collect(res, out);
            }
            if end {
                let res = (self.flush)(self.handle);
                self.collect(res, out);
            }
        }
        Ok(())
    }

    unsafe fn collect(&self, res: *const SherpaAudio, out: &mut Vec<f32>) {
        unsafe {
            if let Some(a) = res.as_ref() {
                if a.n > 0 && !a.samples.is_null() {
                    out.extend_from_slice(std::slice::from_raw_parts(a.samples, a.n as usize));
                }
                (self.free)(res);
            }
        }
    }
}

impl Drop for SherpaDenoiser {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}

fn vendor_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/voice-cleanup");
    if dir.join("dpdfnet2_48khz_hr.onnx").is_file() {
        Some(dir)
    } else {
        None
    }
}

fn make_test_signal(len: usize) -> Vec<f32> {
    let mut state: u64 = 0x1234_5678_9abc_def0;
    (0..len)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let tone = 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.18 * (2.0 * std::f32::consts::PI * 660.0 * t).sin()
                + 0.10 * (2.0 * std::f32::consts::PI * 1800.0 * t).sin();
            // LCG pseudo-random white noise in [-0.08, 0.08].
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
            tone + 0.08 * u
        })
        .collect()
}

fn compare(label: &str, got: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch got={} expected={}",
        got.len(),
        expected.len()
    );
    let mut max_diff = 0.0f32;
    let mut max_idx = 0usize;
    let mut sum_sq = 0.0f64;
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
        sum_sq += (d as f64) * (d as f64);
    }
    let rms = (sum_sq / got.len() as f64).sqrt() as f32;
    let mid_max = got[HOP_SAMPLES..got.len() - HOP_SAMPLES]
        .iter()
        .zip(expected[HOP_SAMPLES..expected.len() - HOP_SAMPLES].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "{label}: len={} max_abs_diff={max_diff:.6e} (at idx {max_idx}) mid_max={mid_max:.6e} rms_diff={rms:.6e}",
        got.len()
    );
    (max_diff, rms)
}

#[test]
fn parity_with_sherpa_onnx() -> Result<()> {
    let Some(dir) = vendor_dir() else {
        println!("Skipping parity test: vendor/voice-cleanup/dpdfnet2_48khz_hr.onnx not found");
        return Ok(());
    };
    let model = dir.join("dpdfnet2_48khz_hr.onnx");
    let dylib = dir.join("libsherpa-onnx-c-api.dylib");
    if !dylib.is_file() {
        println!("Skipping parity test: libsherpa-onnx-c-api.dylib not found");
        return Ok(());
    }

    let signal = make_test_signal(SAMPLE_RATE as usize / 2); // 0.5 s = 24,000 samples

    let mut native = DpdfNet2::from_file(&model)?;

    // 1. Streaming 480-sample hops + end=true.
    let mut native_stream = Vec::new();
    for chunk in signal.chunks(HOP_SAMPLES) {
        native.process(chunk, false, &mut native_stream)?;
    }
    native.process(&[], true, &mut native_stream)?;

    let mut sherpa_stream = Vec::new();
    {
        let mut ref_dn = SherpaDenoiser::open(&dylib, &model)?;
        for chunk in signal.chunks(HOP_SAMPLES) {
            ref_dn.process(chunk, false, &mut sherpa_stream)?;
        }
        ref_dn.process(&[], true, &mut sherpa_stream)?;
    }

    let (stream_max, _stream_rms) = compare("streaming_480", &native_stream, &sherpa_stream);

    // 2. Whole-take + end=true after reset().
    let t_reset = Instant::now();
    native.reset();
    let reset_us = t_reset.elapsed().as_secs_f64() * 1e6;
    println!("reset() latency: {reset_us:.2} us");

    let mut native_whole = Vec::new();
    native.process(&signal, true, &mut native_whole)?;

    let mut sherpa_whole = Vec::new();
    {
        let mut ref_dn = SherpaDenoiser::open(&dylib, &model)?;
        ref_dn.process(&signal, true, &mut sherpa_whole)?;
    }

    let (whole_max, _whole_rms) = compare("whole_take", &native_whole, &sherpa_whole);

    // Verify streaming == whole-take bit-for-bit on native.
    assert_eq!(
        native_stream, native_whole,
        "native streaming != whole_take"
    );

    assert!(
        stream_max < 1e-4,
        "streaming max_abs_diff {stream_max:.6e} >= 1e-4"
    );
    assert!(
        whole_max < 1e-4,
        "whole_take max_abs_diff {whole_max:.6e} >= 1e-4"
    );
    Ok(())
}

#[test]
fn benchmark_hop_latency() -> Result<()> {
    let Some(dir) = vendor_dir() else {
        println!("Skipping benchmark: vendor/voice-cleanup/dpdfnet2_48khz_hr.onnx not found");
        return Ok(());
    };
    let model = dir.join("dpdfnet2_48khz_hr.onnx");
    let mut native = DpdfNet2::from_file(&model)?;
    let signal = make_test_signal(HOP_SAMPLES * 100); // 1.0 s = 100 hops
    let mut out = Vec::with_capacity(signal.len());

    // Warmup 10 hops.
    for chunk in signal[..HOP_SAMPLES * 10].chunks(HOP_SAMPLES) {
        native.process(chunk, false, &mut out)?;
    }
    native.reset();
    out.clear();

    // Measure 100 hops + flush.
    let t0 = Instant::now();
    for chunk in signal.chunks(HOP_SAMPLES) {
        native.process(chunk, false, &mut out)?;
    }
    native.process(&[], true, &mut out)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ms_per_hop = elapsed_ms / 100.0;
    println!(
        "Native DPDFNet2 benchmark (100 hops): total={elapsed_ms:.2} ms, {ms_per_hop:.3} ms/hop, 10-hop Stop flush={:.2} ms",
        ms_per_hop * 10.0
    );
    for (op, us, cnt) in native.profile_ops(20) {
        println!("  op {op:<12}: {us:7.1} us/hop ({cnt} nodes)");
    }

    // Also measure sherpa-onnx if available.
    let dylib = dir.join("libsherpa-onnx-c-api.dylib");
    if dylib.is_file() {
        let mut ref_dn = SherpaDenoiser::open(&dylib, &model)?;
        let mut ref_out = Vec::with_capacity(signal.len());
        let t1 = Instant::now();
        for chunk in signal.chunks(HOP_SAMPLES) {
            ref_dn.process(chunk, false, &mut ref_out)?;
        }
        ref_dn.process(&[], true, &mut ref_out)?;
        let ref_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "sherpa-onnx ORT benchmark (100 hops): total={ref_ms:.2} ms, {:.3} ms/hop, 10-hop Stop flush={:.2} ms (speedup: {:.2}x)",
            ref_ms / 100.0,
            ref_ms / 10.0,
            ref_ms / elapsed_ms
        );
    }

    Ok(())
}
