pub mod chunks;
pub mod encoder;
pub mod engine;
pub mod frontend;
pub mod metal;
pub mod room;
pub mod safetensors;
pub mod tokenizer;
pub mod vocabulary;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_frontend_extracts_valid_frames() {
        let fe = frontend::MelFrontend::new();
        let audio: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.25)
            .collect();
        let (mel, seq_len) = fe.extract(&audio);
        assert_eq!(seq_len, 100);
        assert_eq!(mel.len(), 100 * frontend::N_MELS);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn metal_device_and_shaders_compile() {
        let gpu = metal::Gpu::open().expect("open Metal device");
        assert!(gpu.max_buffer_length() > 0);
        let enc_lib = gpu
            .compile_library(include_str!("shaders/encoder.metal"), true)
            .expect("compile encoder Metal 4 NAX library");
        let _ = enc_lib
            .pipeline("rmsnorm_quant_i8_d1280", &[])
            .expect("create rmsnorm pipeline");
        let dec_lib = gpu
            .compile_library(include_str!("shaders/decoder.metal"), true)
            .expect("compile decoder Metal 4 NAX library");
        let _ = dec_lib
            .pipeline("dec_gemv_rmsnorm_v16", &[])
            .expect("create decoder GEMV pipeline");
    }

    #[test]
    fn metal32_fallback_shaders_compile() {
        let gpu = metal::Gpu::open().expect("open Metal device");
        let enc_lib = gpu
            .compile_library(include_str!("shaders/encoder_m32.metal"), false)
            .expect("compile encoder Metal 3.2 fallback library");
        let _ = enc_lib
            .pipeline("nax_w8a8_64x64_bi", &[])
            .expect("create m32 linear pipeline");
        let _ = enc_lib
            .pipeline("nax_flash_d160_q32_k128", &[])
            .expect("create m32 flash pipeline");
        let dec_lib = gpu
            .compile_library(include_str!("shaders/decoder_m32.metal"), false)
            .expect("compile decoder Metal 3.2 fallback library");
        let _ = dec_lib
            .pipeline("dec_nax_i8_32x32", &[])
            .expect("create m32 decoder pipeline");
    }
}
