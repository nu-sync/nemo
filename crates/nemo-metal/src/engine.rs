//! Complete end-to-end Cohere Transcribe 2 (2B) inference engine on Rust + Apple Metal 4 NAX.
//!
//! Pipeline: 16 kHz PCM -> Log-Mel FFT (CPU) -> Conv2D Subsampler (Metal) ->
//! 48L FastConformer `w8a8` Encoder (Metal 4 NAX) -> Encoder Bridge + Cross-KV Mega ->
//! 8L GQA `nax_i8` Decoder (1-pass `verify_and_continue` + single-CB `M=1` GEMV) -> Text.

use crate::chunks::{first_chunk_end, join_text};
use crate::encoder::{HEAD_DIM, HEADS, HIDDEN, INTER, NUM_LAYERS};
use crate::frontend::{MelFrontend, N_MELS};
use crate::metal::{Buf, CmdEncoder, Gpu, Library, Pipe, ResidencySet};
use crate::room::Room;
use crate::safetensors::PackedWeights;
use crate::tokenizer::{CohereTokenizer, EOS_TOKEN_ID};
use crate::vocabulary::{VocabularyBias, VocabularyLoader};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const ENCODER_MSL: &str = include_str!("shaders/encoder.metal");
const DECODER_MSL: &str = include_str!("shaders/decoder.metal");
const ENCODER_M32_MSL: &str = include_str!("shaders/encoder_m32.metal");
const DECODER_M32_MSL: &str = include_str!("shaders/decoder_m32.metal");

const DEC_LAYERS: usize = 8;
const DEC_HIDDEN: usize = 1024;
const DEC_INTER: usize = 3072;
const DEC_HEADS: usize = 8;
const DEC_KV_HEADS: usize = 4;
const DEC_HEAD_DIM: usize = 128;
const VOCAB_SIZE: usize = 16384;
const MAX_KV: usize = 1024;
const MAX_MEL_T: usize = 3600; // 36 s @ 100 Hz
const MAX_ENC_T: usize = 460; // 36 s @ 12.5 Hz

#[repr(C)]
#[derive(Clone, Copy)]
struct LinParams {
    m: i32,
    k: i32,
    n: i32,
    _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SubConvParams {
    h_in: i32,
    w_in: i32,
    h_out: i32,
    w_out: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecQkvParams {
    m: i32,
    offset: i32,
    max_kv: i32,
    _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecAttnParams {
    m: i32,
    kv_len: i32,
    offset: i32,
    kv_stride: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecAttnSplitParams {
    kv_len: i32,
    offset: i32,
    kv_stride: i32,
    splits: i32,
}

const DEC_ATTN_MAX_SPLITS: usize = 8;
const DEC_ATTN_PARTIAL_STRIDE: usize = 132;

/// Number of split-K partitions for an M=1 attention call. Small KV windows use
/// the single-pass flat kernel; from 32 tokens up, spread work across 4–8 splits.
fn dec_attention_split_count(max_k: usize) -> usize {
    if max_k < 32 {
        1
    } else {
        max_k.div_ceil(16).clamp(4, DEC_ATTN_MAX_SPLITS)
    }
}

/// First LM-head row needed for a prefill of `m` tokens whose fixed prompt has
/// `prompt_len` tokens: only predictions from the last prompt token onward are used.
fn lm_head_start_pos(m: usize, prompt_len: usize) -> usize {
    if m == 0 || prompt_len == 0 {
        return 0;
    }
    prompt_len.saturating_sub(1).min(m - 1)
}

struct EncLayerOff {
    norm_ff1_w: u64,
    ff1_gu_w: u64,
    ff1_gu_s: u64,
    ff1_gu_b: u64,
    ff1_dn_w: u64,
    ff1_dn_s: u64,
    ff1_dn_b: u64,
    norm_attn_w: u64,
    qkv_w: u64,
    qkv_s: u64,
    q_norm_w: u64,
    k_norm_w: u64,
    rope_inv_freq: u64,
    o_w: u64,
    o_s: u64,
    o_b: u64,
    norm_conv_w: u64,
    pw1_w: u64,
    pw1_s: u64,
    pw1_b: u64,
    dw_w_kd: u64,
    bn_scale: u64,
    bn_bias: u64,
    pw2_w: u64,
    pw2_s: u64,
    pw2_b: u64,
    norm_ff2_w: u64,
    ff2_gu_w: u64,
    ff2_gu_s: u64,
    ff2_gu_b: u64,
    ff2_dn_w: u64,
    ff2_dn_s: u64,
    ff2_dn_b: u64,
}

struct SubOff {
    c0_w: u64,
    c0_b: u64,
    c2_w: u64,
    c2_b: u64,
    c3_w: u64,
    c3_b: u64,
    c5_w: u64,
    c5_b: u64,
    c6_w: u64,
    c6_b: u64,
    lin_w: u64,
    lin_b: u64,
}

struct DecLayerOff {
    in_norm_w: u64,
    qkv_wq: u64,
    qkv_s: u64,
    sq_norm_w: u64,
    sk_norm_w: u64,
    so_wq: u64,
    so_s: u64,
    post_norm_w: u64,
    cq_wq: u64,
    cq_s: u64,
    cq_norm_w: u64,
    co_wq: u64,
    co_s: u64,
    fin_norm_w: u64,
    gu_wq: u64,
    gu_s: u64,
    dn_wq: u64,
    dn_s: u64,
}

struct AllPipes {
    // Encoder
    f32_to_bf16: Pipe,
    rmsnorm_quant_i8: Pipe,
    rmsnorm_bf16: Pipe,
    fused_swiglu_quant_i8: Pipe,
    w8a8_64x64_bi: Pipe,
    w8a8_dksk_32x32_k2_bi: Pipe,
    w8a8_64x32_bi_rh: Pipe,
    w8a8_dksk_32x32_k4_bi_rh: Pipe,
    w8a8_64x64: Pipe,
    w8a8_dksk_32x32_k2: Pipe,
    w8a8_64x32_bi: Pipe,
    w8a8_dksk_32x32_k4_bi: Pipe,
    w8a16_64x32_bi_r1: Pipe,
    w8a16_dksk_32x32_k4_bi_r1: Pipe,
    qkv_norm_rope: Pipe,
    flash_q16_k64: Pipe,
    flash_q32_k128: Pipe,
    flash_q16_k256: Pipe,
    flash_tiled: Pipe,
    oproj_sk_16x32_k8: Pipe,
    oproj_sk_32x32_k4: Pipe,
    oproj_coop_64x32: Pipe,
    glu_dwconv: Pipe,

    // Metal 4 optional pipelines (None on M32 fallback)
    w8a8_dksk_32x16_k4_bi: Option<Pipe>,
    w8a8_dksk_32x16_k4_bi_rh: Option<Pipe>,
    w8a16_dksk_32x16_k4_bi_r1: Option<Pipe>,
    oproj_sk_32x16_k4: Option<Pipe>,

    // Subsampler + Bridge + Decoder
    sub_conv0_silu: Pipe,
    sub_dwconv2d: Pipe,
    sub_pwconv2d_silu: Pipe,
    sub_transpose_flatten: Pipe,
    sub_linear_nax: Pipe,
    enc_bridge_bf16: Pipe,

    dec_nax_32x32: Pipe,
    dec_nax_32x32_res: Pipe,
    dec_nax_32x64: Pipe,
    dec_embed_i8: Pipe,
    dec_rmsnorm_1024: Pipe,
    dec_cross_kv_split: Pipe,
    dec_qkv_norm_rope_cache: Pipe,
    dec_cq_norm_transpose: Pipe,
    dec_swiglu_3072: Pipe,
    dec_attention_flat: Pipe,
    dec_gemv_rmsnorm_v16: Pipe,
    dec_gemv_rmsnorm_swiglu_v16: Pipe,
    dec_gemv_res_v16: Pipe,
    dec_argmax_16384: Pipe,
    dec_attention_splitk_partial: Option<Pipe>,
    dec_attention_splitk_combine: Option<Pipe>,
    dec_gemv_1024_r1_v16: Option<Pipe>,
    dec_gemv_1024_r4_v16: Option<Pipe>,
    dec_gemv_1024_res_r1_v16: Option<Pipe>,
    dec_gemv_3072_res_r1_v16: Option<Pipe>,
    dec_gemv_1024_swiglu_r1_v16: Option<Pipe>,
}

pub struct TranscribeResult {
    pub text: String,
    pub tokens: Vec<u32>,
    pub encode_ms: f32,
    pub decode_ms: f32,
    pub total_ms: f32,
    pub cancelled: bool,
}

pub struct CohereMetalEngine {
    gpu: Gpu,
    weights: PackedWeights,
    _residency: ResidencySet,
    _enc_lib: Library,
    _dec_lib: Library,
    pipes: AllPipes,
    frontend: MelFrontend,
    pub tokenizer: CohereTokenizer,
    vocab_loader: VocabularyLoader,

    sub_off: SubOff,
    enc_layers: Vec<EncLayerOff>,
    enc_out_norm_w: u64,
    enc_bridge_w: u64,

    dec_layers: Vec<DecLayerOff>,
    dec_ck_norm_w_all: u64,
    dec_cross_kv_wq: u64,
    dec_cross_kv_s: u64,
    dec_embed_wq: u64,
    dec_embed_s: u64,
    dec_norm_w: u64,
    dec_rope_inv_freq: u64,

    // Static activation arenas (zero per-call Metal allocations)
    mel_f32: Buf,
    mel_bf16: Buf,
    sub_a: Buf,
    sub_b: Buf,
    x_a: Buf,
    x_b: Buf,
    h_q: Buf,
    h_s: Buf,
    gu_buf: Buf,
    q_buf: Buf,
    k_buf: Buf,
    v_buf: Buf,
    o_buf: Buf,
    dummy: Buf,

    // Decoder static buffers
    mem_buf: Buf,           // [MAX_ENC_T, 1024] bf16
    ckv_raw: Buf,           // [MAX_ENC_T, 16384] bf16
    ck_buf: Buf,            // [8, 8, MAX_ENC_T, 128] bf16
    cv_buf: Buf,            // [8, 8, MAX_ENC_T, 128] bf16
    sk_bufs: Vec<Buf>,      // 8 x [4, MAX_KV, 128] bf16
    sv_bufs: Vec<Buf>,      // 8 x [4, MAX_KV, 128] bf16
    dec_ids: Buf,           // [MAX_KV] u32
    dec_x_a: Buf,           // [MAX_KV, 1024] bf16
    dec_x_b: Buf,           // [MAX_KV, 1024] bf16
    dec_h: Buf,             // [MAX_KV, 1024] bf16
    dec_qkv: Buf,           // [MAX_KV, 2048] bf16
    dec_q: Buf,             // [8, MAX_KV, 128] bf16
    dec_att: Buf,           // [MAX_KV, 1024] bf16
    dec_gu: Buf,            // [MAX_KV, 6144] bf16
    dec_mid: Buf,           // [MAX_KV, 3072] bf16
    dec_logits: Buf,        // [MAX_KV, 16384] bf16
    dec_out_ids: Buf,       // [MAX_KV] u32
    dec_attn_partials: Buf, // [DEC_HEADS, splits, 132] f32
}

impl CohereMetalEngine {
    pub fn open(model_dir: &Path, w8a8_cache_path: Option<&Path>) -> Result<Self> {
        let gpu = Gpu::open()?;
        let weights = match w8a8_cache_path {
            Some(p) => PackedWeights::load(&gpu, p)?,
            None => match PackedWeights::load_from_raw_model(&gpu, model_dir) {
                Ok(w) => w,
                Err(_) => PackedWeights::load(&gpu, &find_w8a8_cache()?)?,
            },
        };
        let force_m32 = std::env::var("NEMO_METAL_FORCE_M32").as_deref() == Ok("1");
        let (enc_lib, dec_lib) = if !force_m32 {
            match (
                gpu.compile_library(ENCODER_MSL, true),
                gpu.compile_library(DECODER_MSL, true),
            ) {
                (Ok(el), Ok(dl)) => (el, dl),
                _ => (
                    gpu.compile_library(ENCODER_M32_MSL, false)?,
                    gpu.compile_library(DECODER_M32_MSL, false)?,
                ),
            }
        } else {
            (
                gpu.compile_library(ENCODER_M32_MSL, false)?,
                gpu.compile_library(DECODER_M32_MSL, false)?,
            )
        };

        let pipes = AllPipes {
            f32_to_bf16: enc_lib.pipeline("f32_to_bf16", &[])?,
            rmsnorm_quant_i8: enc_lib.pipeline("rmsnorm_quant_i8_d1280", &[])?,
            rmsnorm_bf16: enc_lib.pipeline("rmsnorm_bf16_d1280", &[])?,
            fused_swiglu_quant_i8: enc_lib.pipeline("fused_swiglu_quant_i8_3840", &[])?,
            w8a8_64x64_bi: enc_lib.pipeline("nax_w8a8_64x64_bi", &[])?,
            w8a8_dksk_32x32_k2_bi: enc_lib.pipeline("nax_w8a8_dksk_32x32_k2_bi", &[])?,
            w8a8_64x32_bi_rh: enc_lib.pipeline("nax_w8a8_64x32_bi_rh", &[])?,
            w8a8_dksk_32x32_k4_bi_rh: enc_lib.pipeline("nax_w8a8_dksk_32x32_k4_bi_rh", &[])?,
            w8a8_64x64: enc_lib.pipeline("nax_w8a8_64x64", &[])?,
            w8a8_dksk_32x32_k2: enc_lib.pipeline("nax_w8a8_dksk_32x32_k2", &[])?,
            w8a8_64x32_bi: enc_lib.pipeline("nax_w8a8_64x32_bi", &[])?,
            w8a8_dksk_32x32_k4_bi: enc_lib.pipeline("nax_w8a8_dksk_32x32_k4_bi", &[])?,
            w8a16_64x32_bi_r1: enc_lib.pipeline("nax_w8a16_64x32_bi_r1", &[])?,
            w8a16_dksk_32x32_k4_bi_r1: enc_lib.pipeline("nax_w8a16_dksk_32x32_k4_bi_r1", &[])?,
            qkv_norm_rope: enc_lib.pipeline("qkv_norm_rope_h8_d160", &[])?,
            flash_q16_k64: enc_lib.pipeline("nax_flash_d160_q16_k64", &[])?,
            flash_q32_k128: enc_lib.pipeline("nax_flash_d160_q32_k128", &[])?,
            flash_q16_k256: enc_lib.pipeline("nax_flash_d160_q16_k256", &[])?,
            flash_tiled: enc_lib.pipeline("nax_flash_d160_tiled", &[])?,
            oproj_sk_16x32_k8: enc_lib.pipeline("nax_oproj_sk_16x32_k8", &[])?,
            oproj_sk_32x32_k4: enc_lib.pipeline("nax_oproj_sk_32x32_k4", &[])?,
            oproj_coop_64x32: enc_lib.pipeline("nax_oproj_coop_64x32", &[])?,
            glu_dwconv: enc_lib.pipeline("glu_dwconv1d_k9_bn_silu", &[])?,
            w8a8_dksk_32x16_k4_bi: enc_lib.pipeline("nax_w8a8_dksk_32x16_k4_bi", &[]).ok(),
            w8a8_dksk_32x16_k4_bi_rh: enc_lib.pipeline("nax_w8a8_dksk_32x16_k4_bi_rh", &[]).ok(),
            w8a16_dksk_32x16_k4_bi_r1: enc_lib.pipeline("nax_w8a16_dksk_32x16_k4_bi_r1", &[]).ok(),
            oproj_sk_32x16_k4: enc_lib.pipeline("nax_oproj_sk_32x16_k4", &[]).ok(),

            sub_conv0_silu: dec_lib.pipeline("sub_conv0_silu", &[])?,
            sub_dwconv2d: dec_lib.pipeline("sub_dwconv2d", &[])?,
            sub_pwconv2d_silu: dec_lib.pipeline("sub_pwconv2d_silu", &[])?,
            sub_transpose_flatten: dec_lib.pipeline("sub_transpose_flatten", &[])?,
            sub_linear_nax: dec_lib.pipeline("sub_linear_nax", &[])?,
            enc_bridge_bf16: dec_lib.pipeline("enc_bridge_bf16", &[])?,

            dec_nax_32x32: dec_lib.pipeline("dec_nax_i8_32x32", &[])?,
            dec_nax_32x32_res: dec_lib.pipeline("dec_nax_i8_32x32_res", &[])?,
            dec_nax_32x64: dec_lib.pipeline("dec_nax_i8_32x64", &[])?,
            dec_embed_i8: dec_lib.pipeline("dec_embed_i8", &[])?,
            dec_rmsnorm_1024: dec_lib.pipeline("dec_rmsnorm_1024", &[])?,
            dec_cross_kv_split: dec_lib.pipeline("dec_cross_kv_split", &[])?,
            dec_qkv_norm_rope_cache: dec_lib.pipeline("dec_qkv_norm_rope_cache", &[])?,
            dec_cq_norm_transpose: dec_lib.pipeline("dec_cq_norm_transpose", &[])?,
            dec_swiglu_3072: dec_lib.pipeline("dec_swiglu_3072", &[])?,
            dec_attention_flat: dec_lib.pipeline("dec_attention_flat", &[])?,
            dec_gemv_rmsnorm_v16: dec_lib.pipeline("dec_gemv_rmsnorm_v16", &[])?,
            dec_gemv_rmsnorm_swiglu_v16: dec_lib.pipeline("dec_gemv_rmsnorm_swiglu_v16", &[])?,
            dec_gemv_res_v16: dec_lib.pipeline("dec_gemv_res_v16", &[])?,
            dec_argmax_16384: dec_lib.pipeline("dec_argmax_16384", &[])?,
            dec_attention_splitk_partial: dec_lib
                .pipeline("dec_attention_splitk_partial", &[])
                .ok(),
            dec_attention_splitk_combine: dec_lib
                .pipeline("dec_attention_splitk_combine", &[])
                .ok(),
            dec_gemv_1024_r1_v16: dec_lib.pipeline("dec_gemv_1024_r1_v16", &[]).ok(),
            dec_gemv_1024_r4_v16: dec_lib.pipeline("dec_gemv_1024_r4_v16", &[]).ok(),
            dec_gemv_1024_res_r1_v16: dec_lib.pipeline("dec_gemv_1024_res_r1_v16", &[]).ok(),
            dec_gemv_3072_res_r1_v16: dec_lib.pipeline("dec_gemv_3072_res_r1_v16", &[]).ok(),
            dec_gemv_1024_swiglu_r1_v16: dec_lib.pipeline("dec_gemv_1024_swiglu_r1_v16", &[]).ok(),
        };

        let sub_off = SubOff {
            c0_w: weights.offset("p.model.encoder.subsampler.layers.0.weight")?,
            c0_b: weights.offset("p.model.encoder.subsampler.layers.0.bias")?,
            c2_w: weights.offset("p.model.encoder.subsampler.layers.2.weight")?,
            c2_b: weights.offset("p.model.encoder.subsampler.layers.2.bias")?,
            c3_w: weights.offset("p.model.encoder.subsampler.layers.3.weight")?,
            c3_b: weights.offset("p.model.encoder.subsampler.layers.3.bias")?,
            c5_w: weights.offset("p.model.encoder.subsampler.layers.5.weight")?,
            c5_b: weights.offset("p.model.encoder.subsampler.layers.5.bias")?,
            c6_w: weights.offset("p.model.encoder.subsampler.layers.6.weight")?,
            c6_b: weights.offset("p.model.encoder.subsampler.layers.6.bias")?,
            lin_w: weights.offset("p.model.encoder.subsampler.linear.weight")?,
            lin_b: weights.offset("p.model.encoder.subsampler.linear.bias")?,
        };

        let mut enc_layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            enc_layers.push(EncLayerOff {
                norm_ff1_w: weights.offset(&format!(
                    "p.model.encoder.layers.{i}.norm_feed_forward1.weight"
                ))?,
                ff1_gu_w: weights.offset(&format!("e.{i}.ff1._q_gu_w"))?,
                ff1_gu_s: weights.offset(&format!("e.{i}.ff1._q_gu_s"))?,
                ff1_gu_b: weights.offset(&format!("e.{i}.ff1._gate_up_b"))?,
                ff1_dn_w: weights.offset(&format!("e.{i}.ff1._q_dn_w"))?,
                ff1_dn_s: weights.offset(&format!("e.{i}.ff1._q_dn_s"))?,
                ff1_dn_b: weights.offset(&format!("e.{i}.ff1._q_dn_b"))?,
                norm_attn_w: weights
                    .offset(&format!("p.model.encoder.layers.{i}.norm_self_att.weight"))?,
                qkv_w: weights.offset(&format!("e.{i}.attn._q_qkv_w"))?,
                qkv_s: weights.offset(&format!("e.{i}.attn._q_qkv_s"))?,
                q_norm_w: weights.offset(&format!(
                    "p.model.encoder.layers.{i}.self_attn.q_norm.weight"
                ))?,
                k_norm_w: weights.offset(&format!(
                    "p.model.encoder.layers.{i}.self_attn.k_norm.weight"
                ))?,
                rope_inv_freq: weights.offset(&format!("e.{i}.attn._rope_inv_freq"))?,
                o_w: weights.offset(&format!("e.{i}.attn._q_o_w"))?,
                o_s: weights.offset(&format!("e.{i}.attn._q_o_s"))?,
                o_b: weights.offset(&format!("e.{i}.attn._q_o_b"))?,
                norm_conv_w: weights
                    .offset(&format!("p.model.encoder.layers.{i}.norm_conv.weight"))?,
                pw1_w: weights.offset(&format!("e.{i}.conv._q_pw1_w"))?,
                pw1_s: weights.offset(&format!("e.{i}.conv._q_pw1_s"))?,
                pw1_b: weights.offset(&format!("e.{i}.conv._pw1_b"))?,
                dw_w_kd: weights.offset(&format!("e.{i}.conv._dw_w_kd"))?,
                bn_scale: weights.offset(&format!("e.{i}.conv._bn_scale"))?,
                bn_bias: weights.offset(&format!("e.{i}.conv._bn_bias"))?,
                pw2_w: weights.offset(&format!("e.{i}.conv._q_pw2_w"))?,
                pw2_s: weights.offset(&format!("e.{i}.conv._q_pw2_s"))?,
                pw2_b: weights.offset(&format!("e.{i}.conv._pw2_b"))?,
                norm_ff2_w: weights.offset(&format!(
                    "p.model.encoder.layers.{i}.norm_feed_forward2.weight"
                ))?,
                ff2_gu_w: weights.offset(&format!("e.{i}.ff2._q_gu_w"))?,
                ff2_gu_s: weights.offset(&format!("e.{i}.ff2._q_gu_s"))?,
                ff2_gu_b: weights.offset(&format!("e.{i}.ff2._gate_up_b"))?,
                ff2_dn_w: weights.offset(&format!("e.{i}.ff2._q_dn_w"))?,
                ff2_dn_s: weights.offset(&format!("e.{i}.ff2._q_dn_s"))?,
                ff2_dn_b: weights.offset(&format!("e.{i}.ff2._q_dn_b"))?,
            });
        }

        let mut dec_layers = Vec::with_capacity(DEC_LAYERS);
        for i in 0..DEC_LAYERS {
            dec_layers.push(DecLayerOff {
                in_norm_w: weights.offset(&format!("d.layers.{i}.in_norm_w"))?,
                qkv_wq: weights.offset(&format!("d.layers.{i}.qkv_proj.wq"))?,
                qkv_s: weights.offset(&format!("d.layers.{i}.qkv_proj.scales"))?,
                sq_norm_w: weights.offset(&format!("d.layers.{i}.sq_norm_w"))?,
                sk_norm_w: weights.offset(&format!("d.layers.{i}.sk_norm_w"))?,
                so_wq: weights.offset(&format!("d.layers.{i}.so_proj.wq"))?,
                so_s: weights.offset(&format!("d.layers.{i}.so_proj.scales"))?,
                post_norm_w: weights.offset(&format!("d.layers.{i}.post_norm_w"))?,
                cq_wq: weights.offset(&format!("d.layers.{i}.cq_proj.wq"))?,
                cq_s: weights.offset(&format!("d.layers.{i}.cq_proj.scales"))?,
                cq_norm_w: weights.offset(&format!("d.layers.{i}.cq_norm_w"))?,
                co_wq: weights.offset(&format!("d.layers.{i}.co_proj.wq"))?,
                co_s: weights.offset(&format!("d.layers.{i}.co_proj.scales"))?,
                fin_norm_w: weights.offset(&format!("d.layers.{i}.fin_norm_w"))?,
                gu_wq: weights.offset(&format!("d.layers.{i}.gate_up.wq"))?,
                gu_s: weights.offset(&format!("d.layers.{i}.gate_up.scales"))?,
                dn_wq: weights.offset(&format!("d.layers.{i}.down_proj.wq"))?,
                dn_s: weights.offset(&format!("d.layers.{i}.down_proj.scales"))?,
            });
        }

        let enc_out_norm_w = weights.offset("p.model.encoder.out_norm.weight")?;
        let enc_bridge_w = weights.offset("p.model.decoder.proj.weight")?;
        let dec_ck_norm_w_all = weights.offset("d.ck_norm_w_all")?;
        let dec_cross_kv_wq = weights.offset("d.cross_kv_mega.wq")?;
        let dec_cross_kv_s = weights.offset("d.cross_kv_mega.scales")?;
        let dec_embed_wq = weights.offset("d.embed_tokens.linear.wq")?;
        let dec_embed_s = weights.offset("d.embed_tokens.linear.scales")?;
        let dec_norm_w = weights.offset("d.norm_w")?;
        let dec_rope_inv_freq = weights.offset("d.rope_inv_freq")?;

        // Allocate static arenas
        let mel_f32 = gpu.buffer((MAX_MEL_T * N_MELS * 4) as u64)?;
        let mel_bf16 = gpu.buffer((MAX_MEL_T * N_MELS * 2) as u64)?;
        let sub_a = gpu.buffer(((MAX_MEL_T / 2 + 1) * 64 * 256 * 2) as u64)?;
        let sub_b = gpu.buffer(((MAX_MEL_T / 2 + 1) * 64 * 256 * 2) as u64)?;
        let x_a = gpu.buffer((MAX_ENC_T * HIDDEN * 2) as u64)?;
        let x_b = gpu.buffer((MAX_ENC_T * HIDDEN * 2) as u64)?;
        let h_q = gpu.buffer((MAX_ENC_T * INTER) as u64)?;
        let h_s = gpu.buffer((MAX_ENC_T * 4) as u64)?;
        let gu_buf = gpu.buffer((MAX_ENC_T * 2 * INTER * 2) as u64)?;
        let q_buf = gpu.buffer((HEADS * MAX_ENC_T * HEAD_DIM * 2) as u64)?;
        let k_buf = gpu.buffer((HEADS * MAX_ENC_T * HEAD_DIM * 2) as u64)?;
        let v_buf = gpu.buffer((HEADS * MAX_ENC_T * HEAD_DIM * 2) as u64)?;
        let o_buf = gpu.buffer((HEADS * MAX_ENC_T * HEAD_DIM * 2) as u64)?;
        let dummy = gpu.buffer(64)?;

        let mem_buf = gpu.buffer((MAX_ENC_T * DEC_HIDDEN * 2) as u64)?;
        let ckv_raw = gpu.buffer((MAX_ENC_T * 16384 * 2) as u64)?;
        let ck_buf = gpu.buffer((DEC_LAYERS * DEC_HEADS * MAX_ENC_T * DEC_HEAD_DIM * 2) as u64)?;
        let cv_buf = gpu.buffer((DEC_LAYERS * DEC_HEADS * MAX_ENC_T * DEC_HEAD_DIM * 2) as u64)?;
        let mut sk_bufs = Vec::with_capacity(DEC_LAYERS);
        let mut sv_bufs = Vec::with_capacity(DEC_LAYERS);
        for _ in 0..DEC_LAYERS {
            sk_bufs.push(gpu.buffer((DEC_KV_HEADS * MAX_KV * DEC_HEAD_DIM * 2) as u64)?);
            sv_bufs.push(gpu.buffer((DEC_KV_HEADS * MAX_KV * DEC_HEAD_DIM * 2) as u64)?);
        }
        let dec_ids = gpu.buffer((MAX_KV * 4) as u64)?;
        let dec_x_a = gpu.buffer((MAX_KV * DEC_HIDDEN * 2) as u64)?;
        let dec_x_b = gpu.buffer((MAX_KV * DEC_HIDDEN * 2) as u64)?;
        let dec_h = gpu.buffer((MAX_KV * DEC_HIDDEN * 2) as u64)?;
        let dec_qkv = gpu.buffer((MAX_KV * 2048 * 2) as u64)?;
        let dec_q = gpu.buffer((DEC_HEADS * MAX_KV * DEC_HEAD_DIM * 2) as u64)?;
        let dec_att = gpu.buffer((MAX_KV * DEC_HIDDEN * 2) as u64)?;
        let dec_gu = gpu.buffer((MAX_KV * 6144 * 2) as u64)?;
        let dec_mid = gpu.buffer((MAX_KV * DEC_INTER * 2) as u64)?;
        let dec_logits = gpu.buffer((MAX_KV * VOCAB_SIZE * 2) as u64)?;
        let dec_out_ids = gpu.buffer((MAX_KV * 4) as u64)?;
        let dec_attn_partials =
            gpu.buffer((DEC_HEADS * DEC_ATTN_MAX_SPLITS * DEC_ATTN_PARTIAL_STRIDE * 4) as u64)?;

        let mut res_bufs: Vec<&Buf> = vec![
            &weights.buf,
            &mel_f32,
            &mel_bf16,
            &sub_a,
            &sub_b,
            &x_a,
            &x_b,
            &h_q,
            &h_s,
            &gu_buf,
            &q_buf,
            &k_buf,
            &v_buf,
            &o_buf,
            &dummy,
            &mem_buf,
            &ckv_raw,
            &ck_buf,
            &cv_buf,
            &dec_ids,
            &dec_x_a,
            &dec_x_b,
            &dec_h,
            &dec_qkv,
            &dec_q,
            &dec_att,
            &dec_gu,
            &dec_mid,
            &dec_logits,
            &dec_out_ids,
            &dec_attn_partials,
        ];
        for b in &sk_bufs {
            res_bufs.push(b);
        }
        for b in &sv_bufs {
            res_bufs.push(b);
        }
        let residency = gpu.residency_set(&res_bufs)?;

        let tokenizer = CohereTokenizer::load(model_dir)?;
        let frontend = MelFrontend::new();

        Ok(Self {
            gpu,
            weights,
            _residency: residency,
            _enc_lib: enc_lib,
            _dec_lib: dec_lib,
            pipes,
            frontend,
            tokenizer,
            vocab_loader: VocabularyLoader::new(),
            sub_off,
            enc_layers,
            enc_out_norm_w,
            enc_bridge_w,
            dec_layers,
            dec_ck_norm_w_all,
            dec_cross_kv_wq,
            dec_cross_kv_s,
            dec_embed_wq,
            dec_embed_s,
            dec_norm_w,
            dec_rope_inv_freq,
            mel_f32,
            mel_bf16,
            sub_a,
            sub_b,
            x_a,
            x_b,
            h_q,
            h_s,
            gu_buf,
            q_buf,
            k_buf,
            v_buf,
            o_buf,
            dummy,
            mem_buf,
            ckv_raw,
            ck_buf,
            cv_buf,
            sk_bufs,
            sv_bufs,
            dec_ids,
            dec_x_a,
            dec_x_b,
            dec_h,
            dec_qkv,
            dec_q,
            dec_att,
            dec_gu,
            dec_mid,
            dec_logits,
            dec_out_ids,
            dec_attn_partials,
        })
    }

    /// Transcribe 16 kHz mono audio of any length, optionally verifying/continuing from
    /// `draft_tokens`. Audio longer than one encoder chunk is split at quiet points.
    /// When `chunk_layers > 0` and `cancel` is set, aborts between 4-layer CB chunks.
    pub fn transcribe(
        &mut self,
        audio_16k: &[f32],
        language: &str,
        clean_mode: bool,
        draft_tokens: Option<&[u32]>,
        chunk_layers: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<TranscribeResult> {
        let mut start = 0;
        let mut draft = draft_tokens;
        let mut whole: Option<TranscribeResult> = None;
        let mut room: Option<Room> = None; // only long audio needs it
        loop {
            let split = first_chunk_end(&audio_16k[start..]);
            let end = split.map_or(audio_16k.len(), |len| start + len);
            if start == 0 && split.is_some() {
                room.insert(Room::new()).push(audio_16k);
            }
            // The model can invent words for a leftover stretch of silence.
            if start > 0
                && room
                    .as_ref()
                    .is_some_and(|room| room.is_quiet(audio_16k, start..end))
            {
                if split.is_none() {
                    return whole.context("a later chunk follows the first");
                }
                start = end;
                continue;
            }
            let chunk = &audio_16k[start..end];
            let part = self.transcribe_chunk(
                chunk,
                language,
                clean_mode,
                draft.take(), // a draft starts where the audio does, so it fits only the first chunk
                chunk_layers,
                cancel,
            )?;
            if part.cancelled {
                return Ok(part);
            }
            let joined = match whole.take() {
                None => part,
                Some(mut sum) => {
                    sum.text = join_text(&sum.text, &part.text);
                    sum.tokens.extend(part.tokens);
                    sum.encode_ms += part.encode_ms;
                    sum.decode_ms += part.decode_ms;
                    sum.total_ms += part.total_ms;
                    sum
                }
            };
            if split.is_none() {
                return Ok(joined);
            }
            whole = Some(joined);
            start = end;
        }
    }

    /// Transcribe audio that fits in the encoder's buffers. Longer audio is an error.
    fn transcribe_chunk(
        &mut self,
        audio_16k: &[f32],
        language: &str,
        clean_mode: bool,
        draft_tokens: Option<&[u32]>,
        chunk_layers: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<TranscribeResult> {
        let t_total0 = Instant::now();
        if audio_16k.is_empty() {
            return Ok(TranscribeResult {
                text: String::new(),
                tokens: Vec::new(),
                encode_ms: 0.0,
                decode_ms: 0.0,
                total_ms: 0.0,
                cancelled: false,
            });
        }

        if let Some(flag) = cancel
            && flag.load(Ordering::Relaxed)
        {
            return Ok(TranscribeResult {
                text: String::new(),
                tokens: Vec::new(),
                encode_ms: 0.0,
                decode_ms: 0.0,
                total_ms: t_total0.elapsed().as_secs_f32() * 1000.0,
                cancelled: true,
            });
        }

        // 1) Log-Mel Frontend on CPU (<0.2 ms)
        let (mel, mel_t) = self.frontend.extract(audio_16k);
        if mel_t == 0 {
            return Ok(TranscribeResult {
                text: String::new(),
                tokens: Vec::new(),
                encode_ms: 0.0,
                decode_ms: 0.0,
                total_ms: 0.0,
                cancelled: false,
            });
        }
        // Never shorten the audio to fit: that would silently lose the person's words.
        anyhow::ensure!(
            mel_t <= MAX_MEL_T,
            "audio chunk too long: {mel_t} mel frames > {MAX_MEL_T}"
        );
        let mel_count = mel_t * N_MELS;
        self.mel_f32
            .as_mut_slice::<f32>(mel_count)
            .copy_from_slice(&mel[..mel_count]);

        // 2) Subsampler + 48L Encoder + Bridge + Cross-KV Mega
        let t_enc0 = Instant::now();
        let h1 = (mel_t - 1) / 2 + 1;
        let h2 = (h1 - 1) / 2 + 1;
        let enc_t = (h2 - 1) / 2 + 1;
        anyhow::ensure!(
            enc_t <= MAX_ENC_T,
            "clip too long: enc_t={enc_t} > {MAX_ENC_T}"
        );

        let chunk = if chunk_layers == 0 {
            NUM_LAYERS
        } else {
            chunk_layers
        };
        let mut cur_layer = 0;

        while cur_layer < NUM_LAYERS {
            if let Some(flag) = cancel
                && flag.load(Ordering::Relaxed)
            {
                return Ok(TranscribeResult {
                    text: String::new(),
                    tokens: Vec::new(),
                    encode_ms: t_enc0.elapsed().as_secs_f32() * 1000.0,
                    decode_ms: 0.0,
                    total_ms: t_total0.elapsed().as_secs_f32() * 1000.0,
                    cancelled: true,
                });
            }
            let end_layer = (cur_layer + chunk).min(NUM_LAYERS);
            let mut cb = self.gpu.begin_cb(false)?;
            if cur_layer == 0 {
                self.encode_subsampler(&mut cb, mel_t, h1, h2, enc_t)?;
            }
            for l in cur_layer..end_layer {
                self.encode_enc_layer(&mut cb, &self.enc_layers[l], enc_t)?;
            }
            if end_layer == NUM_LAYERS {
                self.encode_post_encoder(&mut cb, enc_t)?;
            }
            cb.commit()?.wait()?;
            cur_layer = end_layer;
        }
        let encode_ms = t_enc0.elapsed().as_secs_f32() * 1000.0;

        if let Some(flag) = cancel
            && flag.load(Ordering::Relaxed)
        {
            return Ok(TranscribeResult {
                text: String::new(),
                tokens: Vec::new(),
                encode_ms,
                decode_ms: 0.0,
                total_ms: t_total0.elapsed().as_secs_f32() * 1000.0,
                cancelled: true,
            });
        }

        // 3) 8L GQA Decoder (1-pass verify_and_continue or prompt prefill + M=1 greedy loop)
        let t_dec0 = Instant::now();
        let vocab_bias = self.vocab_loader.get(&self.tokenizer);
        let prompt = self.tokenizer.prompt_tokens(language, clean_mode)?;
        let max_gen = 512usize.min(MAX_KV - prompt.len() - 2);
        let mut tokens: Vec<u32> = Vec::with_capacity(64);

        // Build initial teacher-forced sequence: prompt + optional draft tokens
        let mut init_ids = prompt.clone();
        let draft = draft_tokens.unwrap_or(&[]);
        let draft_use = draft.len().min(max_gen);
        init_ids.extend_from_slice(&draft[..draft_use]);

        let p_len = prompt.len();
        let init_bias_states = vocab_bias.as_ref().map(|b| {
            let mut s = vec![0usize; p_len.saturating_sub(1)];
            s.extend(b.states_along(&draft[..draft_use], 0));
            s
        });
        let preds = self.decode_prefill_multi(
            &init_ids,
            lm_head_start_pos(init_ids.len(), p_len),
            enc_t,
            vocab_bias.as_deref(),
            init_bias_states.as_deref(),
        )?;
        let mut next_tok = preds[p_len - 1];
        let mut kv_len = p_len;

        // Exact prefix match against draft tokens (mathematically identical to greedy from scratch)
        let mut matched = 0usize;
        while matched < draft_use {
            if next_tok == EOS_TOKEN_ID {
                break;
            }
            if next_tok == draft[matched] {
                tokens.push(next_tok);
                kv_len = p_len + matched + 1;
                next_tok = preds[p_len + matched];
                matched += 1;
            } else {
                break;
            }
        }

        // Track Aho-Corasick vocabulary state across accepted tokens
        let mut vocab_state = vocab_bias.as_ref().map_or(0, |b| b.state_after(&tokens, 0));

        // Speculative 1-pass suffix recovery + anchor-based resync inside the greedy loop
        // (up to MAX_VERIFY_PASSES parallel verify passes per clip):
        // handles `, that` <-> `. That`, punct insert/delete + case flip, 1-to-1 substitutions,
        // and multi-word substitutions/insertions/deletions via anchor resync in ONE parallel pass
        // instead of falling back to ~50 serial M=1 steps, while remaining 100% mathematically
        // identical to greedy M=1 from scratch.
        const MAX_VERIFY_PASSES: usize = 6;
        let mut cursor = matched;
        let mut aligned = true;
        let mut verify_passes = 0usize;

        while next_tok != EOS_TOKEN_ID && tokens.len() < max_gen {
            if let Some(flag) = cancel
                && flag.load(Ordering::Relaxed)
            {
                return Ok(TranscribeResult {
                    text: String::new(),
                    tokens: Vec::new(),
                    encode_ms,
                    decode_ms: t_dec0.elapsed().as_secs_f32() * 1000.0,
                    total_ms: t_total0.elapsed().as_secs_f32() * 1000.0,
                    cancelled: true,
                });
            }

            if verify_passes < MAX_VERIFY_PASSES && cursor < draft_use {
                let proposal = if aligned {
                    self.tokenizer
                        .edit_tables
                        .propose_suffix(next_tok, &draft[..draft_use], cursor, true)
                        .or_else(|| {
                            self.tokenizer.edit_tables.propose_anchor_suffix(
                                tokens.last().copied(),
                                next_tok,
                                &draft[..draft_use],
                                cursor,
                                false,
                            )
                        })
                } else {
                    self.tokenizer.edit_tables.propose_anchor_suffix(
                        tokens.last().copied(),
                        next_tok,
                        &draft[..draft_use],
                        cursor,
                        true,
                    )
                };

                if let Some((suffix, base_cursor)) = proposal {
                    let take = suffix.len().min(max_gen.saturating_sub(tokens.len() + 1));
                    if take > 0 {
                        let mut spec = Vec::with_capacity(1 + take);
                        spec.push(next_tok);
                        spec.extend_from_slice(&suffix[..take]);
                        let spec_states = vocab_bias.as_ref().map(|b| {
                            let mut st = vocab_state;
                            let mut states = Vec::with_capacity(spec.len());
                            for &tid in &spec {
                                st = b.step(st, tid);
                                states.push(st);
                            }
                            states
                        });
                        let spec_preds = self.decode_verify_suffix(
                            &spec,
                            kv_len,
                            enc_t,
                            vocab_bias.as_deref(),
                            spec_states.as_deref(),
                        )?;
                        verify_passes += 1;
                        tokens.push(next_tok);
                        if let Some(b) = vocab_bias.as_deref() {
                            vocab_state = b.step(vocab_state, next_tok);
                        }
                        kv_len += 1;
                        next_tok = spec_preds[0];
                        let mut k = 1usize;
                        while k < spec.len() && next_tok != EOS_TOKEN_ID && tokens.len() < max_gen {
                            if next_tok == spec[k] {
                                tokens.push(next_tok);
                                if let Some(b) = vocab_bias.as_deref() {
                                    vocab_state = b.step(vocab_state, next_tok);
                                }
                                kv_len += 1;
                                next_tok = spec_preds[k];
                                k += 1;
                            } else {
                                break;
                            }
                        }
                        if k > 1 {
                            cursor = base_cursor + (k - 1);
                            aligned = true;
                        } else {
                            aligned = false;
                        }
                        continue;
                    }
                }
            }

            // Continue greedily with M=1 vectorized GEMV single-CB step
            tokens.push(next_tok);
            if let Some(b) = vocab_bias.as_deref() {
                vocab_state = b.step(vocab_state, next_tok);
            }
            next_tok =
                self.decode_step_m1(next_tok, kv_len, enc_t, vocab_bias.as_deref(), vocab_state)?;
            kv_len += 1;
            aligned = false;
        }

        let decode_ms = t_dec0.elapsed().as_secs_f32() * 1000.0;
        let text = self.tokenizer.decode(&tokens);
        let total_ms = t_total0.elapsed().as_secs_f32() * 1000.0;

        Ok(TranscribeResult {
            text,
            tokens,
            encode_ms,
            decode_ms,
            total_ms,
            cancelled: false,
        })
    }

    fn encode_subsampler(
        &self,
        cb: &mut CmdEncoder,
        mel_t: usize,
        h1: usize,
        h2: usize,
        enc_t: usize,
    ) -> Result<()> {
        let w = &self.weights.buf;
        let count = (mel_t * N_MELS) as u32;
        cb.set_pipeline(&self.pipes.f32_to_bf16);
        cb.set_buf(0, &self.mel_f32, 0)?;
        cb.set_buf(1, &self.mel_bf16, 0)?;
        cb.set_bytes(2, &count)?;
        cb.dispatch((count.div_ceil(256), 1, 1), (256, 1, 1));

        // Conv0: [mel_t, 128] -> [h1, 64, 256]
        let p0 = SubConvParams {
            h_in: mel_t as i32,
            w_in: 128,
            h_out: h1 as i32,
            w_out: 64,
        };
        cb.set_pipeline(&self.pipes.sub_conv0_silu);
        cb.set_buf(0, &self.mel_bf16, 0)?;
        cb.set_buf(1, w, self.sub_off.c0_w)?;
        cb.set_buf(2, w, self.sub_off.c0_b)?;
        cb.set_buf(3, &self.sub_a, 0)?;
        cb.set_bytes(4, &p0)?;
        cb.dispatch((32, 8, h1 as u32), (8, 8, 1));

        // DWConv2: [h1, 64, 256] -> [h2, 32, 256]
        let p2 = SubConvParams {
            h_in: h1 as i32,
            w_in: 64,
            h_out: h2 as i32,
            w_out: 32,
        };
        cb.set_pipeline(&self.pipes.sub_dwconv2d);
        cb.set_buf(0, &self.sub_a, 0)?;
        cb.set_buf(1, w, self.sub_off.c2_w)?;
        cb.set_buf(2, w, self.sub_off.c2_b)?;
        cb.set_buf(3, &self.sub_b, 0)?;
        cb.set_bytes(4, &p2)?;
        cb.dispatch((32, 4, h2 as u32), (8, 8, 1));

        // PWConv3 + SiLU: [h2 * 32, 256] -> [h2 * 32, 256]
        let n_pos2 = (h2 * 32) as i32;
        cb.set_pipeline(&self.pipes.sub_pwconv2d_silu);
        cb.set_buf(0, &self.sub_b, 0)?;
        cb.set_buf(1, w, self.sub_off.c3_w)?;
        cb.set_buf(2, w, self.sub_off.c3_b)?;
        cb.set_buf(3, &self.sub_a, 0)?;
        cb.set_bytes(4, &n_pos2)?;
        cb.dispatch((32, (n_pos2 as u32).div_ceil(8), 1), (8, 8, 1));

        // DWConv5: [h2, 32, 256] -> [enc_t, 16, 256]
        let p5 = SubConvParams {
            h_in: h2 as i32,
            w_in: 32,
            h_out: enc_t as i32,
            w_out: 16,
        };
        cb.set_pipeline(&self.pipes.sub_dwconv2d);
        cb.set_buf(0, &self.sub_a, 0)?;
        cb.set_buf(1, w, self.sub_off.c5_w)?;
        cb.set_buf(2, w, self.sub_off.c5_b)?;
        cb.set_buf(3, &self.sub_b, 0)?;
        cb.set_bytes(4, &p5)?;
        cb.dispatch((32, 2, enc_t as u32), (8, 8, 1));

        // PWConv6 + SiLU: [enc_t * 16, 256] -> [enc_t * 16, 256]
        let n_pos3 = (enc_t * 16) as i32;
        cb.set_pipeline(&self.pipes.sub_pwconv2d_silu);
        cb.set_buf(0, &self.sub_b, 0)?;
        cb.set_buf(1, w, self.sub_off.c6_w)?;
        cb.set_buf(2, w, self.sub_off.c6_b)?;
        cb.set_buf(3, &self.sub_a, 0)?;
        cb.set_bytes(4, &n_pos3)?;
        cb.dispatch((32, (n_pos3 as u32).div_ceil(8), 1), (8, 8, 1));

        // Coalesced channel-major transpose [enc_t, 16, 256] -> [enc_t, 256, 16] (in sub_b)
        let t_i32 = enc_t as i32;
        cb.set_pipeline(&self.pipes.sub_transpose_flatten);
        cb.set_buf(0, &self.sub_a, 0)?;
        cb.set_buf(1, &self.sub_b, 0)?;
        cb.set_bytes(2, &t_i32)?;
        cb.dispatch((256 / 16, (enc_t as u32 * 16).div_ceil(16), 1), (16, 16, 1));

        // Metal 4 NAX Subsampler Linear [enc_t, 4096] -> [enc_t, 1280] -> x_a
        let tiles_m = (enc_t as u32).div_ceil(32);
        cb.set_pipeline(&self.pipes.sub_linear_nax);
        cb.set_buf(0, &self.sub_b, 0)?;
        cb.set_buf(1, w, self.sub_off.lin_w)?;
        cb.set_buf(2, w, self.sub_off.lin_b)?;
        cb.set_buf(3, &self.x_a, 0)?;
        cb.set_bytes(4, &t_i32)?;
        cb.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        Ok(())
    }

    fn encode_post_encoder(&self, cb: &mut CmdEncoder, enc_t: usize) -> Result<()> {
        let w = &self.weights.buf;
        let t_i32 = enc_t as i32;

        // 1) Final encoder out_norm: x_a -> x_b
        cb.set_pipeline(&self.pipes.rmsnorm_bf16);
        cb.set_buf(0, &self.x_a, 0)?;
        cb.set_buf(1, w, self.enc_out_norm_w)?;
        cb.set_buf(2, &self.x_b, 0)?;
        cb.dispatch((enc_t as u32, 1, 1), (160, 1, 1));

        // 2) Encoder bridge [enc_t, 1280] -> mem_buf [enc_t, 1024]
        let tiles_m = (enc_t as u32).div_ceil(32);
        let tiles_n = (DEC_HIDDEN as u32) / 32;
        cb.set_pipeline(&self.pipes.enc_bridge_bf16);
        cb.set_buf(0, &self.x_b, 0)?;
        cb.set_buf(1, w, self.enc_bridge_w)?;
        cb.set_buf(2, &self.mem_buf, 0)?;
        cb.set_bytes(3, &t_i32)?;
        cb.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));

        // 3) cross_kv_mega: mem_buf [enc_t, 1024] -> ckv_raw [enc_t, 16384]
        let p_ckv = LinParams {
            m: t_i32,
            k: DEC_HIDDEN as i32,
            n: 16384,
            _pad: 0,
        };
        cb.set_pipeline(&self.pipes.dec_nax_32x64);
        cb.set_buf(0, &self.mem_buf, 0)?;
        cb.set_buf(1, w, self.dec_cross_kv_wq)?;
        cb.set_buf(2, w, self.dec_cross_kv_s)?;
        cb.set_buf(3, &self.dummy, 0)?;
        cb.set_buf(4, &self.ckv_raw, 0)?;
        cb.set_bytes(5, &p_ckv)?;
        cb.dispatch((tiles_m * (16384 / 64), 1, 1), (128, 1, 1));

        // 4) Split + RMSNorm cross KV -> ck_buf, cv_buf
        cb.set_pipeline(&self.pipes.dec_cross_kv_split);
        cb.set_buf(0, &self.ckv_raw, 0)?;
        cb.set_buf(1, w, self.dec_ck_norm_w_all)?;
        cb.set_buf(2, &self.ck_buf, 0)?;
        cb.set_buf(3, &self.cv_buf, 0)?;
        cb.set_bytes(4, &t_i32)?;
        cb.dispatch((enc_t as u32, DEC_LAYERS as u32, 1), (256, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ffn(
        &self,
        enc: &mut CmdEncoder,
        t_len: usize,
        norm_w: u64,
        gu_w: u64,
        gu_s: u64,
        gu_b: u64,
        dn_w: u64,
        dn_s: u64,
        dn_b: u64,
        x_in: &Buf,
        x_out: &Buf,
    ) -> Result<()> {
        let m = t_len as i32;
        let w = &self.weights.buf;

        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, x_in, 0)?;
        enc.set_buf(1, w, norm_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        let p_gu = LinParams {
            m,
            k: HIDDEN as i32,
            n: (2 * INTER) as i32,
            _pad: 0,
        };
        if t_len > 96 {
            enc.set_pipeline(&self.pipes.w8a8_64x64_bi);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (2 * INTER as u32) / 64;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, gu_w)?;
            enc.set_buf(2, w, gu_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, gu_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_gu)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k2_bi);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (2 * INTER as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, gu_w)?;
            enc.set_buf(2, w, gu_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, gu_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_gu)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (64, 1, 1));
        }

        enc.set_pipeline(&self.pipes.fused_swiglu_quant_i8);
        enc.set_buf(0, &self.gu_buf, 0)?;
        enc.set_buf(1, &self.h_q, 0)?;
        enc.set_buf(2, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (192, 1, 1));

        let p_dn = LinParams {
            m,
            k: INTER as i32,
            n: HIDDEN as i32,
            _pad: 0,
        };
        if t_len > 256 {
            enc.set_pipeline(&self.pipes.w8a8_64x32_bi_rh);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, dn_w)?;
            enc.set_buf(2, w, dn_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, dn_b)?;
            enc.set_buf(5, x_in, 0)?;
            enc.set_buf(6, x_out, 0)?;
            enc.set_bytes(7, &p_dn)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else if t_len <= 160
            && let Some(p32x16) = self.pipes.w8a8_dksk_32x16_k4_bi_rh.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 16;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, dn_w)?;
            enc.set_buf(2, w, dn_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, dn_b)?;
            enc.set_buf(5, x_in, 0)?;
            enc.set_buf(6, x_out, 0)?;
            enc.set_bytes(7, &p_dn)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k4_bi_rh);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, dn_w)?;
            enc.set_buf(2, w, dn_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, dn_b)?;
            enc.set_buf(5, x_in, 0)?;
            enc.set_buf(6, x_out, 0)?;
            enc.set_bytes(7, &p_dn)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        }
        Ok(())
    }

    fn encode_enc_layer(&self, enc: &mut CmdEncoder, l: &EncLayerOff, t_len: usize) -> Result<()> {
        let m = t_len as i32;
        let w = &self.weights.buf;

        self.encode_ffn(
            enc,
            t_len,
            l.norm_ff1_w,
            l.ff1_gu_w,
            l.ff1_gu_s,
            l.ff1_gu_b,
            l.ff1_dn_w,
            l.ff1_dn_s,
            l.ff1_dn_b,
            &self.x_a,
            &self.x_b,
        )?;

        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, &self.x_b, 0)?;
        enc.set_buf(1, w, l.norm_attn_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        let p_qkv = LinParams {
            m,
            k: HIDDEN as i32,
            n: (3 * HIDDEN) as i32,
            _pad: 0,
        };
        if t_len > 128 {
            enc.set_pipeline(&self.pipes.w8a8_64x64);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (3 * HIDDEN as u32) / 64;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.qkv_w)?;
            enc.set_buf(2, w, l.qkv_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, &self.dummy, 0)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_qkv)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k2);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (3 * HIDDEN as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.qkv_w)?;
            enc.set_buf(2, w, l.qkv_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, &self.dummy, 0)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_qkv)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (64, 1, 1));
        }

        enc.set_pipeline(&self.pipes.qkv_norm_rope);
        enc.set_buf(0, &self.gu_buf, 0)?;
        enc.set_buf(1, w, l.q_norm_w)?;
        enc.set_buf(2, w, l.k_norm_w)?;
        enc.set_buf(3, w, l.rope_inv_freq)?;
        enc.set_buf(4, &self.q_buf, 0)?;
        enc.set_buf(5, &self.k_buf, 0)?;
        enc.set_buf(6, &self.v_buf, 0)?;
        enc.set_bytes(7, &m)?;
        enc.dispatch((t_len as u32, 1, 1), (256, 1, 1));

        let (flash_pipe, bq, n_sgs) = if t_len <= 64 {
            (&self.pipes.flash_q16_k64, 16u32, 2u32)
        } else if t_len <= 128 {
            (&self.pipes.flash_q32_k128, 32u32, 4u32)
        } else if t_len <= 256 {
            (&self.pipes.flash_q16_k256, 16u32, 4u32)
        } else {
            (&self.pipes.flash_tiled, 32u32, 4u32)
        };
        enc.set_pipeline(flash_pipe);
        enc.set_buf(0, &self.q_buf, 0)?;
        enc.set_buf(1, &self.k_buf, 0)?;
        enc.set_buf(2, &self.v_buf, 0)?;
        enc.set_buf(3, &self.o_buf, 0)?;
        enc.set_bytes(4, &m)?;
        enc.dispatch(
            ((t_len as u32).div_ceil(bq), HEADS as u32, 1),
            (n_sgs * 32, 1, 1),
        );

        if t_len <= 256
            && let Some(p32x16) = self.pipes.oproj_sk_32x16_k4.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 16), 1, 1), (128, 1, 1));
        } else if t_len <= 96 {
            enc.set_pipeline(&self.pipes.oproj_sk_16x32_k8);
            let tiles_m = (t_len as u32).div_ceil(16);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (256, 1, 1));
        } else if t_len <= 256 {
            enc.set_pipeline(&self.pipes.oproj_sk_32x32_k4);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.oproj_coop_64x32);
            let tiles_m = (t_len as u32).div_ceil(64);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        }

        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, &self.x_a, 0)?;
        enc.set_buf(1, w, l.norm_conv_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        let p_pw1 = LinParams {
            m,
            k: HIDDEN as i32,
            n: (2 * HIDDEN) as i32,
            _pad: 0,
        };
        if t_len > 256 {
            enc.set_pipeline(&self.pipes.w8a8_64x64_bi);
            let tiles_m = (t_len as u32).div_ceil(64);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * (2 * HIDDEN as u32 / 64), 1, 1), (128, 1, 1));
        } else if t_len > 160 {
            enc.set_pipeline(&self.pipes.w8a8_64x32_bi);
            let tiles_m = (t_len as u32).div_ceil(64);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * (2 * HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        } else if t_len <= 160
            && let Some(p32x16) = self.pipes.w8a8_dksk_32x16_k4_bi.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * (2 * HIDDEN as u32 / 16), 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k4_bi);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * (2 * HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        }

        enc.set_pipeline(&self.pipes.glu_dwconv);
        enc.set_buf(0, &self.gu_buf, 0)?;
        enc.set_buf(1, w, l.dw_w_kd)?;
        enc.set_buf(2, w, l.bn_scale)?;
        enc.set_buf(3, w, l.bn_bias)?;
        enc.set_buf(4, &self.o_buf, 0)?;
        enc.set_bytes(5, &m)?;
        enc.dispatch(
            ((HIDDEN as u32) / 32, (t_len as u32).div_ceil(32), 1),
            (32, 4, 1),
        );

        let p_pw2 = LinParams {
            m,
            k: HIDDEN as i32,
            n: HIDDEN as i32,
            _pad: 0,
        };
        if t_len > 256 {
            enc.set_pipeline(&self.pipes.w8a16_64x32_bi_r1);
            let tiles_m = (t_len as u32).div_ceil(64);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        } else if t_len <= 160
            && let Some(p32x16) = self.pipes.w8a16_dksk_32x16_k4_bi_r1.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 16), 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a16_dksk_32x32_k4_bi_r1);
            let tiles_m = (t_len as u32).div_ceil(32);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * (HIDDEN as u32 / 32), 1, 1), (128, 1, 1));
        }

        self.encode_ffn(
            enc,
            t_len,
            l.norm_ff2_w,
            l.ff2_gu_w,
            l.ff2_gu_s,
            l.ff2_gu_b,
            l.ff2_dn_w,
            l.ff2_dn_s,
            l.ff2_dn_b,
            &self.x_b,
            &self.x_a,
        )?;
        Ok(())
    }

    /// 1-pass parallel teacher-forced prefill/verification of `ids` from position 0.
    fn decode_prefill_multi(
        &mut self,
        ids: &[u32],
        logits_from: usize,
        enc_t: usize,
        vocab_bias: Option<&VocabularyBias>,
        bias_states: Option<&[usize]>,
    ) -> Result<Vec<u32>> {
        let m = ids.len();
        self.dec_ids.as_mut_slice::<u32>(m).copy_from_slice(ids);
        self.decode_prefill_multi_pingpong(m, 0, logits_from, enc_t, vocab_bias, bias_states)
    }

    /// 1-pass parallel teacher-forced verification of `ids` starting at KV cache `offset`.
    /// All `m` rows need LM-head predictions; `logits_from` is 0.
    fn decode_verify_suffix(
        &mut self,
        ids: &[u32],
        offset: usize,
        enc_t: usize,
        vocab_bias: Option<&VocabularyBias>,
        bias_states: Option<&[usize]>,
    ) -> Result<Vec<u32>> {
        let m = ids.len();
        self.dec_ids.as_mut_slice::<u32>(m).copy_from_slice(ids);
        self.decode_prefill_multi_pingpong(m, offset, 0, enc_t, vocab_bias, bias_states)
    }

    fn decode_prefill_multi_pingpong(
        &self,
        m: usize,
        offset: usize,
        logits_from: usize,
        enc_t: usize,
        vocab_bias: Option<&VocabularyBias>,
        bias_states: Option<&[usize]>,
    ) -> Result<Vec<u32>> {
        let w = &self.weights.buf;
        let m_i32 = m as i32;
        let tiles_m = (m as u32).div_ceil(32);
        let layer_ckv_bytes = (DEC_HEADS * enc_t * DEC_HEAD_DIM * 2) as u64;

        let mut cb = self.gpu.begin_cb(false)?;

        cb.set_pipeline(&self.pipes.dec_embed_i8);
        cb.set_buf(0, &self.dec_ids, 0)?;
        cb.set_buf(1, w, self.dec_embed_wq)?;
        cb.set_buf(2, w, self.dec_embed_s)?;
        cb.set_buf(3, &self.dec_x_a, 0)?;
        cb.dispatch((m as u32, 1, 1), (128, 1, 1));

        for l in 0..DEC_LAYERS {
            let dl = &self.dec_layers[l];
            let ckv_off = (l as u64) * layer_ckv_bytes;
            let (xa, xb) = if l % 2 == 0 {
                (&self.dec_x_a, &self.dec_x_b)
            } else {
                (&self.dec_x_b, &self.dec_x_a)
            };

            // Self-attn: xa -> xb
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.in_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((m as u32, 1, 1), (128, 1, 1));

            let p_qkv = LinParams {
                m: m_i32,
                k: 1024,
                n: 2048,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_nax_32x32);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.qkv_wq)?;
            cb.set_buf(2, w, dl.qkv_s)?;
            cb.set_buf(3, &self.dummy, 0)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &p_qkv)?;
            cb.dispatch((tiles_m * (2048 / 32), 1, 1), (128, 1, 1));

            let pq = DecQkvParams {
                m: m_i32,
                offset: offset as i32,
                max_kv: MAX_KV as i32,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_qkv_norm_rope_cache);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.sq_norm_w)?;
            cb.set_buf(2, w, dl.sk_norm_w)?;
            cb.set_buf(3, w, self.dec_rope_inv_freq)?;
            cb.set_buf(4, &self.dec_q, 0)?;
            cb.set_buf(5, &self.sk_bufs[l], 0)?;
            cb.set_buf(6, &self.sv_bufs[l], 0)?;
            cb.set_bytes(7, &pq)?;
            cb.dispatch((m as u32, 1, 1), (256, 1, 1));

            let pa_self = DecAttnParams {
                m: m_i32,
                kv_len: (offset + m) as i32,
                offset: offset as i32,
                kv_stride: MAX_KV as i32,
            };
            cb.set_pipeline(&self.pipes.dec_attention_flat);
            cb.set_buf(0, &self.dec_q, 0)?;
            cb.set_buf(1, &self.sk_bufs[l], 0)?;
            cb.set_buf(2, &self.sv_bufs[l], 0)?;
            cb.set_buf(3, &self.dec_att, 0)?;
            cb.set_bytes(4, &pa_self)?;
            cb.dispatch((m as u32, DEC_HEADS as u32, 1), (32, 1, 1));

            let p_1024 = LinParams {
                m: m_i32,
                k: 1024,
                n: 1024,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_nax_32x32_res);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.so_wq)?;
            cb.set_buf(2, w, dl.so_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &p_1024)?;
            cb.dispatch((tiles_m * (1024 / 32), 1, 1), (128, 1, 1));

            // Cross-attn: xb -> xa
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xb, 0)?;
            cb.set_buf(1, w, dl.post_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((m as u32, 1, 1), (128, 1, 1));

            cb.set_pipeline(&self.pipes.dec_nax_32x32);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.cq_wq)?;
            cb.set_buf(2, w, dl.cq_s)?;
            cb.set_buf(3, &self.dummy, 0)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &p_1024)?;
            cb.dispatch((tiles_m * (1024 / 32), 1, 1), (128, 1, 1));

            cb.set_pipeline(&self.pipes.dec_cq_norm_transpose);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.cq_norm_w)?;
            cb.set_buf(2, &self.dec_q, 0)?;
            cb.set_bytes(3, &m_i32)?;
            cb.dispatch((m as u32, 1, 1), (256, 1, 1));

            let pa_cross = DecAttnParams {
                m: m_i32,
                kv_len: enc_t as i32,
                offset: -1,
                kv_stride: enc_t as i32,
            };
            cb.set_pipeline(&self.pipes.dec_attention_flat);
            cb.set_buf(0, &self.dec_q, 0)?;
            cb.set_buf(1, &self.ck_buf, ckv_off)?;
            cb.set_buf(2, &self.cv_buf, ckv_off)?;
            cb.set_buf(3, &self.dec_att, 0)?;
            cb.set_bytes(4, &pa_cross)?;
            cb.dispatch((m as u32, DEC_HEADS as u32, 1), (32, 1, 1));

            cb.set_pipeline(&self.pipes.dec_nax_32x32_res);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.co_wq)?;
            cb.set_buf(2, w, dl.co_s)?;
            cb.set_buf(3, xb, 0)?;
            cb.set_buf(4, xa, 0)?;
            cb.set_bytes(5, &p_1024)?;
            cb.dispatch((tiles_m * (1024 / 32), 1, 1), (128, 1, 1));

            // MLP: xa -> xb
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.fin_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((m as u32, 1, 1), (128, 1, 1));

            let p_gu = LinParams {
                m: m_i32,
                k: 1024,
                n: 6144,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_nax_32x64);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.gu_wq)?;
            cb.set_buf(2, w, dl.gu_s)?;
            cb.set_buf(3, &self.dummy, 0)?;
            cb.set_buf(4, &self.dec_gu, 0)?;
            cb.set_bytes(5, &p_gu)?;
            cb.dispatch((tiles_m * (6144 / 64), 1, 1), (128, 1, 1));

            cb.set_pipeline(&self.pipes.dec_swiglu_3072);
            cb.set_buf(0, &self.dec_gu, 0)?;
            cb.set_buf(1, &self.dec_mid, 0)?;
            cb.dispatch((768 / 64, m as u32, 1), (64, 1, 1));

            let p_dn = LinParams {
                m: m_i32,
                k: 3072,
                n: 1024,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_nax_32x32_res);
            cb.set_buf(0, &self.dec_mid, 0)?;
            cb.set_buf(1, w, dl.dn_wq)?;
            cb.set_buf(2, w, dl.dn_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &p_dn)?;
            cb.dispatch((tiles_m * (1024 / 32), 1, 1), (128, 1, 1));
        }

        // After 8 layers (even), final hidden state is in dec_x_a!
        // Only rows `logits_from..m` need LM-head predictions (verify passes use 0).
        let start_pos = logits_from.min(m.saturating_sub(1));
        let local_m = m - start_pos;
        let hidden_off = (start_pos as u64) * (DEC_HIDDEN as u64) * 2;
        cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
        cb.set_buf(0, &self.dec_x_a, hidden_off)?;
        cb.set_buf(1, w, self.dec_norm_w)?;
        cb.set_buf(2, &self.dec_h, 0)?;
        cb.dispatch((local_m as u32, 1, 1), (128, 1, 1));

        let p_lm = LinParams {
            m: local_m as i32,
            k: 1024,
            n: VOCAB_SIZE as i32,
            _pad: 0,
        };
        let local_tiles_m = (local_m as u32).div_ceil(32);
        cb.set_pipeline(&self.pipes.dec_nax_32x64);
        cb.set_buf(0, &self.dec_h, 0)?;
        cb.set_buf(1, w, self.dec_embed_wq)?;
        cb.set_buf(2, w, self.dec_embed_s)?;
        cb.set_buf(3, &self.dummy, 0)?;
        cb.set_buf(4, &self.dec_logits, 0)?;
        cb.set_bytes(5, &p_lm)?;
        cb.dispatch(
            (local_tiles_m * (VOCAB_SIZE as u32 / 64), 1, 1),
            (128, 1, 1),
        );

        cb.set_pipeline(&self.pipes.dec_argmax_16384);
        cb.set_buf(0, &self.dec_logits, 0)?;
        cb.set_buf(1, &self.dec_out_ids, 0)?;
        cb.dispatch((local_m as u32, 1, 1), (256, 1, 1));

        cb.commit()?.wait()?;
        let gpu_ids = self.dec_out_ids.as_slice::<u32>(local_m);
        if let (Some(bias), Some(states)) = (vocab_bias, bias_states) {
            let logits = self.dec_logits.as_slice::<u16>(local_m * VOCAB_SIZE);
            let mut out = vec![0u32; m];
            for local in 0..local_m {
                let st = states[start_pos + local];
                let row = &logits[local * VOCAB_SIZE..(local + 1) * VOCAB_SIZE];
                out[start_pos + local] = biased_argmax_bf16(row, bias, st, gpu_ids[local]);
            }
            Ok(out)
        } else if start_pos == 0 {
            Ok(gpu_ids.to_vec())
        } else {
            let mut out = vec![0u32; m];
            out[start_pos..].copy_from_slice(gpu_ids);
            Ok(out)
        }
    }

    /// Enqueue M=1 causal or cross attention, using split-K FlashDecoding when
    /// available and the KV window is long enough to fill the GPU.
    #[allow(clippy::too_many_arguments)]
    fn encode_dec_attention_m1(
        &self,
        cb: &mut CmdEncoder,
        q: &Buf,
        k: &Buf,
        k_off: u64,
        v: &Buf,
        v_off: u64,
        out: &Buf,
        p: DecAttnParams,
    ) -> Result<()> {
        let is_causal = p.offset >= 0;
        let max_k = if is_causal {
            (p.offset + 1) as usize
        } else {
            p.kv_len as usize
        };
        if let (true, Some(partial), Some(combine)) = (
            max_k >= 32,
            self.pipes.dec_attention_splitk_partial.as_ref(),
            self.pipes.dec_attention_splitk_combine.as_ref(),
        ) {
            let splits = dec_attention_split_count(max_k) as i32;
            let sp = DecAttnSplitParams {
                kv_len: p.kv_len,
                offset: p.offset,
                kv_stride: p.kv_stride,
                splits,
            };
            cb.set_pipeline(partial);
            cb.set_buf(0, q, 0)?;
            cb.set_buf(1, k, k_off)?;
            cb.set_buf(2, v, v_off)?;
            cb.set_buf(3, &self.dec_attn_partials, 0)?;
            cb.set_bytes(4, &sp)?;
            cb.dispatch((DEC_HEADS as u32, splits as u32, 1), (32, 1, 1));

            cb.set_pipeline(combine);
            cb.set_buf(0, &self.dec_attn_partials, 0)?;
            cb.set_buf(1, out, 0)?;
            cb.set_bytes(2, &splits)?;
            cb.dispatch((DEC_HEADS as u32, 1, 1), (32, 1, 1));
        } else {
            cb.set_pipeline(&self.pipes.dec_attention_flat);
            cb.set_buf(0, q, 0)?;
            cb.set_buf(1, k, k_off)?;
            cb.set_buf(2, v, v_off)?;
            cb.set_buf(3, out, 0)?;
            cb.set_bytes(4, &p)?;
            cb.dispatch((1, DEC_HEADS as u32, 1), (32, 1, 1));
        }
        Ok(())
    }

    fn m1_fast_available(&self) -> bool {
        self.pipes.dec_gemv_1024_r1_v16.is_some()
            && self.pipes.dec_gemv_1024_r4_v16.is_some()
            && self.pipes.dec_gemv_1024_res_r1_v16.is_some()
            && self.pipes.dec_gemv_3072_res_r1_v16.is_some()
            && self.pipes.dec_gemv_1024_swiglu_r1_v16.is_some()
    }

    /// M=1 decode with standalone RMSNorm plus barrier-free, high-occupancy pure GEMVs.
    fn encode_decode_step_m1_fast(
        &self,
        cb: &mut CmdEncoder,
        offset: usize,
        enc_t: usize,
    ) -> Result<()> {
        let w = &self.weights.buf;
        let layer_ckv_bytes = (DEC_HEADS * enc_t * DEC_HEAD_DIM * 2) as u64;
        let one_i32 = 1i32;
        let n_2048 = 2048i32;
        let n_1024 = 1024i32;
        let n_vocab = VOCAB_SIZE as i32;
        let r1 = self.pipes.dec_gemv_1024_r1_v16.as_ref().expect("checked");
        let r4 = self.pipes.dec_gemv_1024_r4_v16.as_ref().expect("checked");
        let res1 = self
            .pipes
            .dec_gemv_1024_res_r1_v16
            .as_ref()
            .expect("checked");
        let res3k = self
            .pipes
            .dec_gemv_3072_res_r1_v16
            .as_ref()
            .expect("checked");
        let swiglu = self
            .pipes
            .dec_gemv_1024_swiglu_r1_v16
            .as_ref()
            .expect("checked");

        for l in 0..DEC_LAYERS {
            let dl = &self.dec_layers[l];
            let ckv_off = (l as u64) * layer_ckv_bytes;
            let (xa, xb) = if l % 2 == 0 {
                (&self.dec_x_a, &self.dec_x_b)
            } else {
                (&self.dec_x_b, &self.dec_x_a)
            };

            // Self-attn: RMSNorm -> QKV -> norm+rope+cache -> causal attn -> SO+res (xa -> xb)
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.in_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((1, 1, 1), (128, 1, 1));

            cb.set_pipeline(r1);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.qkv_wq)?;
            cb.set_buf(2, w, dl.qkv_s)?;
            cb.set_buf(3, &self.dummy, 0)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &n_2048)?;
            cb.dispatch((2048 / 8, 1, 1), (256, 1, 1));

            let pq = DecQkvParams {
                m: 1,
                offset: offset as i32,
                max_kv: MAX_KV as i32,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_qkv_norm_rope_cache);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.sq_norm_w)?;
            cb.set_buf(2, w, dl.sk_norm_w)?;
            cb.set_buf(3, w, self.dec_rope_inv_freq)?;
            cb.set_buf(4, &self.dec_q, 0)?;
            cb.set_buf(5, &self.sk_bufs[l], 0)?;
            cb.set_buf(6, &self.sv_bufs[l], 0)?;
            cb.set_bytes(7, &pq)?;
            cb.dispatch((1, 1, 1), (256, 1, 1));

            let pa_self = DecAttnParams {
                m: 1,
                kv_len: (offset + 1) as i32,
                offset: offset as i32,
                kv_stride: MAX_KV as i32,
            };
            self.encode_dec_attention_m1(
                cb,
                &self.dec_q,
                &self.sk_bufs[l],
                0,
                &self.sv_bufs[l],
                0,
                &self.dec_att,
                pa_self,
            )?;

            cb.set_pipeline(res1);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.so_wq)?;
            cb.set_buf(2, w, dl.so_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &n_1024)?;
            cb.dispatch((1024 / 8, 1, 1), (256, 1, 1));

            // Cross-attn: RMSNorm -> CQ -> norm+transpose -> cross attn -> CO+res (xb -> xa)
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xb, 0)?;
            cb.set_buf(1, w, dl.post_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((1, 1, 1), (128, 1, 1));

            cb.set_pipeline(r1);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.cq_wq)?;
            cb.set_buf(2, w, dl.cq_s)?;
            cb.set_buf(3, &self.dummy, 0)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &n_1024)?;
            cb.dispatch((1024 / 8, 1, 1), (256, 1, 1));

            cb.set_pipeline(&self.pipes.dec_cq_norm_transpose);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.cq_norm_w)?;
            cb.set_buf(2, &self.dec_q, 0)?;
            cb.set_bytes(3, &one_i32)?;
            cb.dispatch((1, 1, 1), (256, 1, 1));

            let pa_cross = DecAttnParams {
                m: 1,
                kv_len: enc_t as i32,
                offset: -1,
                kv_stride: enc_t as i32,
            };
            self.encode_dec_attention_m1(
                cb,
                &self.dec_q,
                &self.ck_buf,
                ckv_off,
                &self.cv_buf,
                ckv_off,
                &self.dec_att,
                pa_cross,
            )?;

            cb.set_pipeline(res1);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.co_wq)?;
            cb.set_buf(2, w, dl.co_s)?;
            cb.set_buf(3, xb, 0)?;
            cb.set_buf(4, xa, 0)?;
            cb.set_bytes(5, &n_1024)?;
            cb.dispatch((1024 / 8, 1, 1), (256, 1, 1));

            // MLP: RMSNorm -> SwiGLU gate/up -> down+res (xa -> xb)
            cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.fin_norm_w)?;
            cb.set_buf(2, &self.dec_h, 0)?;
            cb.dispatch((1, 1, 1), (128, 1, 1));

            cb.set_pipeline(swiglu);
            cb.set_buf(0, &self.dec_h, 0)?;
            cb.set_buf(1, w, dl.gu_wq)?;
            cb.set_buf(2, w, dl.gu_s)?;
            cb.set_buf(3, &self.dec_mid, 0)?;
            cb.dispatch((3072 / 8, 1, 1), (256, 1, 1));

            cb.set_pipeline(res3k);
            cb.set_buf(0, &self.dec_mid, 0)?;
            cb.set_buf(1, w, dl.dn_wq)?;
            cb.set_buf(2, w, dl.dn_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &n_1024)?;
            cb.dispatch((1024 / 8, 1, 1), (256, 1, 1));
        }

        // Final RMSNorm + LM Head GEMV
        cb.set_pipeline(&self.pipes.dec_rmsnorm_1024);
        cb.set_buf(0, &self.dec_x_a, 0)?;
        cb.set_buf(1, w, self.dec_norm_w)?;
        cb.set_buf(2, &self.dec_h, 0)?;
        cb.dispatch((1, 1, 1), (128, 1, 1));

        cb.set_pipeline(r4);
        cb.set_buf(0, &self.dec_h, 0)?;
        cb.set_buf(1, w, self.dec_embed_wq)?;
        cb.set_buf(2, w, self.dec_embed_s)?;
        cb.set_buf(3, &self.dummy, 0)?;
        cb.set_buf(4, &self.dec_logits, 0)?;
        cb.set_bytes(5, &n_vocab)?;
        cb.dispatch((VOCAB_SIZE as u32 / 32, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fallback M=1 decode for Metal 3.2 where the pure GEMV pipelines are absent.
    fn encode_decode_step_m1_fallback(
        &self,
        cb: &mut CmdEncoder,
        offset: usize,
        enc_t: usize,
    ) -> Result<()> {
        let w = &self.weights.buf;
        let layer_ckv_bytes = (DEC_HEADS * enc_t * DEC_HEAD_DIM * 2) as u64;
        let one_i32 = 1i32;
        for l in 0..DEC_LAYERS {
            let dl = &self.dec_layers[l];
            let ckv_off = (l as u64) * layer_ckv_bytes;
            let (xa, xb) = if l % 2 == 0 {
                (&self.dec_x_a, &self.dec_x_b)
            } else {
                (&self.dec_x_b, &self.dec_x_a)
            };

            let n_2048 = 2048i32;
            cb.set_pipeline(&self.pipes.dec_gemv_rmsnorm_v16);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.in_norm_w)?;
            cb.set_buf(2, w, dl.qkv_wq)?;
            cb.set_buf(3, w, dl.qkv_s)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &n_2048)?;
            cb.dispatch((2048 / 32, 1, 1), (256, 1, 1));

            let pq = DecQkvParams {
                m: 1,
                offset: offset as i32,
                max_kv: MAX_KV as i32,
                _pad: 0,
            };
            cb.set_pipeline(&self.pipes.dec_qkv_norm_rope_cache);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.sq_norm_w)?;
            cb.set_buf(2, w, dl.sk_norm_w)?;
            cb.set_buf(3, w, self.dec_rope_inv_freq)?;
            cb.set_buf(4, &self.dec_q, 0)?;
            cb.set_buf(5, &self.sk_bufs[l], 0)?;
            cb.set_buf(6, &self.sv_bufs[l], 0)?;
            cb.set_bytes(7, &pq)?;
            cb.dispatch((1, 1, 1), (256, 1, 1));

            let pa_self = DecAttnParams {
                m: 1,
                kv_len: (offset + 1) as i32,
                offset: offset as i32,
                kv_stride: MAX_KV as i32,
            };
            self.encode_dec_attention_m1(
                cb,
                &self.dec_q,
                &self.sk_bufs[l],
                0,
                &self.sv_bufs[l],
                0,
                &self.dec_att,
                pa_self,
            )?;

            let k_1024 = 1024i32;
            cb.set_pipeline(&self.pipes.dec_gemv_res_v16);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.so_wq)?;
            cb.set_buf(2, w, dl.so_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &k_1024)?;
            cb.dispatch((1024 / 32, 1, 1), (256, 1, 1));

            let n_1024 = 1024i32;
            cb.set_pipeline(&self.pipes.dec_gemv_rmsnorm_v16);
            cb.set_buf(0, xb, 0)?;
            cb.set_buf(1, w, dl.post_norm_w)?;
            cb.set_buf(2, w, dl.cq_wq)?;
            cb.set_buf(3, w, dl.cq_s)?;
            cb.set_buf(4, &self.dec_qkv, 0)?;
            cb.set_bytes(5, &n_1024)?;
            cb.dispatch((1024 / 32, 1, 1), (256, 1, 1));

            cb.set_pipeline(&self.pipes.dec_cq_norm_transpose);
            cb.set_buf(0, &self.dec_qkv, 0)?;
            cb.set_buf(1, w, dl.cq_norm_w)?;
            cb.set_buf(2, &self.dec_q, 0)?;
            cb.set_bytes(3, &one_i32)?;
            cb.dispatch((1, 1, 1), (256, 1, 1));

            let pa_cross = DecAttnParams {
                m: 1,
                kv_len: enc_t as i32,
                offset: -1,
                kv_stride: enc_t as i32,
            };
            self.encode_dec_attention_m1(
                cb,
                &self.dec_q,
                &self.ck_buf,
                ckv_off,
                &self.cv_buf,
                ckv_off,
                &self.dec_att,
                pa_cross,
            )?;

            cb.set_pipeline(&self.pipes.dec_gemv_res_v16);
            cb.set_buf(0, &self.dec_att, 0)?;
            cb.set_buf(1, w, dl.co_wq)?;
            cb.set_buf(2, w, dl.co_s)?;
            cb.set_buf(3, xb, 0)?;
            cb.set_buf(4, xa, 0)?;
            cb.set_bytes(5, &k_1024)?;
            cb.dispatch((1024 / 32, 1, 1), (256, 1, 1));

            cb.set_pipeline(&self.pipes.dec_gemv_rmsnorm_swiglu_v16);
            cb.set_buf(0, xa, 0)?;
            cb.set_buf(1, w, dl.fin_norm_w)?;
            cb.set_buf(2, w, dl.gu_wq)?;
            cb.set_buf(3, w, dl.gu_s)?;
            cb.set_buf(4, &self.dec_mid, 0)?;
            cb.dispatch((3072 / 16, 1, 1), (256, 1, 1));

            let k_3072 = 3072i32;
            cb.set_pipeline(&self.pipes.dec_gemv_res_v16);
            cb.set_buf(0, &self.dec_mid, 0)?;
            cb.set_buf(1, w, dl.dn_wq)?;
            cb.set_buf(2, w, dl.dn_s)?;
            cb.set_buf(3, xa, 0)?;
            cb.set_buf(4, xb, 0)?;
            cb.set_bytes(5, &k_3072)?;
            cb.dispatch((1024 / 32, 1, 1), (256, 1, 1));
        }

        let n_vocab = VOCAB_SIZE as i32;
        cb.set_pipeline(&self.pipes.dec_gemv_rmsnorm_v16);
        cb.set_buf(0, &self.dec_x_a, 0)?;
        cb.set_buf(1, w, self.dec_norm_w)?;
        cb.set_buf(2, w, self.dec_embed_wq)?;
        cb.set_buf(3, w, self.dec_embed_s)?;
        cb.set_buf(4, &self.dec_logits, 0)?;
        cb.set_bytes(5, &n_vocab)?;
        cb.dispatch((VOCAB_SIZE as u32 / 32, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Ultra-fast M=1 single-token decode step (all 8 layers + LM head + argmax in ONE CB).
    fn decode_step_m1(
        &mut self,
        tok_id: u32,
        offset: usize,
        enc_t: usize,
        vocab_bias: Option<&VocabularyBias>,
        vocab_state: usize,
    ) -> Result<u32> {
        self.dec_ids.as_mut_slice::<u32>(1)[0] = tok_id;
        let w = &self.weights.buf;

        let mut cb = self.gpu.begin_cb(false)?;

        cb.set_pipeline(&self.pipes.dec_embed_i8);
        cb.set_buf(0, &self.dec_ids, 0)?;
        cb.set_buf(1, w, self.dec_embed_wq)?;
        cb.set_buf(2, w, self.dec_embed_s)?;
        cb.set_buf(3, &self.dec_x_a, 0)?;
        cb.dispatch((1, 1, 1), (128, 1, 1));

        if self.m1_fast_available() {
            self.encode_decode_step_m1_fast(&mut cb, offset, enc_t)?;
        } else {
            self.encode_decode_step_m1_fallback(&mut cb, offset, enc_t)?;
        }

        cb.set_pipeline(&self.pipes.dec_argmax_16384);
        cb.set_buf(0, &self.dec_logits, 0)?;
        cb.set_buf(1, &self.dec_out_ids, 0)?;
        cb.dispatch((1, 1, 1), (256, 1, 1));

        cb.commit()?.wait()?;
        if let Some(bias) = vocab_bias {
            let row = self.dec_logits.as_slice::<u16>(VOCAB_SIZE);
            let base_id = self.dec_out_ids.as_slice::<u32>(1)[0];
            Ok(biased_argmax_bf16(row, bias, vocab_state, base_id))
        } else {
            Ok(self.dec_out_ids.as_slice::<u32>(1)[0])
        }
    }
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Fast CPU argmax over a single BF16 logit row with additive Aho-Corasick vocabulary bonus.
/// Only invoked when `vocabulary.txt` is non-empty (`vocab_bias.is_some()`).
fn biased_argmax_bf16(row: &[u16], bias: &VocabularyBias, state: usize, base_id: u32) -> u32 {
    // `base_id` already comes from the GPU argmax with lowest-ID tie-breaking.
    let base_idx = base_id as usize;
    let mut best_id = base_id;
    let mut best_val = if base_idx < row.len() {
        bf16_bits_to_f32(row[base_idx])
    } else {
        f32::NEG_INFINITY
    };
    let w = bias.weight();
    for &tid in bias.reward_ids(state) {
        let idx = tid as usize;
        if idx < row.len() {
            let v = bf16_bits_to_f32(row[idx]) + w;
            if v > best_val || (v == best_val && tid < best_id) {
                best_val = v;
                best_id = tid;
            }
        }
    }
    best_id
}

fn find_w8a8_cache() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("NEMO_METAL_W8A8_CACHE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let home = std::env::var("HOME").context("HOME unset")?;
    let dir = PathBuf::from(home).join("Library/Caches/Nemo/cohere-v2-quant-cache");
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            let mtime = entry.metadata()?.modified()?;
            if best.as_ref().is_none_or(|(bt, _)| mtime > *bt) {
                best = Some((mtime, p));
            }
        }
    }
    match best {
        Some((_, p)) => Ok(p),
        None => bail!(
            "no pre-quantized w8a8 safetensors cache found in {}",
            dir.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
    }

    fn bf16_vec_to_f32(v: &[u16]) -> Vec<f32> {
        v.iter().map(|&b| bf16_bits_to_f32(b)).collect()
    }

    fn deterministic_bf16(n: usize, seed: u32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                f32_to_bf16_bits(x)
            })
            .collect()
    }

    fn deterministic_i8(n: usize, seed: u32) -> Vec<i8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 24) as i8).wrapping_rem(4).clamp(-3, 3)
            })
            .collect()
    }

    #[test]
    fn attention_split_count_fills_gpu_for_long_windows() {
        assert_eq!(dec_attention_split_count(1), 1);
        assert_eq!(dec_attention_split_count(31), 1);
        assert_eq!(dec_attention_split_count(32), 4);
        assert_eq!(dec_attention_split_count(64), 4);
        assert_eq!(dec_attention_split_count(80), 5);
        assert_eq!(dec_attention_split_count(112), 7);
        assert_eq!(dec_attention_split_count(125), 8);
        assert_eq!(dec_attention_split_count(1024), 8);
    }

    #[test]
    fn lm_head_slice_skips_unused_prefix_but_keeps_prompt_tail() {
        assert_eq!(lm_head_start_pos(6, 6), 5);
        assert_eq!(lm_head_start_pos(12, 6), 5);
        assert_eq!(lm_head_start_pos(40, 6), 5);
        assert_eq!(lm_head_start_pos(1, 6), 0);
        assert_eq!(lm_head_start_pos(0, 6), 0);
        assert_eq!(lm_head_start_pos(6, 0), 0);
        assert_eq!(lm_head_start_pos(5, 6), 4);
    }

    #[test]
    fn biased_argmax_uses_gpu_base_id_with_exact_tie_breaking() {
        let bias = VocabularyBias::new(&[vec![10], vec![20]], 0.5, 2);
        let mut row = vec![f32_to_bf16_bits(1.0); 64];
        row[4] = f32_to_bf16_bits(2.0);
        assert_eq!(biased_argmax_bf16(&row, &bias, 0, 4), 4);
        row[10] = f32_to_bf16_bits(1.6);
        assert_eq!(biased_argmax_bf16(&row, &bias, 0, 4), 10);

        let zero = VocabularyBias::new(&[vec![10], vec![20]], 0.0, 2);
        row[10] = f32_to_bf16_bits(2.0);
        row[20] = f32_to_bf16_bits(2.0);
        // Ties with the base argmax pick the lowest token ID.
        assert_eq!(biased_argmax_bf16(&row, &zero, 0, 4), 4);
        assert_eq!(biased_argmax_bf16(&row, &zero, 0, 20), 10);
        assert_eq!(biased_argmax_bf16(&row, &zero, 0, 10), 10);
    }

    #[test]
    fn attention_splitk_matches_flat_reference_gpu() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let lib = gpu
            .compile_library(DECODER_MSL, true)
            .expect("compile decoder library");
        let partial_pipe = lib
            .pipeline("dec_attention_splitk_partial", &[])
            .expect("splitk partial pipeline");
        let combine_pipe = lib
            .pipeline("dec_attention_splitk_combine", &[])
            .expect("splitk combine pipeline");

        let kv_stride = 64usize;
        let q_bits = deterministic_bf16(DEC_HEADS * 128, 0x1111);
        let k_bits = deterministic_bf16(8 * kv_stride * 128, 0x2222);
        let v_bits = deterministic_bf16(8 * kv_stride * 128, 0x3333);
        let q_f = bf16_vec_to_f32(&q_bits);
        let k_f = bf16_vec_to_f32(&k_bits);
        let v_f = bf16_vec_to_f32(&v_bits);

        let mut q_buf = gpu.buffer((q_bits.len() * 2) as u64).unwrap();
        q_buf
            .as_mut_slice::<u16>(q_bits.len())
            .copy_from_slice(&q_bits);
        let mut k_buf = gpu.buffer((k_bits.len() * 2) as u64).unwrap();
        k_buf
            .as_mut_slice::<u16>(k_bits.len())
            .copy_from_slice(&k_bits);
        let mut v_buf = gpu.buffer((v_bits.len() * 2) as u64).unwrap();
        v_buf
            .as_mut_slice::<u16>(v_bits.len())
            .copy_from_slice(&v_bits);

        for &(kv_len, offset, splits) in &[(3usize, -1i32, 4usize), (40, -1, 4), (40, 39, 4)] {
            let partial_buf = gpu
                .buffer((DEC_HEADS * splits * DEC_ATTN_PARTIAL_STRIDE * 4) as u64)
                .unwrap();
            let out_buf = gpu.buffer((DEC_HEADS * 128 * 2) as u64).unwrap();
            let mut cb = gpu.begin_cb(false).unwrap();
            let sp = DecAttnSplitParams {
                kv_len: kv_len as i32,
                offset,
                kv_stride: kv_stride as i32,
                splits: splits as i32,
            };
            cb.set_pipeline(&partial_pipe);
            cb.set_buf(0, &q_buf, 0).unwrap();
            cb.set_buf(1, &k_buf, 0).unwrap();
            cb.set_buf(2, &v_buf, 0).unwrap();
            cb.set_buf(3, &partial_buf, 0).unwrap();
            cb.set_bytes(4, &sp).unwrap();
            cb.dispatch((DEC_HEADS as u32, splits as u32, 1), (32, 1, 1));
            cb.set_pipeline(&combine_pipe);
            cb.set_buf(0, &partial_buf, 0).unwrap();
            cb.set_buf(1, &out_buf, 0).unwrap();
            cb.set_bytes(2, &(splits as i32)).unwrap();
            cb.dispatch((DEC_HEADS as u32, 1, 1), (32, 1, 1));
            cb.commit().unwrap().wait().unwrap();

            let out_bits = out_buf.as_slice::<u16>(DEC_HEADS * 128).to_vec();
            let out_f = bf16_vec_to_f32(&out_bits);
            let scale = 1.0f32 / (128f32).sqrt();
            for h in 0..DEC_HEADS {
                let kvh = if offset >= 0 { h >> 1 } else { h };
                let max_k = if offset >= 0 {
                    (offset + 1) as usize
                } else {
                    kv_len
                };
                let mut scores = Vec::with_capacity(max_k);
                for k in 0..max_k {
                    let mut dot = 0.0f32;
                    let kb = (kvh * kv_stride + k) * 128;
                    for d in 0..128 {
                        dot += q_f[h * 128 + d] * k_f[kb + d];
                    }
                    scores.push(dot * scale);
                }
                let m = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                let l: f32 = exps.iter().sum();
                for (d, &got) in out_f[h * 128..(h + 1) * 128].iter().enumerate() {
                    let mut acc = 0.0f32;
                    for (k, &w) in exps.iter().enumerate() {
                        let vb = (kvh * kv_stride + k) * 128 + d;
                        acc += (w / l) * v_f[vb];
                    }
                    assert!(
                        (got - acc).abs() < 0.03,
                        "h={h} d={d} kv_len={kv_len} offset={offset}: got {got}, want {acc}"
                    );
                }
            }
        }
    }

    #[test]
    fn pure_gemv_kernels_match_reference_gpu() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let lib = gpu
            .compile_library(DECODER_MSL, true)
            .expect("compile decoder library");
        let r1 = lib.pipeline("dec_gemv_1024_r1_v16", &[]).expect("r1");
        let res1 = lib.pipeline("dec_gemv_1024_res_r1_v16", &[]).expect("res1");
        let res3k = lib
            .pipeline("dec_gemv_3072_res_r1_v16", &[])
            .expect("res3k");
        let swiglu = lib
            .pipeline("dec_gemv_1024_swiglu_r1_v16", &[])
            .expect("swiglu");

        for (k, n, pipeline, has_res) in [
            (1024usize, 16usize, &r1, false),
            (1024, 16, &res1, true),
            (3072, 16, &res3k, true),
        ] {
            let x_bits = deterministic_bf16(k, 0x4444);
            let w_i8 = deterministic_i8(n * k, 0x5555);
            let sw: Vec<f32> = (0..n).map(|i| 0.01 * (i as f32 + 1.0)).collect();
            let res_bits = deterministic_bf16(n, 0x6666);
            let x_f = bf16_vec_to_f32(&x_bits);
            let res_f = bf16_vec_to_f32(&res_bits);

            let mut x_buf = gpu.buffer((k * 2) as u64).unwrap();
            x_buf.as_mut_slice::<u16>(k).copy_from_slice(&x_bits);
            let mut w_buf = gpu.buffer((n * k) as u64).unwrap();
            w_buf.as_mut_slice::<i8>(n * k).copy_from_slice(&w_i8);
            let mut sw_buf = gpu.buffer((n * 4) as u64).unwrap();
            sw_buf.as_mut_slice::<f32>(n).copy_from_slice(&sw);
            let mut res_buf = gpu.buffer((n * 2) as u64).unwrap();
            res_buf.as_mut_slice::<u16>(n).copy_from_slice(&res_bits);
            let y_buf = gpu.buffer((n * 2) as u64).unwrap();

            let mut cb = gpu.begin_cb(false).unwrap();
            cb.set_pipeline(pipeline);
            cb.set_buf(0, &x_buf, 0).unwrap();
            cb.set_buf(1, &w_buf, 0).unwrap();
            cb.set_buf(2, &sw_buf, 0).unwrap();
            cb.set_buf(3, &res_buf, 0).unwrap();
            cb.set_buf(4, &y_buf, 0).unwrap();
            cb.set_bytes(5, &(n as i32)).unwrap();
            cb.dispatch(((n / 8) as u32, 1, 1), (256, 1, 1));
            cb.commit().unwrap().wait().unwrap();

            let y_f = bf16_vec_to_f32(y_buf.as_slice::<u16>(n));
            for row in 0..n {
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x_f[i] * w_i8[row * k + i] as f32;
                }
                let q = float_to_bf16_roundtrip(acc * sw[row]);
                let want = if has_res {
                    float_to_bf16_roundtrip(res_f[row] + q)
                } else {
                    q
                };
                assert!(
                    (y_f[row] - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "k={k} row={row}: got {}, want {want}",
                    y_f[row]
                );
            }
        }

        // SwiGLU: 3072 output rows from gate [0..3072] and up [3072..6144].
        let k = 1024usize;
        let x_bits = deterministic_bf16(k, 0x7777);
        let w_i8 = deterministic_i8(6144 * k, 0x8888);
        let sw: Vec<f32> = (0..6144).map(|i| 0.001 * ((i % 17) as f32 + 1.0)).collect();
        let x_f = bf16_vec_to_f32(&x_bits);
        let mut x_buf = gpu.buffer((k * 2) as u64).unwrap();
        x_buf.as_mut_slice::<u16>(k).copy_from_slice(&x_bits);
        let mut w_buf = gpu.buffer((6144 * k) as u64).unwrap();
        w_buf.as_mut_slice::<i8>(6144 * k).copy_from_slice(&w_i8);
        let mut sw_buf = gpu.buffer((6144 * 4) as u64).unwrap();
        sw_buf.as_mut_slice::<f32>(6144).copy_from_slice(&sw);
        let y_buf = gpu.buffer((3072 * 2) as u64).unwrap();
        let mut cb = gpu.begin_cb(false).unwrap();
        cb.set_pipeline(&swiglu);
        cb.set_buf(0, &x_buf, 0).unwrap();
        cb.set_buf(1, &w_buf, 0).unwrap();
        cb.set_buf(2, &sw_buf, 0).unwrap();
        cb.set_buf(3, &y_buf, 0).unwrap();
        cb.dispatch((3072 / 8, 1, 1), (256, 1, 1));
        cb.commit().unwrap().wait().unwrap();
        let y_f = bf16_vec_to_f32(y_buf.as_slice::<u16>(3072));
        for row in [0usize, 7, 1000, 3071] {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for i in 0..k {
                g += x_f[i] * w_i8[row * k + i] as f32;
                u += x_f[i] * w_i8[(row + 3072) * k + i] as f32;
            }
            let g = float_to_bf16_roundtrip(g * sw[row]);
            let u = float_to_bf16_roundtrip(u * sw[row + 3072]);
            let want = float_to_bf16_roundtrip((g / (1.0 + (-g).exp())) * u);
            assert!(
                (y_f[row] - want).abs() <= 2e-2 * want.abs().max(1.0),
                "swiglu row={row}: got {}, want {want}",
                y_f[row]
            );
        }
    }

    fn float_to_bf16_roundtrip(v: f32) -> f32 {
        bf16_bits_to_f32(f32_to_bf16_bits(v))
    }
}
