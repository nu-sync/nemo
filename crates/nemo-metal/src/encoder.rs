//! 48-layer Cohere Transcribe 2 `w8a8` FastConformer encoder running directly on Apple Metal 4 NAX.
//!
//! Uses a single `MTLCommandBuffer` (`MTLDispatchTypeConcurrent` + explicit `MTLBarrierScopeBuffers`)
//! on Stop finalization, static pre-allocated activation buffers, and zero-copy `mmap` weights.

use crate::metal::{Buf, CmdEncoder, Gpu, Library, Pipe, ResidencySet};
use crate::safetensors::PackedWeights;
use anyhow::Result;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub const NUM_LAYERS: usize = 48;
pub const HIDDEN: usize = 1280;
pub const INTER: usize = 3840;
pub const HEADS: usize = 8;
pub const HEAD_DIM: usize = 160;

const ENCODER_MSL: &str = include_str!("shaders/encoder.metal");
const ENCODER_M32_MSL: &str = include_str!("shaders/encoder_m32.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct LinParams {
    m: i32,
    k: i32,
    n: i32,
    _pad: i32,
}

struct LayerOffsets {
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

struct EncoderPipes {
    f32_to_bf16: Pipe,
    bf16_to_f32: Pipe,
    slc_evict_sum: Pipe,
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
}

impl EncoderPipes {
    fn compile(lib: &Library) -> Result<Self> {
        Ok(Self {
            f32_to_bf16: lib.pipeline("f32_to_bf16", &[])?,
            bf16_to_f32: lib.pipeline("bf16_to_f32", &[])?,
            slc_evict_sum: lib.pipeline("slc_evict_sum", &[])?,
            rmsnorm_quant_i8: lib.pipeline("rmsnorm_quant_i8_d1280", &[])?,
            rmsnorm_bf16: lib.pipeline("rmsnorm_bf16_d1280", &[])?,
            fused_swiglu_quant_i8: lib.pipeline("fused_swiglu_quant_i8_3840", &[])?,

            w8a8_64x64_bi: lib.pipeline("nax_w8a8_64x64_bi", &[])?,
            w8a8_dksk_32x32_k2_bi: lib.pipeline("nax_w8a8_dksk_32x32_k2_bi", &[])?,
            w8a8_64x32_bi_rh: lib.pipeline("nax_w8a8_64x32_bi_rh", &[])?,
            w8a8_dksk_32x32_k4_bi_rh: lib.pipeline("nax_w8a8_dksk_32x32_k4_bi_rh", &[])?,
            w8a8_64x64: lib.pipeline("nax_w8a8_64x64", &[])?,
            w8a8_dksk_32x32_k2: lib.pipeline("nax_w8a8_dksk_32x32_k2", &[])?,
            w8a8_64x32_bi: lib.pipeline("nax_w8a8_64x32_bi", &[])?,
            w8a8_dksk_32x32_k4_bi: lib.pipeline("nax_w8a8_dksk_32x32_k4_bi", &[])?,
            w8a16_64x32_bi_r1: lib.pipeline("nax_w8a16_64x32_bi_r1", &[])?,
            w8a16_dksk_32x32_k4_bi_r1: lib.pipeline("nax_w8a16_dksk_32x32_k4_bi_r1", &[])?,

            qkv_norm_rope: lib.pipeline("qkv_norm_rope_h8_d160", &[])?,
            flash_q16_k64: lib.pipeline("nax_flash_d160_q16_k64", &[])?,
            flash_q32_k128: lib.pipeline("nax_flash_d160_q32_k128", &[])?,
            flash_q16_k256: lib.pipeline("nax_flash_d160_q16_k256", &[])?,
            flash_tiled: lib.pipeline("nax_flash_d160_tiled", &[])?,
            oproj_sk_16x32_k8: lib.pipeline("nax_oproj_sk_16x32_k8", &[])?,
            oproj_sk_32x32_k4: lib.pipeline("nax_oproj_sk_32x32_k4", &[])?,
            oproj_coop_64x32: lib.pipeline("nax_oproj_coop_64x32", &[])?,
            glu_dwconv: lib.pipeline("glu_dwconv1d_k9_bn_silu", &[])?,

            w8a8_dksk_32x16_k4_bi: lib.pipeline("nax_w8a8_dksk_32x16_k4_bi", &[]).ok(),
            w8a8_dksk_32x16_k4_bi_rh: lib.pipeline("nax_w8a8_dksk_32x16_k4_bi_rh", &[]).ok(),
            w8a16_dksk_32x16_k4_bi_r1: lib.pipeline("nax_w8a16_dksk_32x16_k4_bi_r1", &[]).ok(),
            oproj_sk_32x16_k4: lib.pipeline("nax_oproj_sk_32x16_k4", &[]).ok(),
        })
    }
}

pub struct MetalEncoder {
    gpu: Gpu,
    weights: PackedWeights,
    _residency: ResidencySet,
    _lib: Library,
    pipes: EncoderPipes,
    layers: Vec<LayerOffsets>,
    out_norm_w: u64,
    max_t: usize,

    // Pre-allocated static activation buffers (zero per-call allocations).
    pub io_f32: Buf,  // [max_t, 1280] f32 for host I/O
    x_a: Buf,         // [max_t, 1280] bf16 ping-pong A
    x_b: Buf,         // [max_t, 1280] bf16 ping-pong B
    h_q: Buf,         // [max_t, 3840] int8 (reused for 1280 and 3840)
    h_s: Buf,         // [max_t] f32 scales
    gu_buf: Buf, // [max_t, 7680] bf16 (also reused for qkv [max_t, 3840] & conv pw1 [max_t, 2560])
    q_buf: Buf,  // [8, max_t, 160] bf16
    k_buf: Buf,  // [8, max_t, 160] bf16
    v_buf: Buf,  // [8, max_t, 160] bf16
    o_buf: Buf,  // [8, max_t, 160] bf16 (also reused for dwconv [max_t, 1280])
    dummy: Buf,  // 64B dummy buffer for unused optional bindings
    slc_scratch: Buf, // 144 MB read-only SLC eviction buffer
    slc_sink: Buf,
}

impl MetalEncoder {
    pub fn open(w8a8_safetensors: &Path, max_t: usize) -> Result<Self> {
        let gpu = Gpu::open()?;
        let weights = PackedWeights::load(&gpu, w8a8_safetensors)?;
        let force_m32 = std::env::var("NEMO_METAL_FORCE_M32").as_deref() == Ok("1");
        let lib = if !force_m32 {
            match gpu.compile_library(ENCODER_MSL, true) {
                Ok(lib) => lib,
                Err(_) => gpu.compile_library(ENCODER_M32_MSL, false)?,
            }
        } else {
            gpu.compile_library(ENCODER_M32_MSL, false)?
        };
        let pipes = EncoderPipes::compile(&lib)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            layers.push(LayerOffsets {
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
        let out_norm_w = weights.offset("p.model.encoder.out_norm.weight")?;

        let io_f32 = gpu.buffer((max_t * HIDDEN * 4) as u64)?;
        let x_a = gpu.buffer((max_t * HIDDEN * 2) as u64)?;
        let x_b = gpu.buffer((max_t * HIDDEN * 2) as u64)?;
        let h_q = gpu.buffer((max_t * INTER) as u64)?;
        let h_s = gpu.buffer((max_t * 4) as u64)?;
        let gu_buf = gpu.buffer((max_t * 2 * INTER * 2) as u64)?;
        let q_buf = gpu.buffer((HEADS * max_t * HEAD_DIM * 2) as u64)?;
        let k_buf = gpu.buffer((HEADS * max_t * HEAD_DIM * 2) as u64)?;
        let v_buf = gpu.buffer((HEADS * max_t * HEAD_DIM * 2) as u64)?;
        let o_buf = gpu.buffer((HEADS * max_t * HEAD_DIM * 2) as u64)?;
        let dummy = gpu.buffer(64)?;
        let mut slc_scratch = gpu.buffer(144 * 1024 * 1024)?;
        // Initialize SLC scratch once with non-zero floats (read-only during timed runs).
        for v in slc_scratch.as_mut_slice::<f32>(36 * 1024 * 1024) {
            *v = 1.0;
        }
        let slc_sink = gpu.buffer(64)?;

        let residency = gpu.residency_set(&[
            &weights.buf,
            &io_f32,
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
        ])?;

        Ok(Self {
            gpu,
            weights,
            _residency: residency,
            _lib: lib,
            pipes,
            layers,
            out_norm_w,
            max_t,
            io_f32,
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
            slc_scratch,
            slc_sink,
        })
    }

    /// Read-only >128 MB GPU reduction to evict Apple Silicon SLC before a timed run.
    pub fn evict_slc(&self) -> Result<()> {
        let mut enc = self.gpu.begin_cb(false)?;
        enc.set_pipeline(&self.pipes.slc_evict_sum);
        enc.set_buf(0, &self.slc_scratch, 0)?;
        enc.set_buf(1, &self.slc_sink, 0)?;
        let count4 = (36 * 1024 * 1024 / 4) as u32;
        enc.set_bytes(2, &count4)?;
        enc.dispatch((256, 1, 1), (256, 1, 1));
        enc.commit()?.wait()?;
        Ok(())
    }

    /// Upload `[t_len, 1280]` f32 input and convert to bf16 in `x_a`.
    pub fn load_input_f32(&mut self, data: &[f32], t_len: usize) -> Result<()> {
        assert!(t_len <= self.max_t);
        let n = t_len * HIDDEN;
        self.io_f32
            .as_mut_slice::<f32>(n)
            .copy_from_slice(&data[..n]);
        let mut enc = self.gpu.begin_cb(false)?;
        enc.set_pipeline(&self.pipes.f32_to_bf16);
        enc.set_buf(0, &self.io_f32, 0)?;
        enc.set_buf(1, &self.x_a, 0)?;
        let count = n as u32;
        enc.set_bytes(2, &count)?;
        enc.dispatch((count.div_ceil(256), 1, 1), (256, 1, 1));
        enc.commit()?.wait()?;
        Ok(())
    }

    /// Read `[t_len, 1280]` bf16 output from `x_b` (after out_norm) or `x_a` (raw layers) back as f32.
    pub fn read_output_f32(&self, t_len: usize, from_x_b: bool) -> Result<Vec<f32>> {
        let n = t_len * HIDDEN;
        let src = if from_x_b { &self.x_b } else { &self.x_a };
        let mut enc = self.gpu.begin_cb(false)?;
        enc.set_pipeline(&self.pipes.bf16_to_f32);
        enc.set_buf(0, src, 0)?;
        enc.set_buf(1, &self.io_f32, 0)?;
        let count = n as u32;
        enc.set_bytes(2, &count)?;
        enc.dispatch((count.div_ceil(256), 1, 1), (256, 1, 1));
        enc.commit()?.wait()?;
        Ok(self.io_f32.as_slice::<f32>(n).to_vec())
    }

    /// Run all 48 encoder layers + `out_norm` in a single concurrent `MTLCommandBuffer`
    /// (or chunked by `chunk_layers` when `cancel` is provided).
    /// Returns GPU duration in milliseconds (`GPUStartTime..GPUEndTime`).
    pub fn run_layers(
        &self,
        t_len: usize,
        num_layers: usize,
        apply_out_norm: bool,
        chunk_layers: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<f64> {
        let chunk = if chunk_layers == 0 {
            num_layers
        } else {
            chunk_layers
        };
        let mut total_gpu_ms = 0.0;
        let mut cur_layer = 0;

        while cur_layer < num_layers {
            if let Some(flag) = cancel
                && flag.load(Ordering::Relaxed)
            {
                return Ok(total_gpu_ms);
            }
            let end_layer = (cur_layer + chunk).min(num_layers);
            let is_last = end_layer == num_layers;

            let mut enc = self.gpu.begin_cb(false)?;
            for l in cur_layer..end_layer {
                self.encode_layer(&mut enc, &self.layers[l], t_len)?;
            }
            if is_last && apply_out_norm {
                // Final out_norm: x_a -> x_b
                enc.set_pipeline(&self.pipes.rmsnorm_bf16);
                enc.set_buf(0, &self.x_a, 0)?;
                enc.set_buf(1, &self.weights.buf, self.out_norm_w)?;
                enc.set_buf(2, &self.x_b, 0)?;
                enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));
            }
            total_gpu_ms += enc.commit()?.wait()?;
            cur_layer = end_layer;
        }
        Ok(total_gpu_ms)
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

        // 1) RMSNorm + INT8 quant: x_in -> h_q, h_s
        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, x_in, 0)?;
        enc.set_buf(1, w, norm_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        // 2) Gate+Up linear: h_q [M, 1280] -> gu_buf [M, 7680]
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

        // 3) Fused SwiGLU + INT8 quant: gu_buf [M, 7680] -> h_q [M, 3840], h_s [M]
        enc.set_pipeline(&self.pipes.fused_swiglu_quant_i8);
        enc.set_buf(0, &self.gu_buf, 0)?;
        enc.set_buf(1, &self.h_q, 0)?;
        enc.set_buf(2, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (192, 1, 1));

        // 4) Down projection + 0.5*residual: h_q [M, 3840] -> x_out [M, 1280]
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

    fn encode_layer(&self, enc: &mut CmdEncoder, l: &LayerOffsets, t_len: usize) -> Result<()> {
        let m = t_len as i32;
        let w = &self.weights.buf;

        // --- Sub-block 1: FFN1 (x_a -> x_b) ---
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

        // --- Sub-block 2: Self-Attention (x_b -> x_a) ---
        // 2a) RMSNorm + INT8 quant: x_b -> h_q, h_s
        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, &self.x_b, 0)?;
        enc.set_buf(1, w, l.norm_attn_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        // 2b) QKV linear: h_q [M, 1280] -> gu_buf [M, 3840]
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

        // 2c) Fused QKV split + Q/K RMSNorm + RoPE + transpose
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

        // 2d) NAX FlashAttention dh=160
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

        // 2e) Direct-from-heads NAX O-proj + residual: o_buf + x_b -> x_a
        if t_len <= 256
            && let Some(p32x16) = self.pipes.oproj_sk_32x16_k4.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 16;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else if t_len <= 96 {
            enc.set_pipeline(&self.pipes.oproj_sk_16x32_k8);
            let tiles_m = (t_len as u32).div_ceil(16);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (256, 1, 1));
        } else if t_len <= 256 {
            enc.set_pipeline(&self.pipes.oproj_sk_32x32_k4);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.oproj_coop_64x32);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        }

        // --- Sub-block 3: Convolution (x_a -> x_b) ---
        // 3a) RMSNorm + INT8 quant: x_a -> h_q, h_s
        enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
        enc.set_buf(0, &self.x_a, 0)?;
        enc.set_buf(1, w, l.norm_conv_w)?;
        enc.set_buf(2, &self.h_q, 0)?;
        enc.set_buf(3, &self.h_s, 0)?;
        enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));

        // 3b) PW1 linear: h_q [M, 1280] -> gu_buf [M, 2560]
        let p_pw1 = LinParams {
            m,
            k: HIDDEN as i32,
            n: (2 * HIDDEN) as i32,
            _pad: 0,
        };
        if t_len > 256 {
            enc.set_pipeline(&self.pipes.w8a8_64x64_bi);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (2 * HIDDEN as u32) / 64;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else if t_len > 160 {
            enc.set_pipeline(&self.pipes.w8a8_64x32_bi);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (2 * HIDDEN as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else if t_len <= 160
            && let Some(p32x16) = self.pipes.w8a8_dksk_32x16_k4_bi.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (2 * HIDDEN as u32) / 16;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k4_bi);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (2 * HIDDEN as u32) / 32;
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        }

        // 3c) Fused GLU + DWConv1d(k=9) + BN + SiLU: gu_buf -> o_buf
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

        // 3d) PW2 linear + 1.0*residual: o_buf + x_a -> x_b
        let p_pw2 = LinParams {
            m,
            k: HIDDEN as i32,
            n: HIDDEN as i32,
            _pad: 0,
        };
        if t_len > 256 {
            enc.set_pipeline(&self.pipes.w8a16_64x32_bi_r1);
            let tiles_m = (t_len as u32).div_ceil(64);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else if t_len <= 160
            && let Some(p32x16) = self.pipes.w8a16_dksk_32x16_k4_bi_r1.as_ref()
        {
            enc.set_pipeline(p32x16);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 16;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.w8a16_dksk_32x32_k4_bi_r1);
            let tiles_m = (t_len as u32).div_ceil(32);
            let tiles_n = (HIDDEN as u32) / 32;
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
        }

        // --- Sub-block 4: FFN2 (x_b -> x_a) ---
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

    /// Print pipeline occupancy stats and cold-SLC per-stage GPU breakdown across all 48 layers.
    pub fn profile_stages(&self, t_len: usize) -> Result<()> {
        let pipes_info: &[(&str, &Pipe)] = &[
            ("rmsnorm_quant_i8", &self.pipes.rmsnorm_quant_i8),
            ("fused_swiglu_quant_i8", &self.pipes.fused_swiglu_quant_i8),
            ("w8a8_64x64_bi", &self.pipes.w8a8_64x64_bi),
            ("w8a8_dksk_32x32_k2_bi", &self.pipes.w8a8_dksk_32x32_k2_bi),
            ("w8a8_64x32_bi_rh", &self.pipes.w8a8_64x32_bi_rh),
            (
                "w8a8_dksk_32x32_k4_bi_rh",
                &self.pipes.w8a8_dksk_32x32_k4_bi_rh,
            ),
            ("w8a8_64x64", &self.pipes.w8a8_64x64),
            ("w8a8_dksk_32x32_k2", &self.pipes.w8a8_dksk_32x32_k2),
            ("w8a8_64x32_bi", &self.pipes.w8a8_64x32_bi),
            ("w8a8_dksk_32x32_k4_bi", &self.pipes.w8a8_dksk_32x32_k4_bi),
            ("w8a16_64x32_bi_r1", &self.pipes.w8a16_64x32_bi_r1),
            (
                "w8a16_dksk_32x32_k4_bi_r1",
                &self.pipes.w8a16_dksk_32x32_k4_bi_r1,
            ),
            ("qkv_norm_rope", &self.pipes.qkv_norm_rope),
            ("flash_q16_k64", &self.pipes.flash_q16_k64),
            ("flash_q32_k128", &self.pipes.flash_q32_k128),
            ("flash_q16_k256", &self.pipes.flash_q16_k256),
            ("flash_tiled", &self.pipes.flash_tiled),
            ("oproj_sk_16x32_k8", &self.pipes.oproj_sk_16x32_k8),
            ("oproj_sk_32x32_k4", &self.pipes.oproj_sk_32x32_k4),
            ("oproj_coop_64x32", &self.pipes.oproj_coop_64x32),
            ("glu_dwconv", &self.pipes.glu_dwconv),
        ];
        let opt_pipes: &[(&str, &Option<Pipe>)] = &[
            ("w8a8_dksk_32x16_k4_bi", &self.pipes.w8a8_dksk_32x16_k4_bi),
            (
                "w8a8_dksk_32x16_k4_bi_rh",
                &self.pipes.w8a8_dksk_32x16_k4_bi_rh,
            ),
            (
                "w8a16_dksk_32x16_k4_bi_r1",
                &self.pipes.w8a16_dksk_32x16_k4_bi_r1,
            ),
            ("oproj_sk_32x16_k4", &self.pipes.oproj_sk_32x16_k4),
        ];
        eprintln!("=== Pipeline Occupancy Stats ===");
        for (name, p) in pipes_info {
            eprintln!(
                "  {name:<26} max_tg_threads={:<4} static_tg_mem={}B",
                p.max_threads_per_tg(),
                p.static_tg_mem()
            );
        }
        for (name, p) in opt_pipes {
            if let Some(p) = p {
                eprintln!(
                    "  {name:<26} max_tg_threads={:<4} static_tg_mem={}B",
                    p.max_threads_per_tg(),
                    p.static_tg_mem()
                );
            }
        }

        let m = t_len as i32;
        let w = &self.weights.buf;
        let time_stage = |f: &dyn Fn(&mut CmdEncoder, &LayerOffsets) -> Result<()>| -> Result<f64> {
            // Warmup + 3 cold-SLC medians
            let mut samples = Vec::with_capacity(3);
            for r in 0..4 {
                self.evict_slc()?;
                let mut enc = self.gpu.begin_cb(false)?;
                for l in &self.layers {
                    f(&mut enc, l)?;
                }
                let ms = enc.commit()?.wait()?;
                if r > 0 {
                    samples.push(ms);
                }
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            Ok(samples[1])
        };

        let rms = time_stage(&|enc, l| {
            enc.set_pipeline(&self.pipes.rmsnorm_quant_i8);
            enc.set_buf(0, &self.x_a, 0)?;
            enc.set_buf(1, w, l.norm_ff1_w)?;
            enc.set_buf(2, &self.h_q, 0)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.dispatch((t_len as u32, 1, 1), (160, 1, 1));
            Ok(())
        })?;
        let gu = time_stage(&|enc, l| {
            let p_gu = LinParams {
                m,
                k: HIDDEN as i32,
                n: (2 * INTER) as i32,
                _pad: 0,
            };
            if t_len > 96 {
                enc.set_pipeline(&self.pipes.w8a8_64x64_bi);
                enc.set_buf(0, &self.h_q, 0)?;
                enc.set_buf(1, w, l.ff1_gu_w)?;
                enc.set_buf(2, w, l.ff1_gu_s)?;
                enc.set_buf(3, &self.h_s, 0)?;
                enc.set_buf(4, w, l.ff1_gu_b)?;
                enc.set_buf(5, &self.dummy, 0)?;
                enc.set_buf(6, &self.gu_buf, 0)?;
                enc.set_bytes(7, &p_gu)?;
                enc.dispatch(
                    ((t_len as u32).div_ceil(64) * (2 * INTER as u32) / 64, 1, 1),
                    (128, 1, 1),
                );
            } else {
                enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k2_bi);
                enc.set_buf(0, &self.h_q, 0)?;
                enc.set_buf(1, w, l.ff1_gu_w)?;
                enc.set_buf(2, w, l.ff1_gu_s)?;
                enc.set_buf(3, &self.h_s, 0)?;
                enc.set_buf(4, w, l.ff1_gu_b)?;
                enc.set_buf(5, &self.dummy, 0)?;
                enc.set_buf(6, &self.gu_buf, 0)?;
                enc.set_bytes(7, &p_gu)?;
                enc.dispatch(
                    ((t_len as u32).div_ceil(32) * (2 * INTER as u32) / 32, 1, 1),
                    (64, 1, 1),
                );
            }
            Ok(())
        })?;
        let swiglu = time_stage(&|enc, _l| {
            enc.set_pipeline(&self.pipes.fused_swiglu_quant_i8);
            enc.set_buf(0, &self.gu_buf, 0)?;
            enc.set_buf(1, &self.h_q, 0)?;
            enc.set_buf(2, &self.h_s, 0)?;
            enc.dispatch((t_len as u32, 1, 1), (192, 1, 1));
            Ok(())
        })?;
        let dn = time_stage(&|enc, l| {
            let p_dn = LinParams {
                m,
                k: INTER as i32,
                n: HIDDEN as i32,
                _pad: 0,
            };
            let (pipe, tiles_m, tiles_n, threads) = if t_len > 256 {
                (
                    &self.pipes.w8a8_64x32_bi_rh,
                    (t_len as u32).div_ceil(64),
                    (HIDDEN as u32) / 32,
                    128,
                )
            } else if t_len <= 160
                && let Some(p) = self.pipes.w8a8_dksk_32x16_k4_bi_rh.as_ref()
            {
                (p, (t_len as u32).div_ceil(32), (HIDDEN as u32) / 16, 128)
            } else {
                (
                    &self.pipes.w8a8_dksk_32x32_k4_bi_rh,
                    (t_len as u32).div_ceil(32),
                    (HIDDEN as u32) / 32,
                    128,
                )
            };
            enc.set_pipeline(pipe);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.ff1_dn_w)?;
            enc.set_buf(2, w, l.ff1_dn_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.ff1_dn_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_dn)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (threads, 1, 1));
            Ok(())
        })?;
        let qkv = time_stage(&|enc, l| {
            let p_qkv = LinParams {
                m,
                k: HIDDEN as i32,
                n: (3 * HIDDEN) as i32,
                _pad: 0,
            };
            if t_len > 128 {
                enc.set_pipeline(&self.pipes.w8a8_64x64);
                enc.set_buf(0, &self.h_q, 0)?;
                enc.set_buf(1, w, l.qkv_w)?;
                enc.set_buf(2, w, l.qkv_s)?;
                enc.set_buf(3, &self.h_s, 0)?;
                enc.set_buf(4, &self.dummy, 0)?;
                enc.set_buf(5, &self.dummy, 0)?;
                enc.set_buf(6, &self.gu_buf, 0)?;
                enc.set_bytes(7, &p_qkv)?;
                enc.dispatch(
                    ((t_len as u32).div_ceil(64) * (3 * HIDDEN as u32) / 64, 1, 1),
                    (128, 1, 1),
                );
            } else {
                enc.set_pipeline(&self.pipes.w8a8_dksk_32x32_k2);
                enc.set_buf(0, &self.h_q, 0)?;
                enc.set_buf(1, w, l.qkv_w)?;
                enc.set_buf(2, w, l.qkv_s)?;
                enc.set_buf(3, &self.h_s, 0)?;
                enc.set_buf(4, &self.dummy, 0)?;
                enc.set_buf(5, &self.dummy, 0)?;
                enc.set_buf(6, &self.gu_buf, 0)?;
                enc.set_bytes(7, &p_qkv)?;
                enc.dispatch(
                    ((t_len as u32).div_ceil(32) * (3 * HIDDEN as u32) / 32, 1, 1),
                    (64, 1, 1),
                );
            }
            Ok(())
        })?;
        let rope = time_stage(&|enc, l| {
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
            Ok(())
        })?;
        let flash = time_stage(&|enc, _l| {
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
            Ok(())
        })?;
        let oproj = time_stage(&|enc, l| {
            let (pipe, tiles_m, tiles_n, threads) = if t_len <= 256
                && let Some(p) = self.pipes.oproj_sk_32x16_k4.as_ref()
            {
                (p, (t_len as u32).div_ceil(32), (HIDDEN as u32) / 16, 128)
            } else if t_len <= 96 {
                (
                    &self.pipes.oproj_sk_16x32_k8,
                    (t_len as u32).div_ceil(16),
                    (HIDDEN as u32) / 32,
                    256,
                )
            } else if t_len <= 256 {
                (
                    &self.pipes.oproj_sk_32x32_k4,
                    (t_len as u32).div_ceil(32),
                    (HIDDEN as u32) / 32,
                    128,
                )
            } else {
                (
                    &self.pipes.oproj_coop_64x32,
                    (t_len as u32).div_ceil(64),
                    (HIDDEN as u32) / 32,
                    128,
                )
            };
            enc.set_pipeline(pipe);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.o_w)?;
            enc.set_buf(2, w, l.o_s)?;
            enc.set_buf(3, w, l.o_b)?;
            enc.set_buf(4, &self.x_b, 0)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_bytes(6, &m)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (threads, 1, 1));
            Ok(())
        })?;
        let pw1 = time_stage(&|enc, l| {
            let p_pw1 = LinParams {
                m,
                k: HIDDEN as i32,
                n: (2 * HIDDEN) as i32,
                _pad: 0,
            };
            let (pipe, tiles_m, tiles_n) = if t_len > 256 {
                (
                    &self.pipes.w8a8_64x64_bi,
                    (t_len as u32).div_ceil(64),
                    (2 * HIDDEN as u32) / 64,
                )
            } else if t_len > 160 {
                (
                    &self.pipes.w8a8_64x32_bi,
                    (t_len as u32).div_ceil(64),
                    (2 * HIDDEN as u32) / 32,
                )
            } else if let Some(p) = self.pipes.w8a8_dksk_32x16_k4_bi.as_ref() {
                (p, (t_len as u32).div_ceil(32), (2 * HIDDEN as u32) / 16)
            } else {
                (
                    &self.pipes.w8a8_dksk_32x32_k4_bi,
                    (t_len as u32).div_ceil(32),
                    (2 * HIDDEN as u32) / 32,
                )
            };
            enc.set_pipeline(pipe);
            enc.set_buf(0, &self.h_q, 0)?;
            enc.set_buf(1, w, l.pw1_w)?;
            enc.set_buf(2, w, l.pw1_s)?;
            enc.set_buf(3, &self.h_s, 0)?;
            enc.set_buf(4, w, l.pw1_b)?;
            enc.set_buf(5, &self.dummy, 0)?;
            enc.set_buf(6, &self.gu_buf, 0)?;
            enc.set_bytes(7, &p_pw1)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
            Ok(())
        })?;
        let dwconv = time_stage(&|enc, l| {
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
            Ok(())
        })?;
        let pw2 = time_stage(&|enc, l| {
            let p_pw2 = LinParams {
                m,
                k: HIDDEN as i32,
                n: HIDDEN as i32,
                _pad: 0,
            };
            let (pipe, tiles_m, tiles_n) = if t_len > 256 {
                (
                    &self.pipes.w8a16_64x32_bi_r1,
                    (t_len as u32).div_ceil(64),
                    (HIDDEN as u32) / 32,
                )
            } else if t_len <= 160
                && let Some(p) = self.pipes.w8a16_dksk_32x16_k4_bi_r1.as_ref()
            {
                (p, (t_len as u32).div_ceil(32), (HIDDEN as u32) / 16)
            } else {
                (
                    &self.pipes.w8a16_dksk_32x32_k4_bi_r1,
                    (t_len as u32).div_ceil(32),
                    (HIDDEN as u32) / 32,
                )
            };
            enc.set_pipeline(pipe);
            enc.set_buf(0, &self.o_buf, 0)?;
            enc.set_buf(1, w, l.pw2_w)?;
            enc.set_buf(2, w, l.pw2_s)?;
            enc.set_buf(3, &self.dummy, 0)?;
            enc.set_buf(4, w, l.pw2_b)?;
            enc.set_buf(5, &self.x_a, 0)?;
            enc.set_buf(6, &self.x_b, 0)?;
            enc.set_bytes(7, &p_pw2)?;
            enc.dispatch((tiles_m * tiles_n, 1, 1), (128, 1, 1));
            Ok(())
        })?;

        let sum = 4.0 * rms
            + 2.0 * gu
            + 2.0 * swiglu
            + 2.0 * dn
            + qkv
            + rope
            + flash
            + oproj
            + pw1
            + dwconv
            + pw2;
        eprintln!("\n=== Cold-SLC 48-Layer Per-Stage GPU Breakdown (T={t_len}) ===");
        let row = |name: &str, ms: f64, mb: f64| {
            let bw = if mb > 0.0 { mb / ms } else { 0.0 };
            eprintln!(
                "  {name:<24} {ms:6.2} ms ({:4.1}%)  weights={mb:6.1} MB  eff_bw={bw:5.1} GB/s",
                100.0 * ms / sum
            );
        };
        row("4x rmsnorm_quant_i8", 4.0 * rms, 0.5);
        row("2x ffn_gate_up (96L)", 2.0 * gu, 943.7);
        row("2x fused_swiglu_quant", 2.0 * swiglu, 0.0);
        row("2x ffn_down (96L)", 2.0 * dn, 471.9);
        row("1x attn_qkv (48L)", qkv, 235.9);
        row("1x qkv_norm_rope", rope, 0.1);
        row("1x nax_flash_attn", flash, 0.0);
        row("1x attn_oproj (48L)", oproj, 78.6);
        row("1x conv_pw1 (48L)", pw1, 157.3);
        row("1x glu_dwconv1d", dwconv, 1.1);
        row("1x conv_pw2 (48L)", pw2, 78.6);
        eprintln!("  {:-<70}", "");
        eprintln!("  Sum of isolated stages:  {sum:6.2} ms (total weights 1967 MB)");
        Ok(())
    }
}
