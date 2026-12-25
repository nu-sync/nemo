//! Static compiled executor for the DPDFNet2 48 kHz HR ONNX graph.
//!
//! All tensor shapes, broadcast strides, and buffer offsets are resolved once at
//! load time into a contiguous arena so `run_frame()` performs zero heap
//! allocations per hop.

use crate::accelerate::{mtrans, sgemm, sgemv, vexpf, vlogf, vtanhf};
use crate::onnx::{DTYPE_FLOAT, DTYPE_INT64, OnnxModel, TensorData};
#[cfg(target_arch = "aarch64")]
use crate::simd::gru_step_lbr_neon_packed;
use crate::simd::{pack_gru_r_tiles, sigmoid_slice, tanh_slice};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
enum TensorLoc {
    Const { off: usize, len: usize },
    Dyn { off: usize, len: usize },
}

impl TensorLoc {
    #[inline]
    fn slice<'a>(&self, consts: &'a [f32], arena: &'a [f32]) -> &'a [f32] {
        match *self {
            TensorLoc::Const { off, len } => &consts[off..off + len],
            TensorLoc::Dyn { off, len } => &arena[off..off + len],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OutSlot {
    off: usize,
    len: usize,
}

#[derive(Debug, Clone, Copy)]
enum UnaryKind {
    Relu,
    Sigmoid,
    Tanh,
    Sqrt,
    Log,
}

#[derive(Debug, Clone, Copy)]
enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone)]
enum BinaryMode {
    SameShape,
    ScalarRhs,
    ScalarLhs,
    LastDimRhs {
        inner: usize,
    },
    LastDimLhs {
        inner: usize,
    },
    MidBroadcast {
        outer: usize,
        mid: usize,
        inner: usize,
    },
    General {
        dims: Vec<usize>,
        a_strides: Vec<usize>,
        b_strides: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
enum Op {
    Unary {
        kind: UnaryKind,
        src: TensorLoc,
        dst: OutSlot,
    },
    Binary {
        kind: BinaryKind,
        a: TensorLoc,
        b: TensorLoc,
        mode: BinaryMode,
        dst: OutSlot,
    },
    Transpose {
        src: TensorLoc,
        in_shape: Vec<usize>,
        perm: Vec<usize>,
        dst: OutSlot,
    },
    Slice {
        src: TensorLoc,
        in_strides: Vec<usize>,
        starts: Vec<usize>,
        steps: Vec<usize>,
        out_shape: Vec<usize>,
        contig_inner: usize,
        dst: OutSlot,
    },
    Split {
        src: TensorLoc,
        outer: usize,
        in_axis: usize,
        inner: usize,
        splits: Vec<usize>,
        dsts: Vec<OutSlot>,
    },
    Concat {
        srcs: Vec<(TensorLoc, usize)>,
        outer: usize,
        inner: usize,
        dst: OutSlot,
    },
    Gather {
        src: TensorLoc,
        outer: usize,
        axis_dim: usize,
        inner: usize,
        index: usize,
        dst: OutSlot,
    },
    PadReflect {
        src: TensorLoc,
        in_shape: Vec<usize>,
        in_strides: Vec<usize>,
        pads_begin: Vec<usize>,
        out_shape: Vec<usize>,
        dst: OutSlot,
    },
    ReduceSum {
        src: TensorLoc,
        in_shape: Vec<usize>,
        reduce_axes: Vec<bool>,
        in_to_out: Vec<Option<usize>>,
        dst: OutSlot,
    },
    LayerNorm {
        x: TensorLoc,
        scale: TensorLoc,
        bias: TensorLoc,
        outer: usize,
        inner: usize,
        eps: f32,
        dst: OutSlot,
    },
    Gemm {
        a: TensorLoc,
        b: TensorLoc,
        c: Option<(TensorLoc, usize)>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
        dst: OutSlot,
    },
    MatMul {
        a: TensorLoc,
        b: TensorLoc,
        batch_dims: Vec<usize>,
        a_batch_strides: Vec<usize>,
        b_batch_strides: Vec<usize>,
        m: usize,
        n: usize,
        k: usize,
        dst: OutSlot,
    },
    Conv2d {
        x: TensorLoc,
        w: TensorLoc,
        bias: Option<TensorLoc>,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        h_out: usize,
        w_out: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pad_t: usize,
        pad_l: usize,
        group: usize,
        dst: OutSlot,
    },
    GruBidirectional {
        x: TensorLoc,
        w: TensorLoc,
        r: TensorLoc,
        r_packed: Option<TensorLoc>,
        b: TensorLoc,
        init_h: TensorLoc,
        seq_len: usize,
        batch: usize,
        input_size: usize,
        hidden_size: usize,
        linear_before_reset: bool,
        dst_y: OutSlot,
        dst_yh: OutSlot,
    },
}

pub struct CompiledGraph {
    consts: Vec<f32>,
    ops: Vec<Op>,
    arena_len: usize,
    max_im2col: usize,
    max_gru_xw: usize,
    max_gru_h: usize,
    spec_in: OutSlot,
    state_in: OutSlot,
    spec_out: TensorLoc,
    state_out: TensorLoc,
}

pub struct Workspace {
    arena: Vec<f32>,
    im2col: Vec<f32>,
    gru_xw: Vec<f32>,
    gru_hr: Vec<f32>,
    gru_h: Vec<f32>,
}

impl CompiledGraph {
    pub fn compile(model: &OnnxModel, spec_len: usize, state_len: usize) -> Result<Self> {
        let mut consts = Vec::new();
        let mut locs: HashMap<String, TensorLoc> = HashMap::new();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut i64_consts: HashMap<String, &TensorData> = HashMap::new();

        let mut init_names: Vec<&String> = model.initializers.keys().collect();
        init_names.sort_unstable();
        for name in init_names {
            let tensor = &model.initializers[name];
            shapes.insert(name.clone(), tensor.dims.clone());
            match tensor.dtype {
                DTYPE_FLOAT => {
                    // 16-float (64-byte) align each constant tensor for deterministic, cache-line-aligned
                    // NEON/AMX loads across instances.
                    let rem = consts.len() % 16;
                    if rem != 0 {
                        consts.resize(consts.len() + (16 - rem), 0.0);
                    }
                    let off = consts.len();
                    consts.extend_from_slice(&tensor.f32_data);
                    locs.insert(
                        name.clone(),
                        TensorLoc::Const {
                            off,
                            len: tensor.f32_data.len(),
                        },
                    );
                }
                DTYPE_INT64 => {
                    i64_consts.insert(name.clone(), tensor);
                }
                other => bail!("Unsupported initializer dtype {other} for {name}"),
            }
        }

        struct CompileCtx<'a> {
            locs: HashMap<String, TensorLoc>,
            shapes: HashMap<String, Vec<usize>>,
            i64_consts: HashMap<String, &'a TensorData>,
            arena_len: usize,
        }
        impl<'a> CompileCtx<'a> {
            fn alloc_dyn(&mut self, name: String, shape: Vec<usize>) -> OutSlot {
                let len: usize = shape.iter().product();
                let off = self.arena_len;
                self.arena_len += len;
                self.locs.insert(name.clone(), TensorLoc::Dyn { off, len });
                self.shapes.insert(name, shape);
                OutSlot { off, len }
            }
            fn get_loc(&self, node: &crate::onnx::OnnxNode, idx: usize) -> Result<TensorLoc> {
                let name = node
                    .inputs
                    .get(idx)
                    .with_context(|| format!("Node {} missing input {idx}", node.name))?;
                self.locs
                    .get(name)
                    .copied()
                    .with_context(|| format!("Node {} unknown f32 tensor {name}", node.name))
            }
            fn get_shape(&self, node: &crate::onnx::OnnxNode, idx: usize) -> Result<&[usize]> {
                let name = node
                    .inputs
                    .get(idx)
                    .with_context(|| format!("Node {} missing input {idx}", node.name))?;
                self.shapes
                    .get(name)
                    .map(Vec::as_slice)
                    .with_context(|| format!("Node {} unknown tensor shape {name}", node.name))
            }
            fn get_i64(&self, node: &crate::onnx::OnnxNode, idx: usize) -> Result<&[i64]> {
                let name = node
                    .inputs
                    .get(idx)
                    .with_context(|| format!("Node {} missing i64 input {idx}", node.name))?;
                self.i64_consts
                    .get(name)
                    .map(|t| t.i64_data.as_slice())
                    .with_context(|| format!("Node {} expected i64 const {name}", node.name))
            }
        }

        let mut ctx = CompileCtx {
            locs,
            shapes,
            i64_consts,
            arena_len: 0,
        };

        let spec_in = ctx.alloc_dyn("spec".to_owned(), vec![1, 1, spec_len / 2, 2]);
        let state_in = ctx.alloc_dyn("state_in".to_owned(), vec![state_len]);

        let mut ops = Vec::with_capacity(model.nodes.len());
        let mut max_im2col = 0usize;
        let mut max_gru_xw = 0usize;
        let mut max_gru_h = 0usize;

        for node in &model.nodes {
            match node.op_type.as_str() {
                "Reshape" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let target = ctx.get_i64(node, 1)?;
                    let allowzero = node.attr_int("allowzero", 0) != 0;
                    let out_shape = infer_reshape(&in_shape, target, allowzero)?;
                    ctx.locs.insert(node.outputs[0].clone(), src);
                    ctx.shapes.insert(node.outputs[0].clone(), out_shape);
                }
                "Unsqueeze" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axes = ctx.get_i64(node, 1)?;
                    let out_rank = in_shape.len() + axes.len();
                    let mut norm_axes: Vec<usize> = axes
                        .iter()
                        .map(|&a| normalize_axis(a, out_rank))
                        .collect::<Result<_>>()?;
                    norm_axes.sort_unstable();
                    let mut out_shape = Vec::with_capacity(out_rank);
                    let mut in_idx = 0;
                    for ax in 0..out_rank {
                        if norm_axes.contains(&ax) {
                            out_shape.push(1);
                        } else {
                            out_shape.push(in_shape[in_idx]);
                            in_idx += 1;
                        }
                    }
                    ctx.locs.insert(node.outputs[0].clone(), src);
                    ctx.shapes.insert(node.outputs[0].clone(), out_shape);
                }
                "Squeeze" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axes = ctx.get_i64(node, 1)?;
                    let norm_axes: Vec<usize> = axes
                        .iter()
                        .map(|&a| normalize_axis(a, in_shape.len()))
                        .collect::<Result<_>>()?;
                    let mut out_shape = Vec::new();
                    for (ax, &d) in in_shape.iter().enumerate() {
                        if !norm_axes.contains(&ax) {
                            out_shape.push(d);
                        }
                    }
                    ctx.locs.insert(node.outputs[0].clone(), src);
                    ctx.shapes.insert(node.outputs[0].clone(), out_shape);
                }
                "Flatten" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?;
                    let axis = normalize_axis(node.attr_int("axis", 1), in_shape.len())?;
                    let d0: usize = in_shape[..axis].iter().product();
                    let d1: usize = in_shape[axis..].iter().product();
                    ctx.locs.insert(node.outputs[0].clone(), src);
                    ctx.shapes.insert(node.outputs[0].clone(), vec![d0, d1]);
                }
                "Relu" | "Sigmoid" | "Tanh" | "Sqrt" | "Log" => {
                    let src = ctx.get_loc(node, 0)?;
                    let out_shape = ctx.get_shape(node, 0)?.to_vec();
                    let kind = match node.op_type.as_str() {
                        "Relu" => UnaryKind::Relu,
                        "Sigmoid" => UnaryKind::Sigmoid,
                        "Tanh" => UnaryKind::Tanh,
                        "Sqrt" => UnaryKind::Sqrt,
                        "Log" => UnaryKind::Log,
                        _ => unreachable!(),
                    };
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::Unary { kind, src, dst });
                }
                "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
                    let a = ctx.get_loc(node, 0)?;
                    let b = ctx.get_loc(node, 1)?;
                    let sa = ctx.get_shape(node, 0)?.to_vec();
                    let sb = ctx.get_shape(node, 1)?.to_vec();
                    let (out_shape, mode) = plan_broadcast(&sa, &sb)?;
                    let kind = match node.op_type.as_str() {
                        "Add" => BinaryKind::Add,
                        "Sub" => BinaryKind::Sub,
                        "Mul" => BinaryKind::Mul,
                        "Div" => BinaryKind::Div,
                        "Pow" => BinaryKind::Pow,
                        _ => unreachable!(),
                    };
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::Binary {
                        kind,
                        a,
                        b,
                        mode,
                        dst,
                    });
                }
                "Transpose" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let perm: Vec<usize> = match node.attr_ints("perm") {
                        Some(p) => p.iter().map(|&x| x as usize).collect(),
                        None => (0..in_shape.len()).rev().collect(),
                    };
                    let out_shape: Vec<usize> = perm.iter().map(|&p| in_shape[p]).collect();
                    let (simp_in, simp_perm) = simplify_transpose(&in_shape, &perm);
                    if simp_perm.len() <= 1 || simp_perm.iter().enumerate().all(|(i, &p)| i == p) {
                        // Zero-copy identity transpose (only reorders unit dims).
                        ctx.locs.insert(node.outputs[0].clone(), src);
                        ctx.shapes.insert(node.outputs[0].clone(), out_shape);
                    } else {
                        let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                        ops.push(Op::Transpose {
                            src,
                            in_shape: simp_in,
                            perm: simp_perm,
                            dst,
                        });
                    }
                }
                "Slice" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let starts_raw = ctx.get_i64(node, 1)?.to_vec();
                    let ends_raw = ctx.get_i64(node, 2)?.to_vec();
                    let axes_raw: Vec<i64> = if node.inputs.len() > 3 && !node.inputs[3].is_empty()
                    {
                        ctx.get_i64(node, 3)?.to_vec()
                    } else {
                        (0..starts_raw.len() as i64).collect()
                    };
                    let steps_raw: Vec<i64> = if node.inputs.len() > 4 && !node.inputs[4].is_empty()
                    {
                        ctx.get_i64(node, 4)?.to_vec()
                    } else {
                        vec![1; starts_raw.len()]
                    };

                    let rank = in_shape.len();
                    let mut starts = vec![0usize; rank];
                    let mut steps = vec![1usize; rank];
                    let mut out_shape = in_shape.clone();

                    for i in 0..axes_raw.len() {
                        let ax = normalize_axis(axes_raw[i], rank)?;
                        let dim = in_shape[ax] as i64;
                        let step = steps_raw[i];
                        ensure!(step > 0, "Slice negative step not supported");
                        let mut s = starts_raw[i];
                        let mut e = ends_raw[i];
                        if s < 0 {
                            s += dim;
                        }
                        if e < 0 {
                            e += dim;
                        }
                        s = s.clamp(0, dim);
                        e = e.clamp(0, dim);
                        let len = if e > s {
                            ((e - s + step - 1) / step) as usize
                        } else {
                            0
                        };
                        starts[ax] = s as usize;
                        steps[ax] = step as usize;
                        out_shape[ax] = len;
                    }

                    let in_strides = compute_strides(&in_shape);
                    let out_len: usize = out_shape.iter().product();
                    // Check if the slice is a single contiguous subslice of `src` -> zero-copy alias!
                    let all_step_1 = (0..rank).all(|ax| steps[ax] == 1 || out_shape[ax] <= 1);
                    let first_sliced = (0..rank).find(|&ax| out_shape[ax] != in_shape[ax]);
                    let is_contiguous = all_step_1
                        && match first_sliced {
                            None => true,
                            Some(k) => {
                                (0..k).all(|ax| out_shape[ax] == 1)
                                    && (k + 1..rank)
                                        .all(|ax| starts[ax] == 0 && out_shape[ax] == in_shape[ax])
                            }
                        };
                    if is_contiguous {
                        let elem_off: usize = (0..rank).map(|ax| starts[ax] * in_strides[ax]).sum();
                        let aliased = match src {
                            TensorLoc::Const { off, .. } => TensorLoc::Const {
                                off: off + elem_off,
                                len: out_len,
                            },
                            TensorLoc::Dyn { off, .. } => TensorLoc::Dyn {
                                off: off + elem_off,
                                len: out_len,
                            },
                        };
                        ctx.locs.insert(node.outputs[0].clone(), aliased);
                        ctx.shapes.insert(node.outputs[0].clone(), out_shape);
                    } else {
                        // Collapse trailing full step-1 dims into a single contiguous chunk copy.
                        let mut trim_rank = rank;
                        let mut contig_inner = 1usize;
                        while trim_rank > 1
                            && starts[trim_rank - 1] == 0
                            && steps[trim_rank - 1] == 1
                            && out_shape[trim_rank - 1] == in_shape[trim_rank - 1]
                        {
                            contig_inner *= out_shape[trim_rank - 1];
                            trim_rank -= 1;
                        }
                        let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape.clone());
                        ops.push(Op::Slice {
                            src,
                            in_strides: in_strides[..trim_rank].to_vec(),
                            starts: starts[..trim_rank].to_vec(),
                            steps: steps[..trim_rank].to_vec(),
                            out_shape: out_shape[..trim_rank].to_vec(),
                            contig_inner,
                            dst,
                        });
                    }
                }
                "Split" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axis = normalize_axis(node.attr_int("axis", 0), in_shape.len())?;
                    let splits: Vec<usize> =
                        ctx.get_i64(node, 1)?.iter().map(|&x| x as usize).collect();
                    let outer: usize = in_shape[..axis].iter().product();
                    let in_axis = in_shape[axis];
                    let inner: usize = in_shape[axis + 1..].iter().product();
                    let mut dsts = Vec::with_capacity(splits.len());
                    for (i, &sp) in splits.iter().enumerate() {
                        let mut os = in_shape.clone();
                        os[axis] = sp;
                        dsts.push(ctx.alloc_dyn(node.outputs[i].clone(), os));
                    }
                    ops.push(Op::Split {
                        src,
                        outer,
                        in_axis,
                        inner,
                        splits,
                        dsts,
                    });
                }
                "Concat" => {
                    let first_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axis = normalize_axis(node.attr_int("axis", 0), first_shape.len())?;
                    let outer: usize = first_shape[..axis].iter().product();
                    let inner: usize = first_shape[axis + 1..].iter().product();
                    let mut total_axis = 0usize;
                    let mut srcs = Vec::with_capacity(node.inputs.len());
                    for i in 0..node.inputs.len() {
                        let loc = ctx.get_loc(node, i)?;
                        let sh = ctx.get_shape(node, i)?;
                        total_axis += sh[axis];
                        srcs.push((loc, sh[axis]));
                    }
                    let mut out_shape = first_shape;
                    out_shape[axis] = total_axis;
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::Concat {
                        srcs,
                        outer,
                        inner,
                        dst,
                    });
                }
                "Gather" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axis = normalize_axis(node.attr_int("axis", 0), in_shape.len())?;
                    let idx_data = ctx.get_i64(node, 1)?;
                    ensure!(idx_data.len() == 1, "Gather only supports scalar index");
                    let raw_idx = idx_data[0];
                    let index = if raw_idx < 0 {
                        (in_shape[axis] as i64 + raw_idx) as usize
                    } else {
                        raw_idx as usize
                    };
                    let outer: usize = in_shape[..axis].iter().product();
                    let axis_dim = in_shape[axis];
                    let inner: usize = in_shape[axis + 1..].iter().product();
                    let mut out_shape = Vec::with_capacity(in_shape.len() - 1);
                    for (ax, &d) in in_shape.iter().enumerate() {
                        if ax != axis {
                            out_shape.push(d);
                        }
                    }
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::Gather {
                        src,
                        outer,
                        axis_dim,
                        inner,
                        index,
                        dst,
                    });
                }
                "Pad" => {
                    let mode = node.attr_string("mode", "constant");
                    ensure!(mode == "reflect", "Unsupported Pad mode {mode}");
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let pads = ctx.get_i64(node, 1)?;
                    let rank = in_shape.len();
                    ensure!(pads.len() == 2 * rank);
                    let pads_begin: Vec<usize> = pads[..rank].iter().map(|&x| x as usize).collect();
                    let out_shape: Vec<usize> = (0..rank)
                        .map(|i| in_shape[i] + pads[i] as usize + pads[i + rank] as usize)
                        .collect();
                    let in_strides = compute_strides(&in_shape);
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape.clone());
                    ops.push(Op::PadReflect {
                        src,
                        in_shape,
                        in_strides,
                        pads_begin,
                        out_shape,
                        dst,
                    });
                }
                "ReduceSum" => {
                    let src = ctx.get_loc(node, 0)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axes = ctx.get_i64(node, 1)?;
                    let keepdims = node.attr_int("keepdims", 1) != 0;
                    let mut reduce_axes = vec![false; in_shape.len()];
                    for &a in axes {
                        let ax = normalize_axis(a, in_shape.len())?;
                        reduce_axes[ax] = true;
                    }
                    let mut out_shape = Vec::new();
                    for (ax, &d) in in_shape.iter().enumerate() {
                        if reduce_axes[ax] {
                            if keepdims {
                                out_shape.push(1);
                            }
                        } else {
                            out_shape.push(d);
                        }
                    }
                    let out_strides = compute_strides(&out_shape);
                    let mut in_to_out = vec![None; in_shape.len()];
                    let mut o_ax = 0;
                    for ax in 0..in_shape.len() {
                        if !reduce_axes[ax] {
                            in_to_out[ax] = Some(out_strides[o_ax]);
                            o_ax += 1;
                        }
                    }
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::ReduceSum {
                        src,
                        in_shape,
                        reduce_axes,
                        in_to_out,
                        dst,
                    });
                }
                "LayerNormalization" => {
                    let x = ctx.get_loc(node, 0)?;
                    let scale = ctx.get_loc(node, 1)?;
                    let bias = ctx.get_loc(node, 2)?;
                    let in_shape = ctx.get_shape(node, 0)?.to_vec();
                    let axis = normalize_axis(node.attr_int("axis", -1), in_shape.len())?;
                    let eps = node.attr_float("epsilon", 1e-5);
                    let outer: usize = in_shape[..axis].iter().product();
                    let inner: usize = in_shape[axis..].iter().product();
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), in_shape);
                    ops.push(Op::LayerNorm {
                        x,
                        scale,
                        bias,
                        outer,
                        inner,
                        eps,
                        dst,
                    });
                }
                "Gemm" => {
                    let a = ctx.get_loc(node, 0)?;
                    let b = ctx.get_loc(node, 1)?;
                    let sa = ctx.get_shape(node, 0)?;
                    let sb = ctx.get_shape(node, 1)?;
                    let trans_a = node.attr_int("transA", 0) != 0;
                    let trans_b = node.attr_int("transB", 0) != 0;
                    let alpha = node.attr_float("alpha", 1.0);
                    let beta = node.attr_float("beta", 1.0);
                    let (m, k) = if trans_a {
                        (sa[1], sa[0])
                    } else {
                        (sa[0], sa[1])
                    };
                    let n = if trans_b { sb[0] } else { sb[1] };
                    let c = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                        let cloc = ctx.get_loc(node, 2)?;
                        let clen: usize = ctx.get_shape(node, 2)?.iter().product();
                        Some((cloc, clen))
                    } else {
                        None
                    };
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), vec![m, n]);
                    ops.push(Op::Gemm {
                        a,
                        b,
                        c,
                        m,
                        n,
                        k,
                        alpha,
                        beta,
                        trans_a,
                        trans_b,
                        dst,
                    });
                }
                "MatMul" => {
                    let a = ctx.get_loc(node, 0)?;
                    let b = ctx.get_loc(node, 1)?;
                    let sa = ctx.get_shape(node, 0)?.to_vec();
                    let sb = ctx.get_shape(node, 1)?.to_vec();
                    ensure!(sa.len() >= 2 && sb.len() >= 2);
                    let m = sa[sa.len() - 2];
                    let k = sa[sa.len() - 1];
                    let n = sb[sb.len() - 1];
                    ensure!(sb[sb.len() - 2] == k, "MatMul inner dim mismatch");
                    let a_batch = &sa[..sa.len() - 2];
                    let b_batch = &sb[..sb.len() - 2];
                    let (batch_dims, a_batch_strides, b_batch_strides) =
                        plan_matmul_batch(a_batch, b_batch, m * k, k * n)?;
                    let mut out_shape = batch_dims.clone();
                    out_shape.push(m);
                    out_shape.push(n);
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::MatMul {
                        a,
                        b,
                        batch_dims,
                        a_batch_strides,
                        b_batch_strides,
                        m,
                        n,
                        k,
                        dst,
                    });
                }
                "Conv" => {
                    let x = ctx.get_loc(node, 0)?;
                    let w = ctx.get_loc(node, 1)?;
                    let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                        Some(ctx.get_loc(node, 2)?)
                    } else {
                        None
                    };
                    let sx = ctx.get_shape(node, 0)?;
                    let sw_sh = ctx.get_shape(node, 1)?;
                    let n = sx[0];
                    let c_in = sx[1];
                    let h_in = sx[2];
                    let w_in = sx[3];
                    let c_out = sw_sh[0];
                    let kh = sw_sh[2];
                    let kw = sw_sh[3];
                    let group = node.attr_int("group", 1) as usize;
                    let strides = node.attr_ints("strides").unwrap_or(&[1, 1]);
                    let pads = node.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]);
                    let sh = strides[0] as usize;
                    let sw = strides[1] as usize;
                    let pad_t = pads[0] as usize;
                    let pad_l = pads[1] as usize;
                    let pad_b = pads[2] as usize;
                    let pad_r = pads[3] as usize;
                    let h_out = (h_in + pad_t + pad_b - kh) / sh + 1;
                    let w_out = (w_in + pad_l + pad_r - kw) / sw + 1;
                    if !(group == c_in && group == c_out)
                        && !(group == 1
                            && kh == 1
                            && kw == 1
                            && sh == 1
                            && sw == 1
                            && pad_t == 0
                            && pad_l == 0)
                    {
                        let col_sz = (c_in / group) * kh * kw * h_out * w_out;
                        max_im2col = max_im2col.max(col_sz);
                    }
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), vec![n, c_out, h_out, w_out]);
                    ops.push(Op::Conv2d {
                        x,
                        w,
                        bias,
                        n,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        h_out,
                        w_out,
                        kh,
                        kw,
                        sh,
                        sw,
                        pad_t,
                        pad_l,
                        group,
                        dst,
                    });
                }
                "GRU" => {
                    let x = ctx.get_loc(node, 0)?;
                    let w = ctx.get_loc(node, 1)?;
                    let r = ctx.get_loc(node, 2)?;
                    let b = ctx.get_loc(node, 3)?;
                    let init_h = ctx.get_loc(node, 5)?;
                    let sx = ctx.get_shape(node, 0)?;
                    let seq_len = sx[0];
                    let batch = sx[1];
                    let input_size = sx[2];
                    let hidden_size = node.attr_int("hidden_size", 0) as usize;
                    let dir = node.attr_string("direction", "forward");
                    ensure!(dir == "bidirectional", "Unsupported GRU direction {dir}");
                    let linear_before_reset = node.attr_int("linear_before_reset", 0) != 0;
                    max_gru_xw = max_gru_xw.max(seq_len * batch * 2 * 3 * hidden_size);
                    max_gru_h = max_gru_h.max(hidden_size);
                    let r_packed = if linear_before_reset
                        && (3 * hidden_size).is_multiple_of(32)
                        && let TensorLoc::Const { off, len } = r
                    {
                        let h3 = 3 * hidden_size;
                        let dir_sz = h3 * hidden_size;
                        let r_slice = &consts[off..off + len];
                        let p0 = pack_gru_r_tiles(&r_slice[..dir_sz], hidden_size);
                        let p1 = pack_gru_r_tiles(&r_slice[dir_sz..2 * dir_sz], hidden_size);
                        let p_off = consts.len();
                        consts.extend_from_slice(&p0);
                        consts.extend_from_slice(&p1);
                        Some(TensorLoc::Const {
                            off: p_off,
                            len: 2 * dir_sz,
                        })
                    } else {
                        None
                    };
                    let dst_y = ctx.alloc_dyn(
                        node.outputs[0].clone(),
                        vec![seq_len, 2, batch, hidden_size],
                    );
                    let dst_yh =
                        ctx.alloc_dyn(node.outputs[1].clone(), vec![2, batch, hidden_size]);
                    ops.push(Op::GruBidirectional {
                        x,
                        w,
                        r,
                        r_packed,
                        b,
                        init_h,
                        seq_len,
                        batch,
                        input_size,
                        hidden_size,
                        linear_before_reset,
                        dst_y,
                        dst_yh,
                    });
                }
                other => bail!("Unsupported ONNX op {other} in node {}", node.name),
            }
        }

        let spec_out = *ctx
            .locs
            .get("spec_e")
            .context("Compiled graph missing spec_e output")?;
        let state_out = *ctx
            .locs
            .get("state_out")
            .context("Compiled graph missing state_out output")?;

        Ok(Self {
            consts,
            ops,
            arena_len: ctx.arena_len,
            max_im2col,
            max_gru_xw,
            max_gru_h,
            spec_in,
            state_in,
            spec_out,
            state_out,
        })
    }

    pub fn new_workspace(&self) -> Workspace {
        Workspace {
            arena: vec![0.0; self.arena_len],
            im2col: vec![0.0; self.max_im2col],
            gru_xw: vec![0.0; self.max_gru_xw],
            gru_hr: vec![0.0; 3 * self.max_gru_h],
            gru_h: vec![0.0; self.max_gru_h],
        }
    }

    /// Execute one STFT frame with zero heap allocations.
    pub fn run_frame(
        &self,
        ws: &mut Workspace,
        spec: &[f32],
        state_in: &[f32],
        spec_out: &mut [f32],
        state_out: &mut [f32],
    ) {
        debug_assert_eq!(spec.len(), self.spec_in.len);
        debug_assert_eq!(state_in.len(), self.state_in.len);
        ws.arena[self.spec_in.off..self.spec_in.off + self.spec_in.len].copy_from_slice(spec);
        ws.arena[self.state_in.off..self.state_in.off + self.state_in.len]
            .copy_from_slice(state_in);

        for op in &self.ops {
            self.run_op(op, ws);
        }

        spec_out.copy_from_slice(self.spec_out.slice(&self.consts, &ws.arena));
        state_out.copy_from_slice(self.state_out.slice(&self.consts, &ws.arena));
    }

    pub fn profile_frame(
        &self,
        ws: &mut Workspace,
        spec: &[f32],
        state_in: &[f32],
        iters: usize,
    ) -> Vec<(&'static str, f64, usize)> {
        ws.arena[self.spec_in.off..self.spec_in.off + self.spec_in.len].copy_from_slice(spec);
        ws.arena[self.state_in.off..self.state_in.off + self.state_in.len]
            .copy_from_slice(state_in);
        let mut by_kind: std::collections::BTreeMap<&'static str, (f64, usize)> =
            std::collections::BTreeMap::new();
        for _ in 0..iters {
            for op in &self.ops {
                let tag = match op {
                    Op::Unary { .. } => "Unary",
                    Op::Binary { .. } => "Binary",
                    Op::Transpose { .. } => "Transpose",
                    Op::Slice { .. } => "Slice",
                    Op::Split { .. } => "Split",
                    Op::Concat { .. } => "Concat",
                    Op::Gather { .. } => "Gather",
                    Op::PadReflect { .. } => "PadReflect",
                    Op::ReduceSum { .. } => "ReduceSum",
                    Op::LayerNorm { .. } => "LayerNorm",
                    Op::Gemm { .. } => "Gemm",
                    Op::MatMul { .. } => "MatMul",
                    Op::Conv2d { .. } => "Conv2d",
                    Op::GruBidirectional { .. } => "GruBidirectional",
                };
                let t0 = std::time::Instant::now();
                self.run_op(op, ws);
                let us = t0.elapsed().as_secs_f64() * 1e6;
                let e = by_kind.entry(tag).or_insert((0.0, 0));
                e.0 += us;
                e.1 += 1;
            }
        }
        let mut out: Vec<_> = by_kind
            .into_iter()
            .map(|(k, (us, cnt))| (k, us / iters as f64, cnt / iters))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    #[inline(always)]
    fn run_op(&self, op: &Op, ws: &mut Workspace) {
        let consts = &self.consts;
        match op {
            Op::Unary { kind, src, dst } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let s = src.slice(consts, read);
                let d = &mut write[..dst.len];
                match kind {
                    UnaryKind::Relu => {
                        for (o, &x) in d.iter_mut().zip(s.iter()) {
                            *o = x.max(0.0);
                        }
                    }
                    UnaryKind::Sigmoid => {
                        sigmoid_slice(s, d);
                    }
                    UnaryKind::Tanh => {
                        tanh_slice(s, d);
                    }
                    UnaryKind::Sqrt => {
                        for (o, &x) in d.iter_mut().zip(s.iter()) {
                            *o = x.sqrt();
                        }
                    }
                    UnaryKind::Log => {
                        vlogf(s, d);
                    }
                }
            }
            Op::Binary {
                kind,
                a,
                b,
                mode,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let sa = a.slice(consts, read);
                let sb = b.slice(consts, read);
                let d = &mut write[..dst.len];
                eval_binary(*kind, sa, sb, mode, d);
            }
            Op::Transpose {
                src,
                in_shape,
                perm,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_transpose(
                    src.slice(consts, read),
                    in_shape,
                    perm,
                    &mut write[..dst.len],
                );
            }
            Op::Slice {
                src,
                in_strides,
                starts,
                steps,
                out_shape,
                contig_inner,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_slice(
                    src.slice(consts, read),
                    in_strides,
                    starts,
                    steps,
                    out_shape,
                    *contig_inner,
                    &mut write[..dst.len],
                );
            }
            Op::Split {
                src,
                outer,
                in_axis,
                inner,
                splits,
                dsts,
            } => {
                let base = dsts[0].off;
                let (read, write) = ws.arena.split_at_mut(base);
                let s = src.slice(consts, read);
                let mut ax_off = 0usize;
                for (sp_idx, &sp) in splits.iter().enumerate() {
                    let d_off = dsts[sp_idx].off - base;
                    let d = &mut write[d_off..d_off + dsts[sp_idx].len];
                    let chunk = sp * inner;
                    for o in 0..*outer {
                        let src_start = (o * in_axis + ax_off) * inner;
                        let dst_start = o * chunk;
                        d[dst_start..dst_start + chunk]
                            .copy_from_slice(&s[src_start..src_start + chunk]);
                    }
                    ax_off += sp;
                }
            }
            Op::Concat {
                srcs,
                outer,
                inner,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let d = &mut write[..dst.len];
                let total_inner: usize = srcs.iter().map(|(_, ax)| ax * inner).sum();
                let mut dst_ax_off = 0usize;
                for &(loc, ax_len) in srcs {
                    let s = loc.slice(consts, read);
                    let chunk = ax_len * inner;
                    for o in 0..*outer {
                        let src_start = o * chunk;
                        let dst_start = o * total_inner + dst_ax_off;
                        d[dst_start..dst_start + chunk]
                            .copy_from_slice(&s[src_start..src_start + chunk]);
                    }
                    dst_ax_off += chunk;
                }
            }
            Op::Gather {
                src,
                outer,
                axis_dim,
                inner,
                index,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let s = src.slice(consts, read);
                let d = &mut write[..dst.len];
                for o in 0..*outer {
                    let src_start = (o * axis_dim + index) * inner;
                    let dst_start = o * inner;
                    d[dst_start..dst_start + inner]
                        .copy_from_slice(&s[src_start..src_start + inner]);
                }
            }
            Op::PadReflect {
                src,
                in_shape,
                in_strides,
                pads_begin,
                out_shape,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_pad_reflect(
                    src.slice(consts, read),
                    in_shape,
                    in_strides,
                    pads_begin,
                    out_shape,
                    &mut write[..dst.len],
                );
            }
            Op::ReduceSum {
                src,
                in_shape,
                reduce_axes,
                in_to_out,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_reduce_sum(
                    src.slice(consts, read),
                    in_shape,
                    reduce_axes,
                    in_to_out,
                    &mut write[..dst.len],
                );
            }
            Op::LayerNorm {
                x,
                scale,
                bias,
                outer,
                inner,
                eps,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let sx = x.slice(consts, read);
                let sc = scale.slice(consts, read);
                let sb = bias.slice(consts, read);
                let d = &mut write[..dst.len];
                let inner = *inner;
                let inv_n = 1.0 / (inner as f32);
                for o in 0..*outer {
                    let row = &sx[o * inner..(o + 1) * inner];
                    let out_row = &mut d[o * inner..(o + 1) * inner];
                    // 4-way unrolled sum for NEON auto-vectorization.
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    let mut i = 0;
                    while i + 4 <= inner {
                        s0 += row[i];
                        s1 += row[i + 1];
                        s2 += row[i + 2];
                        s3 += row[i + 3];
                        i += 4;
                    }
                    let mut sum = (s0 + s1) + (s2 + s3);
                    while i < inner {
                        sum += row[i];
                        i += 1;
                    }
                    let mean = sum * inv_n;

                    let mut v0 = 0.0f32;
                    let mut v1 = 0.0f32;
                    let mut v2 = 0.0f32;
                    let mut v3 = 0.0f32;
                    let mut i = 0;
                    while i + 4 <= inner {
                        let d0 = row[i] - mean;
                        let d1 = row[i + 1] - mean;
                        let d2 = row[i + 2] - mean;
                        let d3 = row[i + 3] - mean;
                        v0 += d0 * d0;
                        v1 += d1 * d1;
                        v2 += d2 * d2;
                        v3 += d3 * d3;
                        i += 4;
                    }
                    let mut vsum = (v0 + v1) + (v2 + v3);
                    while i < inner {
                        let df = row[i] - mean;
                        vsum += df * df;
                        i += 1;
                    }
                    let inv_std = 1.0 / (vsum * inv_n + *eps).sqrt();
                    for i in 0..inner {
                        out_row[i] = (row[i] - mean) * inv_std * sc[i] + sb[i];
                    }
                }
            }
            Op::Gemm {
                a,
                b,
                c,
                m,
                n,
                k,
                alpha,
                beta,
                trans_a,
                trans_b,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let sa = a.slice(consts, read);
                let sb = b.slice(consts, read);
                let d = &mut write[..dst.len];
                let eff_beta = if let Some((cloc, clen)) = c {
                    let sc = cloc.slice(consts, read);
                    if *clen == *n {
                        for row in 0..*m {
                            d[row * n..(row + 1) * n].copy_from_slice(sc);
                        }
                    } else if *clen == 1 {
                        d.fill(sc[0]);
                    } else {
                        d.copy_from_slice(sc);
                    }
                    *beta
                } else {
                    0.0
                };
                let lda = if *trans_a { *m } else { *k };
                let ldb = if *trans_b { *k } else { *n };
                sgemm(
                    *trans_a, *trans_b, *m, *n, *k, *alpha, sa, lda, sb, ldb, eff_beta, d, *n,
                );
            }
            Op::MatMul {
                a,
                b,
                batch_dims,
                a_batch_strides,
                b_batch_strides,
                m,
                n,
                k,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let sa = a.slice(consts, read);
                let sb = b.slice(consts, read);
                let d = &mut write[..dst.len];
                let total_batches: usize = batch_dims.iter().product();
                let out_stride = m * n;
                for bi in 0..total_batches {
                    let (mut rem, mut a_off, mut b_off) = (bi, 0usize, 0usize);
                    for ax in (0..batch_dims.len()).rev() {
                        let coord = rem % batch_dims[ax];
                        rem /= batch_dims[ax];
                        a_off += coord * a_batch_strides[ax];
                        b_off += coord * b_batch_strides[ax];
                    }
                    sgemm(
                        false,
                        false,
                        *m,
                        *n,
                        *k,
                        1.0,
                        &sa[a_off..],
                        *k,
                        &sb[b_off..],
                        *n,
                        0.0,
                        &mut d[bi * out_stride..(bi + 1) * out_stride],
                        *n,
                    );
                }
            }
            Op::Conv2d {
                x,
                w,
                bias,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                h_out,
                w_out,
                kh,
                kw,
                sh,
                sw,
                pad_t,
                pad_l,
                group,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                let sx = x.slice(consts, read);
                let sw_slice = w.slice(consts, read);
                let sb = bias.map(|loc| loc.slice(consts, read));
                let d = &mut write[..dst.len];
                eval_conv2d(
                    sx,
                    sw_slice,
                    sb,
                    *n,
                    *c_in,
                    *h_in,
                    *w_in,
                    *c_out,
                    *h_out,
                    *w_out,
                    *kh,
                    *kw,
                    *sh,
                    *sw,
                    *pad_t,
                    *pad_l,
                    *group,
                    &mut ws.im2col,
                    d,
                );
            }
            Op::GruBidirectional {
                x,
                w,
                r,
                r_packed,
                b,
                init_h,
                seq_len,
                batch,
                input_size,
                hidden_size,
                linear_before_reset,
                dst_y,
                dst_yh,
            } => {
                let base = dst_y.off;
                let (read, write) = ws.arena.split_at_mut(base);
                let sx = x.slice(consts, read);
                let sw = w.slice(consts, read);
                let sr = r.slice(consts, read);
                let sr_packed = r_packed.map(|loc| loc.slice(consts, read));
                let sb = b.slice(consts, read);
                let sh0 = init_h.slice(consts, read);
                let (dy, rest) = write.split_at_mut(dst_y.len);
                let dyh = &mut rest[dst_yh.off - (base + dst_y.len)..][..dst_yh.len];
                eval_gru_bidirectional(
                    sx,
                    sw,
                    sr,
                    sr_packed,
                    sb,
                    sh0,
                    *seq_len,
                    *batch,
                    *input_size,
                    *hidden_size,
                    *linear_before_reset,
                    &mut ws.gru_xw,
                    &mut ws.gru_hr,
                    &mut ws.gru_h,
                    dy,
                    dyh,
                );
            }
        }
    }
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let a = if axis < 0 { axis + rank as i64 } else { axis };
    ensure!(
        a >= 0 && (a as usize) < rank,
        "Axis {axis} out of range for rank {rank}"
    );
    Ok(a as usize)
}

fn infer_reshape(in_shape: &[usize], target: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let total: usize = in_shape.iter().product();
    let mut out = Vec::with_capacity(target.len());
    let mut neg_idx = None;
    let mut known = 1usize;
    for (i, &t) in target.iter().enumerate() {
        if t == -1 {
            ensure!(neg_idx.is_none(), "Multiple -1 dims in Reshape");
            neg_idx = Some(i);
            out.push(0);
        } else if t == 0 && !allowzero {
            let d = in_shape[i];
            out.push(d);
            known *= d;
        } else {
            let d = t as usize;
            out.push(d);
            known *= d;
        }
    }
    if let Some(i) = neg_idx {
        ensure!(known > 0 && total.is_multiple_of(known));
        out[i] = total / known;
    }
    Ok(out)
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Squeeze unit dimensions and merge adjacent dimensions that remain adjacent in `perm`.
fn simplify_transpose(in_shape: &[usize], perm: &[usize]) -> (Vec<usize>, Vec<usize>) {
    // 1. Remove unit dimensions.
    let mut non_unit_in = Vec::with_capacity(in_shape.len());
    let mut old_to_new = vec![usize::MAX; in_shape.len()];
    for (ax, &d) in in_shape.iter().enumerate() {
        if d > 1 {
            old_to_new[ax] = non_unit_in.len();
            non_unit_in.push(d);
        }
    }
    let mut non_unit_perm = Vec::with_capacity(non_unit_in.len());
    for &p in perm {
        let mapped = old_to_new[p];
        if mapped != usize::MAX {
            non_unit_perm.push(mapped);
        }
    }
    if non_unit_perm.len() <= 1 {
        return (non_unit_in, non_unit_perm);
    }

    // 2. Merge runs of consecutive input axes that appear consecutively in `non_unit_perm`.
    // Find which input axes can be merged with their immediate successor (ax + 1).
    let n = non_unit_in.len();
    let mut inv_perm = vec![0usize; n];
    for (out_ax, &in_ax) in non_unit_perm.iter().enumerate() {
        inv_perm[in_ax] = out_ax;
    }
    let mut merged_in = Vec::with_capacity(n);
    let mut group_of = vec![0usize; n];
    let mut g = 0usize;
    let mut i = 0;
    while i < n {
        let mut size = non_unit_in[i];
        group_of[i] = g;
        while i + 1 < n && inv_perm[i + 1] == inv_perm[i] + 1 {
            i += 1;
            size *= non_unit_in[i];
            group_of[i] = g;
        }
        merged_in.push(size);
        g += 1;
        i += 1;
    }
    let mut merged_perm = Vec::with_capacity(merged_in.len());
    for &in_ax in &non_unit_perm {
        let grp = group_of[in_ax];
        if merged_perm.last().copied() != Some(grp) {
            merged_perm.push(grp);
        }
    }
    (merged_in, merged_perm)
}

fn plan_broadcast(sa: &[usize], sb: &[usize]) -> Result<(Vec<usize>, BinaryMode)> {
    let rank = sa.len().max(sb.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i < rank - sa.len() {
            1
        } else {
            sa[i - (rank - sa.len())]
        };
        let db = if i < rank - sb.len() {
            1
        } else {
            sb[i - (rank - sb.len())]
        };
        ensure!(
            da == db || da == 1 || db == 1,
            "Incompatible broadcast shapes {sa:?} and {sb:?}"
        );
        out[i] = da.max(db);
    }

    let len_a: usize = sa.iter().product();
    let len_b: usize = sb.iter().product();
    let len_out: usize = out.iter().product();

    let mode = if sa == sb {
        BinaryMode::SameShape
    } else if len_b == 1 {
        BinaryMode::ScalarRhs
    } else if len_a == 1 {
        BinaryMode::ScalarLhs
    } else if len_a == len_out
        && len_b > 1
        && !out.is_empty()
        && len_b == *out.last().unwrap()
        && sb.last().copied() == out.last().copied()
    {
        BinaryMode::LastDimRhs {
            inner: *out.last().unwrap(),
        }
    } else if len_b == len_out
        && len_a > 1
        && !out.is_empty()
        && len_a == *out.last().unwrap()
        && sa.last().copied() == out.last().copied()
    {
        BinaryMode::LastDimLhs {
            inner: *out.last().unwrap(),
        }
    } else {
        // Check if `a` is full (`len_a == len_out`) and `b` has a single non-unit dim
        // (e.g. `[1, C, 1, 1]` broadcast onto `[1, C, H, W]`).
        let mut mid_broadcast = None;
        if len_a == len_out {
            let mut non_unit_ax = None;
            let mut single = true;
            for i in 0..rank {
                let db = if i < rank - sb.len() {
                    1
                } else {
                    sb[i - (rank - sb.len())]
                };
                if db > 1 {
                    if non_unit_ax.is_some() {
                        single = false;
                        break;
                    }
                    non_unit_ax = Some(i);
                }
            }
            if single && let Some(ax) = non_unit_ax {
                let outer: usize = out[..ax].iter().product();
                let mid = out[ax];
                let inner: usize = out[ax + 1..].iter().product();
                if inner > 1 {
                    mid_broadcast = Some(BinaryMode::MidBroadcast { outer, mid, inner });
                }
            }
        }
        if let Some(mb) = mid_broadcast {
            mb
        } else {
            let raw_a = compute_strides(sa);
            let raw_b = compute_strides(sb);
            let mut a_strides = vec![0usize; rank];
            let mut b_strides = vec![0usize; rank];
            for i in 0..rank {
                if i >= rank - sa.len() {
                    let ai = i - (rank - sa.len());
                    a_strides[i] = if sa[ai] == 1 { 0 } else { raw_a[ai] };
                }
                if i >= rank - sb.len() {
                    let bi = i - (rank - sb.len());
                    b_strides[i] = if sb[bi] == 1 { 0 } else { raw_b[bi] };
                }
            }
            BinaryMode::General {
                dims: out.clone(),
                a_strides,
                b_strides,
            }
        }
    };
    Ok((out, mode))
}

fn plan_matmul_batch(
    sa: &[usize],
    sb: &[usize],
    a_mat: usize,
    b_mat: usize,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let rank = sa.len().max(sb.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i < rank - sa.len() {
            1
        } else {
            sa[i - (rank - sa.len())]
        };
        let db = if i < rank - sb.len() {
            1
        } else {
            sb[i - (rank - sb.len())]
        };
        ensure!(da == db || da == 1 || db == 1);
        out[i] = da.max(db);
    }
    let raw_a = compute_strides(sa);
    let raw_b = compute_strides(sb);
    let mut a_strides = vec![0usize; rank];
    let mut b_strides = vec![0usize; rank];
    for i in 0..rank {
        if i >= rank - sa.len() {
            let ai = i - (rank - sa.len());
            a_strides[i] = if sa[ai] == 1 { 0 } else { raw_a[ai] * a_mat };
        }
        if i >= rank - sb.len() {
            let bi = i - (rank - sb.len());
            b_strides[i] = if sb[bi] == 1 { 0 } else { raw_b[bi] * b_mat };
        }
    }
    Ok((out, a_strides, b_strides))
}

#[inline]
fn apply_bin(kind: BinaryKind, a: f32, b: f32) -> f32 {
    match kind {
        BinaryKind::Add => a + b,
        BinaryKind::Sub => a - b,
        BinaryKind::Mul => a * b,
        BinaryKind::Div => a / b,
        BinaryKind::Pow => a.powf(b),
    }
}

#[inline]
fn eval_binary_scalar_rhs(kind: BinaryKind, a: &[f32], y: f32, dst: &mut [f32]) {
    match kind {
        BinaryKind::Add => {
            for (o, &x) in dst.iter_mut().zip(a.iter()) {
                *o = x + y;
            }
        }
        BinaryKind::Sub => {
            for (o, &x) in dst.iter_mut().zip(a.iter()) {
                *o = x - y;
            }
        }
        BinaryKind::Mul => {
            for (o, &x) in dst.iter_mut().zip(a.iter()) {
                *o = x * y;
            }
        }
        BinaryKind::Div => {
            let inv = 1.0 / y;
            for (o, &x) in dst.iter_mut().zip(a.iter()) {
                *o = x * inv;
            }
        }
        BinaryKind::Pow => {
            if y == 2.0 {
                for (o, &x) in dst.iter_mut().zip(a.iter()) {
                    *o = x * x;
                }
            } else if y == 0.5 {
                for (o, &x) in dst.iter_mut().zip(a.iter()) {
                    *o = x.sqrt();
                }
            } else if y == -1.0 {
                for (o, &x) in dst.iter_mut().zip(a.iter()) {
                    *o = 1.0 / x;
                }
            } else if y == 1.0 {
                dst.copy_from_slice(a);
            } else {
                for (o, &x) in dst.iter_mut().zip(a.iter()) {
                    *o = x.powf(y);
                }
            }
        }
    }
}

fn eval_binary(kind: BinaryKind, a: &[f32], b: &[f32], mode: &BinaryMode, dst: &mut [f32]) {
    match mode {
        BinaryMode::SameShape => match kind {
            BinaryKind::Add => {
                for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x + y;
                }
            }
            BinaryKind::Sub => {
                for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x - y;
                }
            }
            BinaryKind::Mul => {
                for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x * y;
                }
            }
            BinaryKind::Div => {
                for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x / y;
                }
            }
            BinaryKind::Pow => {
                for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x.powf(y);
                }
            }
        },
        BinaryMode::ScalarRhs => {
            eval_binary_scalar_rhs(kind, a, b[0], dst);
        }
        BinaryMode::ScalarLhs => {
            let x = a[0];
            match kind {
                BinaryKind::Add => {
                    for (o, &y) in dst.iter_mut().zip(b.iter()) {
                        *o = x + y;
                    }
                }
                BinaryKind::Sub => {
                    for (o, &y) in dst.iter_mut().zip(b.iter()) {
                        *o = x - y;
                    }
                }
                BinaryKind::Mul => {
                    for (o, &y) in dst.iter_mut().zip(b.iter()) {
                        *o = x * y;
                    }
                }
                BinaryKind::Div => {
                    for (o, &y) in dst.iter_mut().zip(b.iter()) {
                        *o = x / y;
                    }
                }
                BinaryKind::Pow => {
                    for (o, &y) in dst.iter_mut().zip(b.iter()) {
                        *o = x.powf(y);
                    }
                }
            }
        }
        BinaryMode::LastDimRhs { inner } => {
            let inner = *inner;
            let outer = dst.len() / inner;
            match kind {
                BinaryKind::Add => {
                    for o in 0..outer {
                        let ra = &a[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(b.iter()) {
                            *d = x + y;
                        }
                    }
                }
                BinaryKind::Sub => {
                    for o in 0..outer {
                        let ra = &a[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(b.iter()) {
                            *d = x - y;
                        }
                    }
                }
                BinaryKind::Mul => {
                    for o in 0..outer {
                        let ra = &a[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(b.iter()) {
                            *d = x * y;
                        }
                    }
                }
                BinaryKind::Div => {
                    for o in 0..outer {
                        let ra = &a[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(b.iter()) {
                            *d = x / y;
                        }
                    }
                }
                BinaryKind::Pow => {
                    for o in 0..outer {
                        let ra = &a[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(b.iter()) {
                            *d = x.powf(y);
                        }
                    }
                }
            }
        }
        BinaryMode::LastDimLhs { inner } => {
            let inner = *inner;
            let outer = dst.len() / inner;
            match kind {
                BinaryKind::Add => {
                    for o in 0..outer {
                        let rb = &b[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(a.iter()).zip(rb.iter()) {
                            *d = x + y;
                        }
                    }
                }
                BinaryKind::Sub => {
                    for o in 0..outer {
                        let rb = &b[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(a.iter()).zip(rb.iter()) {
                            *d = x - y;
                        }
                    }
                }
                BinaryKind::Mul => {
                    for o in 0..outer {
                        let rb = &b[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(a.iter()).zip(rb.iter()) {
                            *d = x * y;
                        }
                    }
                }
                BinaryKind::Div => {
                    for o in 0..outer {
                        let rb = &b[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(a.iter()).zip(rb.iter()) {
                            *d = x / y;
                        }
                    }
                }
                BinaryKind::Pow => {
                    for o in 0..outer {
                        let rb = &b[o * inner..(o + 1) * inner];
                        let rd = &mut dst[o * inner..(o + 1) * inner];
                        for ((d, &x), &y) in rd.iter_mut().zip(a.iter()).zip(rb.iter()) {
                            *d = x.powf(y);
                        }
                    }
                }
            }
        }
        BinaryMode::MidBroadcast { outer, mid, inner } => {
            let (outer, mid, inner) = (*outer, *mid, *inner);
            for o in 0..outer {
                for (m, &bm) in b.iter().enumerate().take(mid) {
                    let off = (o * mid + m) * inner;
                    eval_binary_scalar_rhs(
                        kind,
                        &a[off..off + inner],
                        bm,
                        &mut dst[off..off + inner],
                    );
                }
            }
        }
        BinaryMode::General {
            dims,
            a_strides,
            b_strides,
        } => {
            let rank = dims.len();
            if rank == 0 {
                dst[0] = apply_bin(kind, a[0], b[0]);
                return;
            }
            let last = rank - 1;
            let last_dim = dims[last];
            let sa_last = a_strides[last];
            let sb_last = b_strides[last];
            let outer = dst.len() / last_dim;
            for o in 0..outer {
                let mut rem = o;
                let mut a_base = 0;
                let mut b_base = 0;
                for ax in (0..last).rev() {
                    let c = rem % dims[ax];
                    rem /= dims[ax];
                    a_base += c * a_strides[ax];
                    b_base += c * b_strides[ax];
                }
                let out_row = &mut dst[o * last_dim..(o + 1) * last_dim];
                for i in 0..last_dim {
                    out_row[i] = apply_bin(kind, a[a_base + i * sa_last], b[b_base + i * sb_last]);
                }
            }
        }
    }
}

#[inline]
fn eval_transpose_2d(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    if rows == 2 {
        let s0 = &src[..cols];
        let s1 = &src[cols..2 * cols];
        for i in 0..cols {
            dst[2 * i] = s0[i];
            dst[2 * i + 1] = s1[i];
        }
        return;
    }
    if rows == 3 {
        let s0 = &src[..cols];
        let s1 = &src[cols..2 * cols];
        let s2 = &src[2 * cols..3 * cols];
        for i in 0..cols {
            let o = 3 * i;
            dst[o] = s0[i];
            dst[o + 1] = s1[i];
            dst[o + 2] = s2[i];
        }
        return;
    }
    if cols == 2 {
        let (d0, d1) = dst.split_at_mut(rows);
        for i in 0..rows {
            d0[i] = src[2 * i];
            d1[i] = src[2 * i + 1];
        }
        return;
    }
    mtrans(src, dst, rows, cols);
}

fn eval_transpose(src: &[f32], in_shape: &[usize], perm: &[usize], dst: &mut [f32]) {
    let rank = in_shape.len();
    // Fast paths for simplified 2D and 3D transposes (covers almost all DPDFNet2 transposes).
    if rank == 2 && perm == [1, 0] {
        eval_transpose_2d(src, in_shape[0], in_shape[1], dst);
        return;
    }
    if rank == 3 {
        let (d0, d1, d2) = (in_shape[0], in_shape[1], in_shape[2]);
        if perm == [1, 0, 2] {
            // Contiguous inner block copy of length `d2`.
            for i1 in 0..d1 {
                for i0 in 0..d0 {
                    let s_off = (i0 * d1 + i1) * d2;
                    let d_off = (i1 * d0 + i0) * d2;
                    dst[d_off..d_off + d2].copy_from_slice(&src[s_off..s_off + d2]);
                }
            }
            return;
        }
        if perm == [0, 2, 1] {
            let mat = d1 * d2;
            for i0 in 0..d0 {
                let off = i0 * mat;
                eval_transpose_2d(&src[off..off + mat], d1, d2, &mut dst[off..off + mat]);
            }
            return;
        }
    }

    let mut in_strides = [1usize; 6];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * in_shape[i + 1];
    }
    let mut out_shape = [1usize; 6];
    let mut p_strides = [0usize; 6];
    for i in 0..rank {
        out_shape[i] = in_shape[perm[i]];
        p_strides[i] = in_strides[perm[i]];
    }

    match rank {
        2 => {
            let (d0, d1) = (out_shape[0], out_shape[1]);
            let (s0, s1) = (p_strides[0], p_strides[1]);
            let mut idx = 0;
            for i0 in 0..d0 {
                let o0 = i0 * s0;
                for i1 in 0..d1 {
                    dst[idx] = src[o0 + i1 * s1];
                    idx += 1;
                }
            }
        }
        3 => {
            let (d0, d1, d2) = (out_shape[0], out_shape[1], out_shape[2]);
            let (s0, s1, s2) = (p_strides[0], p_strides[1], p_strides[2]);
            let mut idx = 0;
            for i0 in 0..d0 {
                let o0 = i0 * s0;
                for i1 in 0..d1 {
                    let o1 = o0 + i1 * s1;
                    for i2 in 0..d2 {
                        dst[idx] = src[o1 + i2 * s2];
                        idx += 1;
                    }
                }
            }
        }
        4 => {
            let (d0, d1, d2, d3) = (out_shape[0], out_shape[1], out_shape[2], out_shape[3]);
            let (s0, s1, s2, s3) = (p_strides[0], p_strides[1], p_strides[2], p_strides[3]);
            let mut idx = 0;
            for i0 in 0..d0 {
                let o0 = i0 * s0;
                for i1 in 0..d1 {
                    let o1 = o0 + i1 * s1;
                    for i2 in 0..d2 {
                        let o2 = o1 + i2 * s2;
                        for i3 in 0..d3 {
                            dst[idx] = src[o2 + i3 * s3];
                            idx += 1;
                        }
                    }
                }
            }
        }
        5 => {
            let (d0, d1, d2, d3, d4) = (
                out_shape[0],
                out_shape[1],
                out_shape[2],
                out_shape[3],
                out_shape[4],
            );
            let (s0, s1, s2, s3, s4) = (
                p_strides[0],
                p_strides[1],
                p_strides[2],
                p_strides[3],
                p_strides[4],
            );
            let mut idx = 0;
            for i0 in 0..d0 {
                let o0 = i0 * s0;
                for i1 in 0..d1 {
                    let o1 = o0 + i1 * s1;
                    for i2 in 0..d2 {
                        let o2 = o1 + i2 * s2;
                        for i3 in 0..d3 {
                            let o3 = o2 + i3 * s3;
                            for i4 in 0..d4 {
                                dst[idx] = src[o3 + i4 * s4];
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
        _ => {
            for (idx, o) in dst.iter_mut().enumerate() {
                let mut rem = idx;
                let mut src_off = 0;
                for ax in (0..rank).rev() {
                    let c = rem % out_shape[ax];
                    rem /= out_shape[ax];
                    src_off += c * p_strides[ax];
                }
                *o = src[src_off];
            }
        }
    }
}

fn eval_slice(
    src: &[f32],
    in_strides: &[usize],
    starts: &[usize],
    steps: &[usize],
    out_shape: &[usize],
    contig_inner: usize,
    dst: &mut [f32],
) {
    let rank = out_shape.len();
    let last = rank - 1;
    let last_dim = out_shape[last];
    let last_stride = in_strides[last];
    let outer = dst.len() / (last_dim * contig_inner).max(1);
    let step_last = steps[last];
    let start_last = starts[last];

    for o in 0..outer {
        let mut rem = o;
        let mut src_base = 0;
        for ax in (0..last).rev() {
            let c = rem % out_shape[ax];
            rem /= out_shape[ax];
            src_base += (starts[ax] + c * steps[ax]) * in_strides[ax];
        }
        let dst_base = o * last_dim * contig_inner;
        if step_last == 1 && last_stride == contig_inner {
            let len = last_dim * contig_inner;
            let s0 = src_base + start_last * contig_inner;
            dst[dst_base..dst_base + len].copy_from_slice(&src[s0..s0 + len]);
        } else if contig_inner == 1 {
            let out_row = &mut dst[dst_base..dst_base + last_dim];
            for i in 0..last_dim {
                out_row[i] = src[src_base + (start_last + i * step_last) * last_stride];
            }
        } else {
            for i in 0..last_dim {
                let s0 = src_base + (start_last + i * step_last) * last_stride;
                let d0 = dst_base + i * contig_inner;
                dst[d0..d0 + contig_inner].copy_from_slice(&src[s0..s0 + contig_inner]);
            }
        }
    }
}

fn reflect_index(idx: isize, dim: usize) -> usize {
    if dim <= 1 {
        return 0;
    }
    let mut i = idx;
    let max = (dim - 1) as isize;
    while i < 0 || i > max {
        if i < 0 {
            i = -i;
        }
        if i > max {
            i = 2 * max - i;
        }
    }
    i as usize
}

fn eval_pad_reflect(
    src: &[f32],
    in_shape: &[usize],
    in_strides: &[usize],
    pads_begin: &[usize],
    out_shape: &[usize],
    dst: &mut [f32],
) {
    let rank = in_shape.len();
    for (idx, o) in dst.iter_mut().enumerate() {
        let mut rem = idx;
        let mut src_off = 0;
        for ax in (0..rank).rev() {
            let c = rem % out_shape[ax];
            rem /= out_shape[ax];
            let mapped = reflect_index(c as isize - pads_begin[ax] as isize, in_shape[ax]);
            src_off += mapped * in_strides[ax];
        }
        *o = src[src_off];
    }
}

fn eval_reduce_sum(
    src: &[f32],
    in_shape: &[usize],
    reduce_axes: &[bool],
    in_to_out: &[Option<usize>],
    dst: &mut [f32],
) {
    dst.fill(0.0);
    let rank = in_shape.len();
    // Fast path: reduce last axis only.
    if rank >= 1 && reduce_axes[rank - 1] && reduce_axes[..rank - 1].iter().all(|&r| !r) {
        let inner = in_shape[rank - 1];
        let outer = src.len() / inner;
        for o in 0..outer {
            dst[o] = src[o * inner..(o + 1) * inner].iter().sum();
        }
        return;
    }
    for (idx, &v) in src.iter().enumerate() {
        let mut rem = idx;
        let mut out_off = 0;
        for ax in (0..rank).rev() {
            let c = rem % in_shape[ax];
            rem /= in_shape[ax];
            if let Some(st) = in_to_out[ax] {
                out_off += c * st;
            }
        }
        dst[out_off] += v;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_conv2d(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_t: usize,
    pad_l: usize,
    group: usize,
    im2col: &mut [f32],
    dst: &mut [f32],
) {
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    // Fast path 1: depthwise conv (group == c_in == c_out).
    if group == c_in && group == c_out {
        // Fast path 1a: 1D depthwise k=1x3, h=1, pad_t=0, pad_l=1 (dominates DPDFNet2 Conv2d).
        if h_in == 1 && h_out == 1 && kh == 1 && kw == 3 && pad_t == 0 && pad_l == 1 && w_out >= 2 {
            for ni in 0..n {
                for c in 0..c_out {
                    let x_c = &x[(ni * c_in + c) * hw_in..(ni * c_in + c + 1) * hw_in];
                    let w_c = &w[c * 3..c * 3 + 3];
                    let y_c = &mut dst[(ni * c_out + c) * hw_out..(ni * c_out + c + 1) * hw_out];
                    let b_val = bias.map_or(0.0, |b| b[c]);
                    let (w0, w1, w2) = (w_c[0], w_c[1], w_c[2]);
                    if sw == 1 && w_out == w_in {
                        y_c[0] = b_val + w1 * x_c[0] + w2 * x_c[1];
                        let xp = &x_c[..w_out - 2];
                        let xc = &x_c[1..w_out - 1];
                        let xn = &x_c[2..w_out];
                        let ym = &mut y_c[1..w_out - 1];
                        for i in 0..ym.len() {
                            ym[i] = b_val + w0 * xp[i] + w1 * xc[i] + w2 * xn[i];
                        }
                        y_c[w_out - 1] = b_val + w0 * x_c[w_out - 2] + w1 * x_c[w_out - 1];
                    } else {
                        y_c[0] = b_val + w1 * x_c[0] + w2 * x_c[1];
                        let safe_end = (w_in.saturating_sub(2) / sw).min(w_out - 1);
                        for (ow, yv) in y_c.iter_mut().enumerate().take(safe_end + 1).skip(1) {
                            let iw = ow * sw;
                            *yv = b_val + w0 * x_c[iw - 1] + w1 * x_c[iw] + w2 * x_c[iw + 1];
                        }
                        for (ow, yv) in y_c.iter_mut().enumerate().skip(safe_end + 1) {
                            let iw = ow * sw;
                            let mut acc = b_val;
                            if iw >= 1 && iw - 1 < w_in {
                                acc += w0 * x_c[iw - 1];
                            }
                            if iw < w_in {
                                acc += w1 * x_c[iw];
                            }
                            if iw + 1 < w_in {
                                acc += w2 * x_c[iw + 1];
                            }
                            *yv = acc;
                        }
                    }
                }
            }
            return;
        }

        for ni in 0..n {
            for c in 0..c_out {
                let x_c = &x[(ni * c_in + c) * hw_in..(ni * c_in + c + 1) * hw_in];
                let w_c = &w[c * kh * kw..(c + 1) * kh * kw];
                let y_c = &mut dst[(ni * c_out + c) * hw_out..(ni * c_out + c + 1) * hw_out];
                let b_val = bias.map_or(0.0, |b| b[c]);
                if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_t == 0 && pad_l == 0 {
                    let w0 = w_c[0];
                    for (y, &xv) in y_c.iter_mut().zip(x_c.iter()) {
                        *y = xv * w0 + b_val;
                    }
                    continue;
                }
                y_c.fill(b_val);
                for oh in 0..h_out {
                    let y_row = &mut y_c[oh * w_out..(oh + 1) * w_out];
                    for khi in 0..kh {
                        let ih = (oh * sh + khi) as isize - pad_t as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let x_row = &x_c[(ih as usize) * w_in..(ih as usize + 1) * w_in];
                        for kwi in 0..kw {
                            let wv = w_c[khi * kw + kwi];
                            if sw == 1 {
                                let shift = kwi as isize - pad_l as isize;
                                let ow_start = (-shift).max(0) as usize;
                                let ow_end =
                                    ((w_in as isize - shift).min(w_out as isize)).max(0) as usize;
                                if ow_end > ow_start {
                                    let iw_start = (ow_start as isize + shift) as usize;
                                    let cnt = ow_end - ow_start;
                                    let xs = &x_row[iw_start..iw_start + cnt];
                                    let ys = &mut y_row[ow_start..ow_end];
                                    for i in 0..cnt {
                                        ys[i] += xs[i] * wv;
                                    }
                                }
                            } else {
                                for (ow, yv) in y_row.iter_mut().enumerate() {
                                    let iw = (ow * sw + kwi) as isize - pad_l as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        *yv += x_row[iw as usize] * wv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Fast path 1c: 1D pointwise-reduction k=1x3, c_out=1, h=1, pad_l=1, sw=1 (avoids im2col).
    if group == 1
        && c_out == 1
        && h_in == 1
        && h_out == 1
        && kh == 1
        && kw == 3
        && sw == 1
        && pad_t == 0
        && pad_l == 1
        && w_out == w_in
        && w_out >= 2
    {
        let b_val = bias.map_or(0.0, |b| b[0]);
        for ni in 0..n {
            let y_c = &mut dst[ni * hw_out..(ni + 1) * hw_out];
            y_c.fill(b_val);
            for ci in 0..c_in {
                let x_c = &x[(ni * c_in + ci) * hw_in..(ni * c_in + ci + 1) * hw_in];
                let w_c = &w[ci * 3..ci * 3 + 3];
                let (w0, w1, w2) = (w_c[0], w_c[1], w_c[2]);
                y_c[0] += w1 * x_c[0] + w2 * x_c[1];
                let xp = &x_c[..w_out - 2];
                let xc = &x_c[1..w_out - 1];
                let xn = &x_c[2..w_out];
                let ym = &mut y_c[1..w_out - 1];
                for i in 0..ym.len() {
                    ym[i] += w0 * xp[i] + w1 * xc[i] + w2 * xn[i];
                }
                y_c[w_out - 1] += w0 * x_c[w_out - 2] + w1 * x_c[w_out - 1];
            }
        }
        return;
    }

    // Fast path 2: 1x1 unpadded unit-stride conv (group == 1) -> direct GEMM.
    if group == 1 && kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_t == 0 && pad_l == 0 {
        for ni in 0..n {
            let x_n = &x[ni * c_in * hw_in..];
            let y_n = &mut dst[ni * c_out * hw_out..(ni + 1) * c_out * hw_out];
            sgemm(
                false, false, c_out, hw_out, c_in, 1.0, w, c_in, x_n, hw_out, 0.0, y_n, hw_out,
            );
            if let Some(b) = bias {
                for c in 0..c_out {
                    let bv = b[c];
                    for v in &mut y_n[c * hw_out..(c + 1) * hw_out] {
                        *v += bv;
                    }
                }
            }
        }
        return;
    }

    // Fast path 2b: full-height kx1 unpadded unit-stride conv (group == 1, h_out == 1, kh == h_in, kw == 1)
    // -> `x` already has exact `[c_in * kh, w_out]` layout, zero im2col copy!
    if group == 1
        && h_out == 1
        && kh == h_in
        && kw == 1
        && sw == 1
        && pad_t == 0
        && pad_l == 0
        && w_out == w_in
    {
        let k_dim = c_in * kh;
        for ni in 0..n {
            let x_n = &x[ni * k_dim * w_out..];
            let y_n = &mut dst[ni * c_out * w_out..(ni + 1) * c_out * w_out];
            sgemm(
                false, false, c_out, w_out, k_dim, 1.0, w, k_dim, x_n, w_out, 0.0, y_n, w_out,
            );
            if let Some(b) = bias {
                for c in 0..c_out {
                    let bv = b[c];
                    for v in &mut y_n[c * w_out..(c + 1) * w_out] {
                        *v += bv;
                    }
                }
            }
        }
        return;
    }

    // Fast path 3: small per-group channels (e.g. group=64 with c_in_g, c_out_g <= 4) -> direct loop without 64x CBLAS dispatch.
    let c_in_g = c_in / group;
    let c_out_g = c_out / group;
    if group > 1 && c_in_g <= 4 && c_out_g <= 4 {
        for ni in 0..n {
            for g in 0..group {
                for co in 0..c_out_g {
                    let out_c = g * c_out_g + co;
                    let y_c =
                        &mut dst[(ni * c_out + out_c) * hw_out..(ni * c_out + out_c + 1) * hw_out];
                    let b_val = bias.map_or(0.0, |b| b[out_c]);
                    y_c.fill(b_val);
                    for ci in 0..c_in_g {
                        let in_c = g * c_in_g + ci;
                        let x_c = &x[(ni * c_in + in_c) * hw_in..];
                        let w_co_ci = &w[(out_c * c_in_g + ci) * kh * kw..];
                        if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_t == 0 && pad_l == 0 {
                            let w0 = w_co_ci[0];
                            for (y, &xv) in y_c.iter_mut().zip(x_c.iter()) {
                                *y += xv * w0;
                            }
                        } else {
                            for oh in 0..h_out {
                                for khi in 0..kh {
                                    let ih = (oh * sh + khi) as isize - pad_t as isize;
                                    if ih < 0 || ih >= h_in as isize {
                                        continue;
                                    }
                                    let x_row = &x_c[(ih as usize) * w_in..];
                                    let y_row = &mut y_c[oh * w_out..(oh + 1) * w_out];
                                    for kwi in 0..kw {
                                        let wv = w_co_ci[khi * kw + kwi];
                                        if sw == 1 {
                                            let shift = kwi as isize - pad_l as isize;
                                            let ow_start = (-shift).max(0) as usize;
                                            let ow_end = ((w_in as isize - shift)
                                                .min(w_out as isize))
                                            .max(0)
                                                as usize;
                                            if ow_end > ow_start {
                                                let iw_start = (ow_start as isize + shift) as usize;
                                                let cnt = ow_end - ow_start;
                                                let xs = &x_row[iw_start..iw_start + cnt];
                                                let ys = &mut y_row[ow_start..ow_end];
                                                for i in 0..cnt {
                                                    ys[i] += xs[i] * wv;
                                                }
                                            }
                                        } else {
                                            for (ow, yv) in y_row.iter_mut().enumerate() {
                                                let iw = (ow * sw + kwi) as isize - pad_l as isize;
                                                if iw >= 0 && iw < w_in as isize {
                                                    *yv += x_row[iw as usize] * wv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // General grouped im2col + GEMM.
    let k_dim = c_in_g * kh * kw;
    let col = &mut im2col[..k_dim * hw_out];

    for ni in 0..n {
        for g in 0..group {
            // Fill im2col for this group.
            let mut col_row = 0;
            for ci in 0..c_in_g {
                let x_c = &x[(ni * c_in + g * c_in_g + ci) * hw_in..];
                for khi in 0..kh {
                    for kwi in 0..kw {
                        let out_row = &mut col[col_row * hw_out..(col_row + 1) * hw_out];
                        for oh in 0..h_out {
                            let ih = (oh * sh + khi) as isize - pad_t as isize;
                            let dst_row = &mut out_row[oh * w_out..(oh + 1) * w_out];
                            if ih < 0 || ih >= h_in as isize {
                                dst_row.fill(0.0);
                                continue;
                            }
                            let x_row = &x_c[(ih as usize) * w_in..(ih as usize + 1) * w_in];
                            if sw == 1 {
                                // Fast contiguous slice copy with left/right zero padding.
                                let shift = kwi as isize - pad_l as isize;
                                let ow_start = (-shift).max(0) as usize;
                                let ow_end =
                                    ((w_in as isize - shift).min(w_out as isize)).max(0) as usize;
                                if ow_start > 0 {
                                    dst_row[..ow_start.min(w_out)].fill(0.0);
                                }
                                if ow_end > ow_start {
                                    let iw_start = (ow_start as isize + shift) as usize;
                                    let cnt = ow_end - ow_start;
                                    dst_row[ow_start..ow_end]
                                        .copy_from_slice(&x_row[iw_start..iw_start + cnt]);
                                }
                                if ow_end < w_out {
                                    dst_row[ow_end..].fill(0.0);
                                }
                            } else {
                                for (ow, dv) in dst_row.iter_mut().enumerate() {
                                    let iw = (ow * sw + kwi) as isize - pad_l as isize;
                                    *dv = if iw < 0 || iw >= w_in as isize {
                                        0.0
                                    } else {
                                        x_row[iw as usize]
                                    };
                                }
                            }
                        }
                        col_row += 1;
                    }
                }
            }

            let w_g = &w[g * c_out_g * k_dim..];
            let y_g = &mut dst
                [(ni * c_out + g * c_out_g) * hw_out..(ni * c_out + (g + 1) * c_out_g) * hw_out];
            sgemm(
                false, false, c_out_g, hw_out, k_dim, 1.0, w_g, k_dim, col, hw_out, 0.0, y_g,
                hw_out,
            );
            if let Some(b) = bias {
                for c in 0..c_out_g {
                    let bv = b[g * c_out_g + c];
                    for v in &mut y_g[c * hw_out..(c + 1) * hw_out] {
                        *v += bv;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gru_bidirectional(
    x: &[f32],
    w: &[f32],
    r: &[f32],
    r_packed: Option<&[f32]>,
    b: &[f32],
    init_h: &[f32],
    seq_len: usize,
    batch: usize,
    input_size: usize,
    hidden_size: usize,
    linear_before_reset: bool,
    xw_buf: &mut [f32],
    hr_buf: &mut [f32],
    h_buf: &mut [f32],
    dst_y: &mut [f32],
    dst_yh: &mut [f32],
) {
    let h = hidden_size;
    let h3 = 3 * h;
    let h6 = 6 * h;
    let tb = seq_len * batch;
    let xw_all = &mut xw_buf[..tb * h6];
    let hr = &mut hr_buf[..h3];
    let h_prev = &mut h_buf[..h];

    // Precompute XW = X @ W^T for BOTH directions in a single GEMM call!
    // `w` has shape `[2, 3H, input_size]` = `[6H, input_size]`, so row `t*batch+bi`
    // of `xw_all` holds `[dir0_gates(3H) | dir1_gates(3H)]`.
    sgemm(
        false, true, tb, h6, input_size, 1.0, x, input_size, w, input_size, 0.0, xw_all, h6,
    );

    for dir in 0..2 {
        let r_d = &r[dir * h3 * h..(dir + 1) * h3 * h];
        let rp_d = r_packed.map(|rp| &rp[dir * h3 * h..(dir + 1) * h3 * h]);
        let b_d = &b[dir * h6..(dir + 1) * h6];
        let wb = &b_d[..h3];
        let rb = &b_d[h3..];

        let mut b_zr = [0.0f32; 512];
        debug_assert!(2 * h <= 512);
        for i in 0..2 * h {
            b_zr[i] = wb[i] + rb[i];
        }

        let dir_gate_off = dir * h3;
        for bi in 0..batch {
            let h0_off = (dir * batch + bi) * h;
            h_prev.copy_from_slice(&init_h[h0_off..h0_off + h]);

            for step in 0..seq_len {
                let t = if dir == 0 { step } else { seq_len - 1 - step };
                let xw_t = &xw_all[(t * batch + bi) * h6 + dir_gate_off..];

                if linear_before_reset {
                    #[cfg(target_arch = "aarch64")]
                    if let Some(rp) = rp_d {
                        gru_step_lbr_neon_packed(
                            h,
                            rp,
                            xw_t,
                            &b_zr[..2 * h],
                            &wb[2 * h..3 * h],
                            &rb[2 * h..3 * h],
                            hr,
                            h_prev,
                        );
                        let y_off = ((t * 2 + dir) * batch + bi) * h;
                        dst_y[y_off..y_off + h].copy_from_slice(h_prev);
                        continue;
                    }
                    // Fallback: HR = R_d @ h_prev via Accelerate.
                    sgemv(h3, h, 1.0, r_d, h_prev, 0.0, hr);
                    for i in 0..2 * h {
                        hr[i] = -(xw_t[i] + hr[i] + b_zr[i]);
                    }
                    let mut exp_zr = [0.0f32; 512];
                    vexpf(&hr[..2 * h], &mut exp_zr[..2 * h]);
                    let mut h_pre = [0.0f32; 256];
                    let mut h_tilde = [0.0f32; 256];
                    debug_assert!(h <= 256);
                    for i in 0..h {
                        let r_gate = 1.0 / (1.0 + exp_zr[h + i]);
                        h_pre[i] = xw_t[2 * h + i]
                            + wb[2 * h + i]
                            + r_gate * (hr[2 * h + i] + rb[2 * h + i]);
                    }
                    vtanhf(&h_pre[..h], &mut h_tilde[..h]);
                    for i in 0..h {
                        let z = 1.0 / (1.0 + exp_zr[i]);
                        h_prev[i] = (1.0 - z) * h_tilde[i] + z * h_prev[i];
                    }
                } else {
                    sgemv(2 * h, h, 1.0, r_d, h_prev, 0.0, &mut hr[..2 * h]);
                    // Compute reset-gated hidden into hr[2h..3h] temporarily? No, we need z and r first.
                    for i in 0..h {
                        let r_gate = 1.0
                            / (1.0 + (-(xw_t[h + i] + hr[h + i] + wb[h + i] + rb[h + i])).exp());
                        hr[2 * h + i] = r_gate * h_prev[i];
                    }
                    let mut h_lin = [0.0f32; 256];
                    debug_assert!(h <= 256);
                    sgemv(
                        h,
                        h,
                        1.0,
                        &r_d[2 * h * h..],
                        &hr[2 * h..3 * h],
                        0.0,
                        &mut h_lin[..h],
                    );
                    for i in 0..h {
                        let z = 1.0 / (1.0 + (-(xw_t[i] + hr[i] + wb[i] + rb[i])).exp());
                        let h_tilde =
                            (xw_t[2 * h + i] + h_lin[i] + wb[2 * h + i] + rb[2 * h + i]).tanh();
                        h_prev[i] = (1.0 - z) * h_tilde + z * h_prev[i];
                    }
                }

                let y_off = ((t * 2 + dir) * batch + bi) * h;
                dst_y[y_off..y_off + h].copy_from_slice(h_prev);
            }

            let yh_off = (dir * batch + bi) * h;
            dst_yh[yh_off..yh_off + h].copy_from_slice(h_prev);
        }
    }
}
