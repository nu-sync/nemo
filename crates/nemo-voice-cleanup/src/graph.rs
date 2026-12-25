//! Static compiled executor for the DPDFNet2 48 kHz HR ONNX graph.
//!
//! All tensor shapes, broadcast strides, and buffer offsets are resolved once at
//! load time into a contiguous arena so `run_frame()` performs zero heap
//! allocations per hop.

use crate::accelerate::{sgemm, sgemv, vexpf, vexpf_inplace, vtanhf};
use crate::onnx::{DTYPE_FLOAT, DTYPE_INT64, OnnxModel, TensorData};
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
        in_shape: Vec<usize>,
        starts: Vec<usize>,
        steps: Vec<usize>,
        out_shape: Vec<usize>,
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
        pads_begin: Vec<usize>,
        out_shape: Vec<usize>,
        dst: OutSlot,
    },
    ReduceSum {
        src: TensorLoc,
        in_shape: Vec<usize>,
        reduce_axes: Vec<bool>,
        out_shape: Vec<usize>,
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

        for (name, tensor) in &model.initializers {
            shapes.insert(name.clone(), tensor.dims.clone());
            match tensor.dtype {
                DTYPE_FLOAT => {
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
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape);
                    ops.push(Op::Transpose {
                        src,
                        in_shape,
                        perm,
                        dst,
                    });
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
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape.clone());
                    ops.push(Op::Slice {
                        src,
                        in_shape,
                        starts,
                        steps,
                        out_shape,
                        dst,
                    });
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
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape.clone());
                    ops.push(Op::PadReflect {
                        src,
                        in_shape,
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
                    let dst = ctx.alloc_dyn(node.outputs[0].clone(), out_shape.clone());
                    ops.push(Op::ReduceSum {
                        src,
                        in_shape,
                        reduce_axes,
                        out_shape,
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
                    max_gru_xw = max_gru_xw.max(seq_len * batch * 3 * hidden_size);
                    max_gru_h = max_gru_h.max(hidden_size);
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
                        for (o, &x) in d.iter_mut().zip(s.iter()) {
                            *o = -x;
                        }
                        vexpf_inplace(d);
                        for o in d.iter_mut() {
                            *o = 1.0 / (1.0 + *o);
                        }
                    }
                    UnaryKind::Tanh => {
                        vtanhf(s, d);
                    }
                    UnaryKind::Sqrt => {
                        for (o, &x) in d.iter_mut().zip(s.iter()) {
                            *o = x.sqrt();
                        }
                    }
                    UnaryKind::Log => {
                        for (o, &x) in d.iter_mut().zip(s.iter()) {
                            *o = x.ln();
                        }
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
                in_shape,
                starts,
                steps,
                out_shape,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_slice(
                    src.slice(consts, read),
                    in_shape,
                    starts,
                    steps,
                    out_shape,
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
                pads_begin,
                out_shape,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_pad_reflect(
                    src.slice(consts, read),
                    in_shape,
                    pads_begin,
                    out_shape,
                    &mut write[..dst.len],
                );
            }
            Op::ReduceSum {
                src,
                in_shape,
                reduce_axes,
                out_shape,
                dst,
            } => {
                let (read, write) = ws.arena.split_at_mut(dst.off);
                eval_reduce_sum(
                    src.slice(consts, read),
                    in_shape,
                    reduce_axes,
                    out_shape,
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
                let inv_n = 1.0 / (*inner as f32);
                for o in 0..*outer {
                    let row = &sx[o * inner..(o + 1) * inner];
                    let out_row = &mut d[o * inner..(o + 1) * inner];
                    let mean: f32 = row.iter().sum::<f32>() * inv_n;
                    let var: f32 = row
                        .iter()
                        .map(|&v| {
                            let diff = v - mean;
                            diff * diff
                        })
                        .sum::<f32>()
                        * inv_n;
                    let inv_std = 1.0 / (var + *eps).sqrt();
                    for i in 0..*inner {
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
                let sb = b.slice(consts, read);
                let sh0 = init_h.slice(consts, read);
                let (dy, rest) = write.split_at_mut(dst_y.len);
                let dyh = &mut rest[dst_yh.off - (base + dst_y.len)..][..dst_yh.len];
                eval_gru_bidirectional(
                    sx,
                    sw,
                    sr,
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

fn eval_binary(kind: BinaryKind, a: &[f32], b: &[f32], mode: &BinaryMode, dst: &mut [f32]) {
    match mode {
        BinaryMode::SameShape => {
            for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                *o = apply_bin(kind, x, y);
            }
        }
        BinaryMode::ScalarRhs => {
            let y = b[0];
            for (o, &x) in dst.iter_mut().zip(a.iter()) {
                *o = apply_bin(kind, x, y);
            }
        }
        BinaryMode::ScalarLhs => {
            let x = a[0];
            for (o, &y) in dst.iter_mut().zip(b.iter()) {
                *o = apply_bin(kind, x, y);
            }
        }
        BinaryMode::LastDimRhs { inner } => {
            let outer = dst.len() / inner;
            for o in 0..outer {
                let row_a = &a[o * inner..(o + 1) * inner];
                let row_d = &mut dst[o * inner..(o + 1) * inner];
                for i in 0..*inner {
                    row_d[i] = apply_bin(kind, row_a[i], b[i]);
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

fn eval_transpose(src: &[f32], in_shape: &[usize], perm: &[usize], dst: &mut [f32]) {
    let rank = in_shape.len();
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
    in_shape: &[usize],
    starts: &[usize],
    steps: &[usize],
    out_shape: &[usize],
    dst: &mut [f32],
) {
    let rank = in_shape.len();
    if rank == 1 && steps[0] == 1 {
        let s = starts[0];
        dst.copy_from_slice(&src[s..s + out_shape[0]]);
        return;
    }
    let in_strides = compute_strides(in_shape);
    let last = rank - 1;
    let last_dim = out_shape[last];
    let outer = dst.len() / last_dim.max(1);
    for o in 0..outer {
        let mut rem = o;
        let mut src_base = 0;
        for ax in (0..last).rev() {
            let c = rem % out_shape[ax];
            rem /= out_shape[ax];
            src_base += (starts[ax] + c * steps[ax]) * in_strides[ax];
        }
        let out_row = &mut dst[o * last_dim..(o + 1) * last_dim];
        if steps[last] == 1 {
            let s0 = src_base + starts[last];
            out_row.copy_from_slice(&src[s0..s0 + last_dim]);
        } else {
            for i in 0..last_dim {
                out_row[i] = src[src_base + (starts[last] + i * steps[last])];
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
    pads_begin: &[usize],
    out_shape: &[usize],
    dst: &mut [f32],
) {
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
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
    out_shape: &[usize],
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
    let out_strides = compute_strides(out_shape);
    let mut in_to_out = vec![None; rank];
    let mut o_ax = 0;
    for ax in 0..rank {
        if !reduce_axes[ax] {
            in_to_out[ax] = Some(out_strides[o_ax]);
            o_ax += 1;
        }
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
        for ni in 0..n {
            for c in 0..c_out {
                let x_c = &x[(ni * c_in + c) * hw_in..];
                let w_c = &w[c * kh * kw..];
                let y_c = &mut dst[(ni * c_out + c) * hw_out..(ni * c_out + c + 1) * hw_out];
                let b_val = bias.map_or(0.0, |b| b[c]);
                if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_t == 0 && pad_l == 0 {
                    let w0 = w_c[0];
                    for (y, &xv) in y_c.iter_mut().zip(x_c.iter()) {
                        *y = xv * w0 + b_val;
                    }
                    continue;
                }
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut acc = b_val;
                        for khi in 0..kh {
                            let ih = (oh * sh + khi) as isize - pad_t as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let row_off = (ih as usize) * w_in;
                            for kwi in 0..kw {
                                let iw = (ow * sw + kwi) as isize - pad_l as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                acc += x_c[row_off + iw as usize] * w_c[khi * kw + kwi];
                            }
                        }
                        y_c[oh * w_out + ow] = acc;
                    }
                }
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
    let tb = seq_len * batch;
    let xw = &mut xw_buf[..tb * h3];
    let hr = &mut hr_buf[..h3];
    let h_prev = &mut h_buf[..h];

    for dir in 0..2 {
        let w_d = &w[dir * h3 * input_size..(dir + 1) * h3 * input_size];
        let r_d = &r[dir * h3 * h..(dir + 1) * h3 * h];
        let b_d = &b[dir * 6 * h..(dir + 1) * 6 * h];
        let wb = &b_d[..h3];
        let rb = &b_d[h3..];

        // Precompute XW = X @ W_d^T for all timesteps & batches in one GEMM.
        sgemm(
            false, true, tb, h3, input_size, 1.0, x, input_size, w_d, input_size, 0.0, xw, h3,
        );

        for bi in 0..batch {
            let h0_off = (dir * batch + bi) * h;
            h_prev.copy_from_slice(&init_h[h0_off..h0_off + h]);

            for step in 0..seq_len {
                let t = if dir == 0 { step } else { seq_len - 1 - step };
                let xw_t = &xw[(t * batch + bi) * h3..];

                if linear_before_reset {
                    // HR = R_d @ h_prev (all 3 gates at once via Accelerate AMX).
                    sgemv(h3, h, 1.0, r_d, h_prev, 0.0, hr);
                    // Vectorized sigmoid for z and r gates via Accelerate vvexpf.
                    for i in 0..2 * h {
                        hr[i] = -(xw_t[i] + hr[i] + wb[i] + rb[i]);
                    }
                    let mut exp_zr = [0.0f32; 512];
                    debug_assert!(2 * h <= 512);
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
