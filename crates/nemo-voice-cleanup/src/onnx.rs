//! Minimal pure-Rust ONNX protobuf wire-format parser.
//!
//! Extracts model metadata, graph inputs/outputs, f32/i64 initializers, and
//! nodes with typed attributes directly from `.onnx` files without external
//! protobuf or ONNX Runtime dependencies.

use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

pub const DTYPE_FLOAT: i32 = 1;
pub const DTYPE_INT64: i32 = 7;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct OnnxModel {
    pub metadata: HashMap<String, String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub initializers: HashMap<String, TensorData>,
    pub nodes: Vec<OnnxNode>,
}

#[derive(Debug, Clone)]
pub struct TensorData {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: i32,
    pub f32_data: Vec<f32>,
    pub i64_data: Vec<i64>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(TensorData),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, AttrValue>,
}

impl OnnxNode {
    pub fn attr_int(&self, key: &str, default: i64) -> i64 {
        match self.attrs.get(key) {
            Some(AttrValue::Int(v)) => *v,
            _ => default,
        }
    }

    pub fn attr_float(&self, key: &str, default: f32) -> f32 {
        match self.attrs.get(key) {
            Some(AttrValue::Float(v)) => *v,
            _ => default,
        }
    }

    pub fn attr_string<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        match self.attrs.get(key) {
            Some(AttrValue::String(s)) => s.as_str(),
            _ => default,
        }
    }

    pub fn attr_ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(AttrValue::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut val: u64 = 0;
        let mut shift = 0u32;
        loop {
            ensure!(self.pos < self.buf.len(), "Unexpected EOF in varint");
            let b = self.buf[self.pos];
            self.pos += 1;
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
            ensure!(shift < 70, "Varint overflow");
        }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        ensure!(
            self.pos + len <= self.buf.len(),
            "Unexpected EOF reading {len} bytes"
        );
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_len_delim(&mut self) -> Result<&'a [u8]> {
        let len = self.read_varint()? as usize;
        self.read_bytes(len)
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_tag(&mut self) -> Result<(u32, u8)> {
        let tag = self.read_varint()?;
        Ok(((tag >> 3) as u32, (tag & 7) as u8))
    }

    fn skip_field(&mut self, wt: u8) -> Result<()> {
        match wt {
            0 => {
                self.read_varint()?;
            }
            1 => {
                self.read_bytes(8)?;
            }
            2 => {
                self.read_len_delim()?;
            }
            5 => {
                self.read_bytes(4)?;
            }
            _ => bail!("Unsupported protobuf wire type {wt}"),
        }
        Ok(())
    }
}

pub fn parse_onnx(bytes: &[u8]) -> Result<OnnxModel> {
    let mut r = Reader::new(bytes);
    let mut metadata = HashMap::new();
    let mut graph_bytes: Option<&[u8]> = None;

    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (7, 2) => graph_bytes = Some(r.read_len_delim()?),
            (14, 2) => {
                let entry = r.read_len_delim()?;
                let (k, v) = parse_string_entry(entry)?;
                metadata.insert(k, v);
            }
            _ => r.skip_field(wt)?,
        }
    }

    let graph_bytes = graph_bytes.context("ONNX model missing graph")?;
    let mut gr = Reader::new(graph_bytes);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut initializers = HashMap::new();
    let mut nodes = Vec::new();

    while !gr.is_eof() {
        let (field, wt) = gr.read_tag()?;
        match (field, wt) {
            (1, 2) => nodes.push(parse_node(gr.read_len_delim()?)?),
            (5, 2) => {
                let t = parse_tensor(gr.read_len_delim()?)?;
                initializers.insert(t.name.clone(), t);
            }
            (11, 2) => inputs.push(parse_value_info_name(gr.read_len_delim()?)?),
            (12, 2) => outputs.push(parse_value_info_name(gr.read_len_delim()?)?),
            _ => gr.skip_field(wt)?,
        }
    }

    Ok(OnnxModel {
        metadata,
        inputs,
        outputs,
        initializers,
        nodes,
    })
}

fn parse_string_entry(bytes: &[u8]) -> Result<(String, String)> {
    let mut r = Reader::new(bytes);
    let mut key = String::new();
    let mut val = String::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => key = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (2, 2) => val = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            _ => r.skip_field(wt)?,
        }
    }
    Ok((key, val))
}

fn parse_value_info_name(bytes: &[u8]) -> Result<String> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => name = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            _ => r.skip_field(wt)?,
        }
    }
    Ok(name)
}

fn parse_node(bytes: &[u8]) -> Result<OnnxNode> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    let mut op_type = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attrs = HashMap::new();

    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => inputs.push(std::str::from_utf8(r.read_len_delim()?)?.to_owned()),
            (2, 2) => outputs.push(std::str::from_utf8(r.read_len_delim()?)?.to_owned()),
            (3, 2) => name = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (4, 2) => op_type = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (5, 2) => {
                let (k, v) = parse_attr(r.read_len_delim()?)?;
                attrs.insert(k, v);
            }
            _ => r.skip_field(wt)?,
        }
    }

    Ok(OnnxNode {
        name,
        op_type,
        inputs,
        outputs,
        attrs,
    })
}

fn parse_attr(bytes: &[u8]) -> Result<(String, AttrValue)> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    let mut attr_type: u64 = 0;
    let mut f_val: f32 = 0.0;
    let mut i_val: i64 = 0;
    let mut s_val = String::new();
    let mut t_val: Option<TensorData> = None;
    let mut floats = Vec::new();
    let mut ints = Vec::new();

    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => name = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (2, 5) => f_val = r.read_f32()?,
            (3, 0) => i_val = r.read_varint()? as i64,
            (4, 2) => s_val = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (5, 2) => t_val = Some(parse_tensor(r.read_len_delim()?)?),
            (7, 5) => floats.push(r.read_f32()?),
            (7, 2) => {
                let raw = r.read_len_delim()?;
                for chunk in raw.chunks_exact(4) {
                    floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            (8, 0) => ints.push(r.read_varint()? as i64),
            (8, 2) => {
                let mut pr = Reader::new(r.read_len_delim()?);
                while !pr.is_eof() {
                    ints.push(pr.read_varint()? as i64);
                }
            }
            (20, 0) => attr_type = r.read_varint()?,
            _ => r.skip_field(wt)?,
        }
    }

    let val = match attr_type {
        1 => AttrValue::Float(f_val),
        2 => AttrValue::Int(i_val),
        3 => AttrValue::String(s_val),
        4 => AttrValue::Tensor(t_val.context("Missing tensor attribute payload")?),
        6 => AttrValue::Floats(floats),
        7 => AttrValue::Ints(ints),
        other => bail!("Unsupported ONNX attribute type {other} on attribute {name}"),
    };
    Ok((name, val))
}

fn parse_tensor(bytes: &[u8]) -> Result<TensorData> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    let mut dtype: i32 = 0;
    let mut name = String::new();
    let mut f32_data = Vec::new();
    let mut i64_data = Vec::new();
    let mut raw_data: Option<&[u8]> = None;

    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 0) => dims.push(r.read_varint()? as usize),
            (1, 2) => {
                let mut pr = Reader::new(r.read_len_delim()?);
                while !pr.is_eof() {
                    dims.push(pr.read_varint()? as usize);
                }
            }
            (2, 0) => dtype = r.read_varint()? as i32,
            (4, 5) => f32_data.push(r.read_f32()?),
            (4, 2) => {
                let raw = r.read_len_delim()?;
                for chunk in raw.chunks_exact(4) {
                    f32_data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            (7, 0) => i64_data.push(r.read_varint()? as i64),
            (7, 2) => {
                let mut pr = Reader::new(r.read_len_delim()?);
                while !pr.is_eof() {
                    i64_data.push(pr.read_varint()? as i64);
                }
            }
            (8, 2) => name = std::str::from_utf8(r.read_len_delim()?)?.to_owned(),
            (9, 2) => raw_data = Some(r.read_len_delim()?),
            _ => r.skip_field(wt)?,
        }
    }

    if let Some(raw) = raw_data {
        match dtype {
            DTYPE_FLOAT => {
                ensure!(raw.len() % 4 == 0, "Invalid f32 raw_data length in {name}");
                f32_data.reserve(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    f32_data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            DTYPE_INT64 => {
                ensure!(raw.len() % 8 == 0, "Invalid i64 raw_data length in {name}");
                i64_data.reserve(raw.len() / 8);
                for chunk in raw.chunks_exact(8) {
                    i64_data.push(i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
            }
            other => bail!("Unsupported initializer dtype {other} in {name}"),
        }
    }

    Ok(TensorData {
        name,
        dims,
        dtype,
        f32_data,
        i64_data,
    })
}
