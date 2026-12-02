//! Per-request target state for the experimental cached replay protocol.
use anyhow::{Result, ensure};

use crate::continuation::Buffer;

pub(crate) struct Cache {
    pub layers: Vec<Layer>,
    start: usize,
    end: usize,
    prepared_prefill: bool,
}

pub(crate) enum Layer {
    Mamba(Option<Mamba>),
    Attention(Option<(Buffer, Buffer)>),
    Expert,
}

pub(crate) struct Mamba {
    pub projection: Buffer,
    pub convolution: Buffer,
    pub scan_parameters: Buffer,
    pub history: Buffer,
    pub initial: Option<Buffer>,
    pub end: Buffer,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Window {
    pub prefix: usize,
    pub keep: usize,
    pub rejected: bool,
    pub rewind_native_prefill: bool,
}

impl Cache {
    pub fn new(blocks: &[u8]) -> Self {
        Self {
            layers: blocks
                .iter()
                .map(|kind| match kind {
                    b'M' => Layer::Mamba(None),
                    b'*' => Layer::Attention(None),
                    _ => Layer::Expert,
                })
                .collect(),
            start: 0,
            end: 0,
            prepared_prefill: false,
        }
    }

    pub fn seed_prefix(&mut self, rows: usize) {
        assert!(self.end == 0);
        self.start = rows;
        self.end = rows;
        self.prepared_prefill = true;
    }

    pub fn advance(&mut self, prefix: usize, rows: usize) -> Result<Window> {
        ensure!(
            prefix >= self.start && prefix <= self.end,
            "invalid cache rollback"
        );
        ensure!(prefix + rows <= 512, "cached context exceeds 512 rows");
        let rewind_native_prefill = self.prepared_prefill && self.end > self.start;
        if rewind_native_prefill {
            self.prepared_prefill = false;
        }
        let window = Window {
            prefix,
            keep: prefix - self.start,
            rejected: prefix != self.end,
            rewind_native_prefill,
        };
        self.start = prefix;
        self.end = prefix + rows;
        Ok(window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_only_the_accepted_rows_of_the_latest_batch() {
        let mut cache = Cache::new(&[]);
        assert_eq!(cache.advance(0, 231).unwrap().keep, 0);
        let correction = cache.advance(200, 9).unwrap();
        assert!(correction.rejected);
        assert_eq!(correction.keep, 200);
        let next = cache.advance(202, 9).unwrap();
        assert!(next.rejected);
        assert_eq!(next.keep, 2);
        assert!(cache.advance(201, 1).is_err());
        assert!(cache.advance(211, 302).is_err());
        assert!(!cache.advance(211, 1).unwrap().rejected);
    }
}
