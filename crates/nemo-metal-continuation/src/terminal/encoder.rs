// The pinned MLX Metal encoder uses a concurrent pass with a buffers
// barrier before a dispatch that conflicts with an earlier dispatch.
use std::{cell::RefCell, collections::HashMap, ops::Deref};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBarrierScope, MTLComputeCommandEncoder};

use crate::terminal::{Buffer, Metal};

pub(crate) struct Encoder {
    inner: Metal<dyn MTLComputeCommandEncoder>,
    hazards: Option<RefCell<Hazards>>,
}

impl Encoder {
    pub(crate) fn new(inner: Metal<dyn MTLComputeCommandEncoder>, concurrent: bool) -> Self {
        Self {
            inner,
            hazards: concurrent.then(Default::default),
        }
    }

    pub(crate) fn is_concurrent(&self) -> bool {
        self.hazards.is_some()
    }

    /// List every bound buffer and the indices written by the dispatch.
    /// A write also orders a read-modify-write against earlier writers.
    pub(crate) fn prepare(&self, buffers: &[&Buffer], writes: &[usize]) {
        if let Some(hazards) = &self.hazards {
            let accesses = buffers.iter().enumerate().map(|(index, buffer)| {
                (Retained::as_ptr(buffer) as usize, writes.contains(&index))
            });
            if hazards.borrow_mut().record(accesses) {
                self.inner.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }
    }
}

impl Deref for Encoder {
    type Target = ProtocolObject<dyn MTLComputeCommandEncoder>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[derive(Default)]
struct Hazards {
    // Track the accesses since the last buffer-scoped barrier.
    accessed: HashMap<usize, bool>,
}

impl Hazards {
    fn record(&mut self, accesses: impl Iterator<Item = (usize, bool)> + Clone) -> bool {
        let conflict = accesses.clone().any(|(buffer, writes)| {
            self.accessed
                .get(&buffer)
                .is_some_and(|&earlier_writes| earlier_writes || writes)
        });
        if conflict {
            self.accessed.clear();
        }
        for (buffer, writes) in accesses {
            *self.accessed.entry(buffer).or_default() |= writes;
        }
        conflict
    }
}

#[cfg(test)]
mod tests {
    use super::Hazards;

    #[test]
    fn independent_reads_and_outputs_do_not_barrier() {
        let mut hazards = Hazards::default();
        assert!(!hazards.record([(1, false), (2, true)].into_iter()));
        assert!(!hazards.record([(1, false), (3, true)].into_iter()));
        assert!(hazards.record([(2, false), (3, false), (4, true)].into_iter()));
        assert!(!hazards.record([(1, true)].into_iter()));
    }

    #[test]
    fn writers_order_after_prior_readers_and_writers() {
        let mut hazards = Hazards::default();
        assert!(!hazards.record([(1, false)].into_iter()));
        assert!(hazards.record([(1, true)].into_iter()));
        assert!(hazards.record([(1, true)].into_iter()));
        assert!(hazards.record([(1, false)].into_iter()));
    }
}
