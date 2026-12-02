use crate::terminal::{Buffer, Metal};
use anyhow::{Result, anyhow};
use objc2::{rc::autoreleasepool, runtime::ProtocolObject};
use objc2_metal::*;

pub(crate) struct Weights(Vec<Metal<dyn MTLResidencySet>>);

pub(crate) struct ScopedWeights<'queue> {
    weights: Weights,
    queue: &'queue Metal<dyn MTLCommandQueue>,
}

impl Weights {
    pub fn attach<'a>(
        device: &Metal<dyn MTLDevice>,
        queue: &Metal<dyn MTLCommandQueue>,
        allocations: impl IntoIterator<Item = &'a Buffer>,
    ) -> Result<Self> {
        // Match the pinned runtime's default 5% residency-set size cap.
        let limit = device.recommendedMaxWorkingSetSize() / 20;
        let mut result = Self(Vec::new());
        let mut bytes = 0;
        for allocation in allocations {
            let size = allocation.length() as u64;
            if result.0.is_empty() || bytes + size > limit {
                let descriptor = MTLResidencySetDescriptor::new();
                let set = device
                    .newResidencySetWithDescriptor_error(&descriptor)
                    .map_err(|error| anyhow!("resident weight set: {error}"))?;
                result.0.push(set);
                bytes = 0;
            }
            result
                .0
                .last()
                .expect("a residency set for this allocation")
                .addAllocation(ProtocolObject::from_ref(&**allocation));
            bytes += size;
        }
        for set in &result.0 {
            set.commit();
            queue.addResidencySet(set);
            set.requestResidency();
        }
        let bytes: u64 = result.0.iter().map(|set| set.allocatedSize()).sum();
        eprintln!("[nvr-residency] sets={} bytes={bytes}", result.0.len());
        Ok(result)
    }

    pub fn attach_scoped<'queue, 'buffer>(
        device: &Metal<dyn MTLDevice>,
        queue: &'queue Metal<dyn MTLCommandQueue>,
        allocations: impl IntoIterator<Item = &'buffer Buffer>,
    ) -> Result<ScopedWeights<'queue>> {
        Ok(ScopedWeights {
            weights: Self::attach(device, queue, allocations)?,
            queue,
        })
    }

    pub fn add_to_queue(&self, queue: &Metal<dyn MTLCommandQueue>) {
        for set in &self.0 {
            queue.addResidencySet(set);
        }
    }

    pub fn remove_from_queue(&self, queue: &Metal<dyn MTLCommandQueue>) {
        for set in &self.0 {
            queue.removeResidencySet(set);
        }
    }

    pub fn wait_for_request(&self, fd: std::os::fd::RawFd) -> std::io::Result<()> {
        // The worker serves one request at a time over stdin. Refresh the
        // standing requests while the pipe is idle, as in pinned MLX.
        let mut pipe = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            match unsafe { libc::poll(&mut pipe, 1, 1000) } {
                0 => autoreleasepool(|_| {
                    for set in &self.0 {
                        set.requestResidency();
                    }
                }),
                n if n > 0 => return Ok(()),
                _ => {
                    let error = std::io::Error::last_os_error();
                    if error.kind() != std::io::ErrorKind::Interrupted {
                        return Err(error);
                    }
                }
            }
        }
    }
}

impl Drop for ScopedWeights<'_> {
    fn drop(&mut self) {
        for set in &self.weights.0 {
            self.queue.removeResidencySet(set);
        }
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        for set in &self.0 {
            set.endResidency();
        }
    }
}
