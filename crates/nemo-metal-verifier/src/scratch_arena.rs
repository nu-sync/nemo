use anyhow::Result;
use objc2_metal::MTLResource;
use std::time::Instant;

use crate::{Buffer, prefix};

const RETAINED_LIMIT: usize = 2 * (1 << 30);

struct Slot {
    buffer: Buffer,
    capacity: usize,
    accounted_bytes: usize,
}

#[derive(Default)]
struct Pass {
    calls: usize,
    hits: usize,
    fills: usize,
    grows: usize,
    uncached: usize,
}

pub(crate) struct ScratchArena {
    slots: Vec<Option<Slot>>,
    retained_bytes: usize,
    page_bytes: usize,
    pass: Option<Pass>,
    previous_shape: (usize, usize),
}

impl ScratchArena {
    pub(crate) fn new() -> Self {
        // The verifier is restricted to Apple M5 Max. Use the live page size
        // to account conservatively for small shared allocations.
        let page_bytes = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|&page| page.is_power_of_two())
            .unwrap_or(16 * 1024);
        Self {
            slots: Vec::new(),
            retained_bytes: 0,
            page_bytes,
            pass: None,
            previous_shape: (0, 0),
        }
    }

    pub(crate) fn begin(&mut self) {
        debug_assert!(self.pass.is_none());
        self.pass = Some(Pass::default());
    }

    pub(crate) fn allocate(
        &mut self,
        bytes: usize,
        allocate: impl FnOnce() -> Result<Buffer>,
    ) -> Result<Buffer> {
        let Some(pass) = &mut self.pass else {
            return allocate();
        };
        // Each ordinal is consumed at most once in a pass. The next pass can
        // give that ordinal another role, but it gets an independent buffer
        // with sufficient capacity for its own logical length.
        let index = pass.calls;
        pass.calls += 1;
        let previous = self.slots.get(index).and_then(Option::as_ref);
        if let Some(slot) = previous.filter(|slot| slot.capacity >= bytes) {
            pass.hits += 1;
            return Ok(slot.buffer.clone());
        }

        let rounded_bytes = bytes.next_multiple_of(self.page_bytes);
        let without_slot = self.retained_bytes - previous.map_or(0, |slot| slot.accounted_bytes);
        let buffer = allocate()?;
        if rounded_bytes > RETAINED_LIMIT - without_slot {
            pass.uncached += 1;
            return Ok(buffer);
        }
        let accounted_bytes = MTLResource::allocatedSize(&*buffer).max(rounded_bytes);
        if accounted_bytes > RETAINED_LIMIT - without_slot {
            pass.uncached += 1;
            return Ok(buffer);
        }
        if previous.is_some() {
            pass.grows += 1;
        } else {
            pass.fills += 1;
        }
        if index >= self.slots.len() {
            self.slots.resize_with(index + 1, || None);
        }
        self.slots[index] = Some(Slot {
            buffer: buffer.clone(),
            capacity: bytes,
            accounted_bytes,
        });
        self.retained_bytes = without_slot + accounted_bytes;
        Ok(buffer)
    }

    pub(crate) fn finish(
        &mut self,
        rows: usize,
        heads: usize,
        completed: bool,
        prime_started: Option<Instant>,
    ) {
        let pass = self.pass.take().expect("scratch pass started");
        if !completed {
            // The pipe loop returns the forward error and this worker exits.
            // Drop arena ownership so a failed pass cannot seed reuse.
            self.slots.clear();
            self.retained_bytes = 0;
            self.previous_shape = (0, 0);
            return;
        }
        let (previous_rows, previous_heads) = self.previous_shape;
        self.previous_shape = (rows, heads);
        if let Some(started) = prime_started {
            eprintln!(
                "[nvr1-scratch-arena-prime] rows={rows} heads={heads} suffix_rows={} elapsed_ms={:.3} \
                 calls={} hits={} fills={} grows={} uncached={} retained_bytes={}",
                rows - prefix::ROWS,
                started.elapsed().as_secs_f64() * 1000.0,
                pass.calls,
                pass.hits,
                pass.fills,
                pass.grows,
                pass.uncached,
                self.retained_bytes,
            );
            return;
        }
        eprintln!(
            "[nvr1-scratch-arena] rows={rows} heads={heads} previous_rows={previous_rows} \
             previous_heads={previous_heads} calls={} hits={} fills={} grows={} uncached={} \
             retained_bytes={}",
            pass.calls, pass.hits, pass.fills, pass.grows, pass.uncached, self.retained_bytes,
        );
    }
}
