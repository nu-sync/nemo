//! Wait-free Single-Producer Single-Consumer (SPSC) audio ring buffer.
//!
//! The CoreAudio real-time callback owns `Producer` (zero locks, zero heap allocations);
//! the persistent audio worker owns `Consumer`. Head and tail indices are padded onto
//! separate 128-byte Apple Silicon cache lines to prevent false sharing, and bulk
//! pushes/drains copy up to two contiguous segments via `copy_nonoverlapping`.

use std::{
    cell::UnsafeCell,
    ptr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[repr(align(128))]
struct CachePadded<T>(T);

struct Ring<T> {
    buf: Box<[UnsafeCell<T>]>,
    mask: usize,
    head: CachePadded<AtomicUsize>, // Consumer read index
    tail: CachePadded<AtomicUsize>, // Producer write index
}

unsafe impl<T: Send> Sync for Ring<T> {}
unsafe impl<T: Send> Send for Ring<T> {}

pub struct Producer<T> {
    ring: Arc<Ring<T>>,
}

pub struct Consumer<T> {
    ring: Arc<Ring<T>>,
}

/// Create a bounded SPSC ring buffer whose capacity is rounded up to a power of two.
pub fn channel<T: Copy + Default>(min_capacity: usize) -> (Producer<T>, Consumer<T>) {
    let cap = min_capacity.max(2).next_power_of_two();
    let mut vec = Vec::with_capacity(cap);
    for _ in 0..cap {
        vec.push(UnsafeCell::new(T::default()));
    }
    let ring = Arc::new(Ring {
        buf: vec.into_boxed_slice(),
        mask: cap - 1,
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
    });
    (
        Producer {
            ring: Arc::clone(&ring),
        },
        Consumer { ring },
    )
}

impl<T: Copy> Producer<T> {
    /// Push as many elements as fit without blocking. Returns the count pushed.
    pub fn push_slice(&self, items: &[T]) -> usize {
        let cap = self.ring.buf.len();
        let tail = self.ring.tail.0.load(Ordering::Relaxed);
        let head = self.ring.head.0.load(Ordering::Acquire);
        let free = cap.saturating_sub(tail.wrapping_sub(head));
        let count = items.len().min(free);
        if count == 0 {
            return 0;
        }
        let start = tail & self.ring.mask;
        let first = count.min(cap - start);
        let base = self.ring.buf.as_ptr().cast::<T>().cast_mut();
        // SAFETY: `count <= free`, so `[start..start+first)` and `[0..count-first)` are
        // disjoint from the unread region owned by `Consumer` and strictly within `buf`.
        unsafe {
            ptr::copy_nonoverlapping(items.as_ptr(), base.add(start), first);
            let rem = count - first;
            if rem > 0 {
                ptr::copy_nonoverlapping(items.as_ptr().add(first), base, rem);
            }
        }
        self.ring
            .tail
            .0
            .store(tail.wrapping_add(count), Ordering::Release);
        count
    }
}

impl<T: Copy> Consumer<T> {
    /// Drain all currently available elements into `dst`. Returns count drained.
    pub fn drain_into(&self, dst: &mut Vec<T>) -> usize {
        let cap = self.ring.buf.len();
        let head = self.ring.head.0.load(Ordering::Relaxed);
        let tail = self.ring.tail.0.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head);
        if avail == 0 {
            return 0;
        }
        let start = head & self.ring.mask;
        let first = avail.min(cap - start);
        let rem = avail - first;

        dst.reserve(avail);
        let old_len = dst.len();
        let base = self.ring.buf.as_ptr().cast::<T>();
        // SAFETY: `avail` items starting at `start` were published with Release ordering by
        // `Producer`, `dst` has reserved capacity for `avail` more items, and `T: Copy`.
        unsafe {
            let out_ptr = dst.as_mut_ptr().add(old_len);
            ptr::copy_nonoverlapping(base.add(start), out_ptr, first);
            if rem > 0 {
                ptr::copy_nonoverlapping(base, out_ptr.add(first), rem);
            }
            dst.set_len(old_len + avail);
        }
        self.ring
            .head
            .0
            .store(head.wrapping_add(avail), Ordering::Release);
        avail
    }

    /// Reclaim and reset this ring buffer for a new session if and only if its paired
    /// `Producer` has already been dropped (exclusive ownership verified via `Arc::get_mut`).
    pub fn try_recycle(mut self) -> Option<(Producer<T>, Consumer<T>)> {
        let ring = Arc::get_mut(&mut self.ring)?;
        *ring.head.0.get_mut() = 0;
        *ring.tail.0.get_mut() = 0;
        let producer = Producer {
            ring: Arc::clone(&self.ring),
        };
        Some((producer, self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraparound_preserves_exact_order() {
        let (tx, rx) = channel::<f32>(8);
        let mut out = Vec::new();
        for round in 0..10 {
            let base = (round * 5) as f32;
            let chunk = [base, base + 1.0, base + 2.0, base + 3.0, base + 4.0];
            assert_eq!(tx.push_slice(&chunk), 5);
            assert_eq!(rx.drain_into(&mut out), 5);
        }
        let expected: Vec<f32> = (0..50).map(|i| i as f32).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn overflow_never_blocks_or_corrupts() {
        let (tx, rx) = channel::<i16>(4);
        assert_eq!(tx.push_slice(&[1, 2, 3, 4, 5, 6]), 4);
        let mut out = Vec::new();
        assert_eq!(rx.drain_into(&mut out), 4);
        assert_eq!(out, vec![1, 2, 3, 4]);
    }

    #[test]
    fn try_recycle_requires_dropped_producer_and_resets_indices() {
        let (tx, rx) = channel::<f32>(8);
        assert_eq!(tx.push_slice(&[1.0, 2.0, 3.0]), 3);
        // Producer still alive -> cannot recycle.
        let rx_err = {
            let ring_ptr = Arc::as_ptr(&rx.ring);
            let res = rx.try_recycle();
            assert!(res.is_none());
            ring_ptr
        };
        let _ = rx_err;

        let (tx2, rx2) = channel::<f32>(8);
        assert_eq!(tx2.push_slice(&[9.0, 8.0, 7.0]), 3);
        drop(tx2);
        let (tx3, rx3) = rx2.try_recycle().expect("recycle after producer drop");
        let mut out = Vec::new();
        assert_eq!(rx3.drain_into(&mut out), 0, "stale samples must be cleared");
        assert_eq!(tx3.push_slice(&[4.0, 5.0]), 2);
        assert_eq!(rx3.drain_into(&mut out), 2);
        assert_eq!(out, vec![4.0, 5.0]);
    }
}
