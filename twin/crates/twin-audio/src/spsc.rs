//! Wait-free Single-Producer Single-Consumer (SPSC) audio ring buffer.
//!
//! The CoreAudio real-time callback owns `Producer` (zero locks, zero heap allocations);
//! the persistent audio worker owns `Consumer`.

use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Ring<T> {
    buf: Box<[UnsafeCell<T>]>,
    mask: usize,
    head: AtomicUsize, // Consumer read index
    tail: AtomicUsize, // Producer write index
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
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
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
        let tail = self.ring.tail.load(Ordering::Relaxed);
        let head = self.ring.head.load(Ordering::Acquire);
        let free = cap.saturating_sub(tail.wrapping_sub(head));
        let count = items.len().min(free);
        for (i, &val) in items[..count].iter().enumerate() {
            let slot = tail.wrapping_add(i) & self.ring.mask;
            unsafe {
                *self.ring.buf[slot].get() = val;
            }
        }
        self.ring
            .tail
            .store(tail.wrapping_add(count), Ordering::Release);
        count
    }
}

impl<T: Copy> Consumer<T> {
    /// Drain all currently available elements into `dst`. Returns count drained.
    pub fn drain_into(&self, dst: &mut Vec<T>) -> usize {
        let head = self.ring.head.load(Ordering::Relaxed);
        let tail = self.ring.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head);
        dst.reserve(avail);
        for i in 0..avail {
            let slot = head.wrapping_add(i) & self.ring.mask;
            let val = unsafe { *self.ring.buf[slot].get() };
            dst.push(val);
        }
        self.ring
            .head
            .store(head.wrapping_add(avail), Ordering::Release);
        avail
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
}
