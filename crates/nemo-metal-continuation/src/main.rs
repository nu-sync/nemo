use anyhow::{Context, Result, ensure};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Read, Write},
    mem::MaybeUninit,
    os::fd::{AsFd, AsRawFd},
    path::Path,
};

mod blocked_bank;
mod continuation;
mod terminal;

type Metal<T> = Retained<ProtocolObject<T>>;
type Buffer = Metal<dyn MTLBuffer>;

pub struct BankRef<'a> {
    blocked_experts: bool,
    device: &'a Metal<dyn MTLDevice>,
    blocks: &'a [u8],
    weights: &'a HashMap<String, Buffer>,
    packed: &'a HashMap<String, [Buffer; 3]>,
}

impl BankRef<'_> {
    fn audit(&self, phase: &str) {
        let unique = self
            .weights
            .values()
            .chain(self.packed.values().flatten())
            .map(|buffer| (Retained::as_ptr(buffer) as usize, buffer.length()))
            .collect::<HashMap<_, _>>();
        eprintln!(
            "[dual-bank] {phase} weights={} weight_bytes={} device_bytes={}",
            unique.len(),
            unique.values().sum::<usize>(),
            self.device.currentAllocatedSize()
        );
        let mut footprint = MaybeUninit::<libc::rusage_info_v4>::uninit();
        // Darwin initializes the full rusage struct when the process query returns success.
        unsafe {
            if libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                footprint.as_mut_ptr().cast(),
            ) == 0
            {
                let usage = footprint.assume_init();
                eprintln!(
                    "[dual-physical] {phase} footprint_bytes={} lifetime_peak_bytes={}",
                    usage.ri_phys_footprint, usage.ri_lifetime_max_phys_footprint
                );
            }
        }
    }

    fn check_handles(
        &self,
        weights: &HashMap<String, Buffer>,
        packed: &HashMap<String, [Buffer; 3]>,
    ) -> Result<()> {
        ensure!(
            self.weights.len() == weights.len() && self.packed.len() == packed.len(),
            "weight inventory length changed"
        );
        for (key, buffer) in self.weights {
            ensure!(
                Retained::as_ptr(buffer) == Retained::as_ptr(&weights[key]),
                "weight {key} copied"
            );
        }
        for (key, buffers) in self.packed {
            for (offset, buffer) in buffers.iter().enumerate() {
                ensure!(
                    Retained::as_ptr(buffer) == Retained::as_ptr(&packed[key][offset]),
                    "packed weight {key} buffer {offset} copied"
                );
            }
        }
        eprintln!(
            "[dual-bank] identical nvr1/nvr3 handles weight_count={} packed_count={}",
            weights.len(),
            3 * packed.len()
        );
        self.audit("continuation-attached");
        Ok(())
    }
}

const NVR1: u32 = 1;
const NVR3_START: u32 = 2;
const NVR3_REPAIR: u32 = 3;
const RELEASE_EOS: u32 = 4;
const RELEASE_FALLBACK: u32 = 5;
const RELEASE_CANCELED: u32 = 6;
const ROW_BYTES: usize = 5376;

#[derive(Default)]
struct Lease {
    generation: u64,
    active: bool,
}

impl Lease {
    fn begin(&mut self, generation: u64) -> Result<()> {
        ensure!(
            !self.active && generation > self.generation,
            "invalid lease start"
        );
        self.generation = generation;
        self.active = true;
        Ok(())
    }

    fn check(&self, generation: u64) -> Result<()> {
        ensure!(
            self.active && self.generation == generation,
            "stale continuation lease"
        );
        Ok(())
    }

    fn release(&mut self, generation: u64) -> Result<()> {
        self.check(generation)?;
        self.active = false;
        Ok(())
    }
}

fn serve(
    terminal: &terminal::Worker,
    mut continuation: Option<&mut continuation::Worker>,
) -> Result<()> {
    let input = File::from(io::stdin().as_fd().try_clone_to_owned()?);
    let mut rx = BufReader::new(input);
    let mut tx = io::stdout().lock();
    tx.write_all(b"NDB1")?;
    tx.flush()?;
    let mut lease = Lease::default();
    loop {
        if rx.buffer().is_empty() {
            terminal.wait(rx.get_ref().as_raw_fd())?;
        }
        let mut header = [0u8; 24];
        if rx.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        rx.read_exact(&mut header[1..])?;
        let word = |offset| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
        let (op, rows, heads, prefix) = (
            word(0),
            word(4) as usize,
            word(8) as usize,
            word(12) as usize,
        );
        let generation = u64::from_le_bytes(header[16..].try_into().unwrap());
        if matches!(op, RELEASE_EOS | RELEASE_FALLBACK | RELEASE_CANCELED) {
            ensure!(
                rows == 0 && heads == 0 && prefix == 0,
                "invalid release envelope"
            );
            lease.release(generation)?;
            continuation
                .as_deref_mut()
                .context("continuation disabled")?
                .release()?;
            eprintln!("[dual-lease] released op={op} generation={generation}");
            tx.write_all(b"DONE")?;
            tx.flush()?;
            continue;
        }
        ensure!(
            (1..=512).contains(&rows) && (1..=rows).contains(&heads) && prefix <= 512 - rows,
            "invalid scorer row counts"
        );
        let mut payload = vec![0; rows * ROW_BYTES];
        rx.read_exact(&mut payload)?;
        match op {
            NVR1 => {
                ensure!(
                    !lease.active && prefix == 0 && generation == 0,
                    "invalid terminal lease"
                );
                tx.write_all(&terminal.score(&payload, rows, heads)?)?;
            }
            NVR3_START | NVR3_REPAIR => {
                if op == NVR3_START {
                    ensure!(prefix == 0, "invalid continuation start");
                    lease.begin(generation)?;
                } else {
                    ensure!(prefix > 0, "invalid continuation repair");
                    lease.check(generation)?;
                }
                continuation
                    .as_deref_mut()
                    .context("continuation disabled")?
                    .score(&payload, rows, heads, prefix, &mut tx)?;
            }
            _ => anyhow::bail!("unknown proof protocol op"),
        }
        tx.flush()?;
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("expected prepared target weights")?;
    let mode = args.next();
    let terminal_only = mode.as_deref().is_some_and(|arg| arg == "--terminal-only");
    let prime_first = terminal_only || mode.as_deref().is_some_and(|arg| arg == "--prime-first");
    ensure!(mode.is_none() || prime_first, "unexpected proof flag");
    let path = Path::new(&path);
    let terminal = terminal::Worker::new(path)?;
    let bank = terminal.bank();
    bank.audit("terminal-prefix-ready");
    if prime_first {
        terminal.prime()?;
        bank.audit("terminal-primed");
    }
    if terminal_only {
        return serve(&terminal, None);
    }
    let mut continuation = continuation::Worker::new(path, &bank)?;
    terminal.share_residency(continuation.queue());
    let result = (|| {
        continuation.prepare()?;
        bank.audit("continuation-prefix-ready");
        if !prime_first {
            terminal.prime()?;
            bank.audit("terminal-primed");
        }
        bank.audit("mixed-ready");
        serve(&terminal, Some(&mut continuation))
    })();
    terminal.remove_residency(continuation.queue());
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_generation_cannot_be_replayed() {
        let mut lease = Lease::default();
        assert!(lease.begin(0).is_err());
        lease.begin(1).unwrap();
        assert!(lease.check(2).is_err());
        assert!(lease.begin(2).is_err());
        lease.release(1).unwrap();
        assert!(lease.check(1).is_err());
        assert!(lease.begin(1).is_err());
        lease.begin(2).unwrap();
        lease.release(2).unwrap();
    }
}
