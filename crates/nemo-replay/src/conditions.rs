//! What the Mac gave the engine while a clip played: clock, core type, kernel time and the
//! cores other programs kept busy. Read from outside the engine, without root.

use serde::Serialize;

const RUSAGE_INFO_V6: libc::c_int = 6;
const PROCESSOR_CPU_LOAD_INFO: libc::c_int = 2;
const IDLE: usize = 2;

#[repr(C)]
struct Timebase {
    numer: u32,
    denom: u32,
}

unsafe extern "C" {
    fn mach_timebase_info(info: *mut Timebase) -> libc::c_int;
    fn mach_host_self() -> u32;
    fn host_processor_info(
        host: u32,
        flavor: libc::c_int,
        cpus: *mut u32,
        info: *mut *mut u32,
        info_count: *mut u32,
    ) -> libc::c_int;
    fn vm_deallocate(task: u32, address: usize, size: usize) -> libc::c_int;
    static mach_task_self_: u32;
}

/// Counters of one process since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ProcessCounters {
    cpu_ms: f64,
    kernel_ms: f64,
    fastest_core_ms: f64,
    cycles: f64,
}

impl ProcessCounters {
    fn read(pid: u32) -> Option<Self> {
        // `rusage_info_v6`: a 16-byte UUID, then 64-bit counters. The indices below count from
        // the UUID's first half. Times are in Mach ticks.
        let mut slots = [0u64; 80];
        let rc =
            unsafe { libc::proc_pid_rusage(pid as i32, RUSAGE_INFO_V6, slots.as_mut_ptr().cast()) };
        let mut timebase = Timebase { numer: 0, denom: 0 };
        if rc != 0 || unsafe { mach_timebase_info(&mut timebase) } != 0 || timebase.denom == 0 {
            return None;
        }
        let tick_ms = f64::from(timebase.numer) / f64::from(timebase.denom) / 1e6;
        let ms = |slot: usize| slots[slot] as f64 * tick_ms;
        Some(Self {
            cpu_ms: ms(2) + ms(3),
            kernel_ms: ms(3),
            fastest_core_ms: ms(38) + ms(39),
            cycles: slots[32] as f64,
        })
    }

    fn since(self, earlier: Self) -> Self {
        Self {
            cpu_ms: self.cpu_ms - earlier.cpu_ms,
            kernel_ms: self.kernel_ms - earlier.kernel_ms,
            fastest_core_ms: self.fastest_core_ms - earlier.fastest_core_ms,
            cycles: self.cycles - earlier.cycles,
        }
    }
}

/// Engine processor use over one window.
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct EngineUse {
    pub cpu_ms: f64,
    pub kernel_ms: f64,
    /// Average clock while the engine ran. None when it did no work, and on a virtual Mac,
    /// which does not count cycles.
    pub ghz: Option<f64>,
    /// Share of its processor time on the fastest cores (Super on M5, Performance before).
    pub fastest_core_share: Option<f64>,
}

impl From<ProcessCounters> for EngineUse {
    fn from(used: ProcessCounters) -> Self {
        let ratio = |part: f64| (used.cpu_ms > 0.0).then(|| part / used.cpu_ms);
        Self {
            cpu_ms: used.cpu_ms,
            kernel_ms: used.kernel_ms,
            ghz: ratio(used.cycles / 1e6).filter(|ghz| *ghz > 0.0),
            fastest_core_share: ratio(used.fastest_core_ms),
        }
    }
}

/// Cores that programs other than the engine and this client kept busy, on average.
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct OtherLoad {
    pub fastest_cores: usize,
    pub fastest_busy: f64,
    pub other_cores: usize,
    pub other_busy: f64,
}

impl OtherLoad {
    /// `ours_*` is the engine's and client's own processor time in the same window.
    fn new(
        before: &[[u32; 4]],
        after: &[[u32; 4]],
        fastest_cores: usize,
        window_ms: f64,
        ours: ProcessCounters,
    ) -> Option<Self> {
        if before.len() != after.len() || before.len() < fastest_cores || window_ms <= 0.0 {
            return None;
        }
        // The kernel lists the fastest cores last.
        let other_cores = before.len() - fastest_cores;
        let busy: Vec<f64> = before.iter().zip(after).map(busy_share).collect();
        let ours_other = (ours.cpu_ms - ours.fastest_core_ms) / window_ms;
        let ours_fastest = ours.fastest_core_ms / window_ms;
        Some(Self {
            fastest_cores,
            fastest_busy: (busy[other_cores..].iter().sum::<f64>() - ours_fastest).max(0.0),
            other_cores,
            other_busy: (busy[..other_cores].iter().sum::<f64>() - ours_other).max(0.0),
        })
    }
}

fn busy_share((before, after): (&[u32; 4], &[u32; 4])) -> f64 {
    let ticks: [u32; 4] = std::array::from_fn(|state| after[state].wrapping_sub(before[state]));
    let total: f64 = ticks.iter().map(|&t| f64::from(t)).sum();
    if total == 0.0 {
        0.0
    } else {
        1.0 - f64::from(ticks[IDLE]) / total
    }
}

fn core_ticks() -> Vec<[u32; 4]> {
    let (mut cpus, mut info, mut count) = (0u32, std::ptr::null_mut(), 0u32);
    unsafe {
        let rc = host_processor_info(
            mach_host_self(),
            PROCESSOR_CPU_LOAD_INFO,
            &mut cpus,
            &mut info,
            &mut count,
        );
        if rc != 0 || info.is_null() {
            return Vec::new();
        }
        let ticks = std::slice::from_raw_parts(info, count as usize)
            .chunks_exact(4)
            .map(|cpu| [cpu[0], cpu[1], cpu[2], cpu[3]])
            .collect();
        vm_deallocate(
            mach_task_self_,
            info as usize,
            count as usize * size_of::<u32>(),
        );
        ticks
    }
}

fn fastest_core_count() -> usize {
    sysctl(c"hw.perflevel0.logicalcpu").max(0) as usize
}

/// A whole-number system setting, or 0 when this Mac does not have it.
fn sysctl(name: &std::ffi::CStr) -> libc::c_int {
    let mut value: libc::c_int = 0;
    let mut size = size_of::<libc::c_int>();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut libc::c_int).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { value } else { 0 }
}

#[derive(Debug, Clone, Serialize)]
pub struct Conditions {
    /// Engine use from the first audio until Stop, and from Stop until the text.
    pub recording: EngineUse,
    pub stop: EngineUse,
    pub other_load: Option<OtherLoad>,
}

/// Counters at the start of a clip, then at Stop.
pub struct Watch {
    engine_pid: u32,
    started: std::time::Instant,
    cores: Vec<[u32; 4]>,
    engine: ProcessCounters,
    client: ProcessCounters,
}

pub struct AtStop {
    engine_pid: u32,
    engine: ProcessCounters,
    recording: EngineUse,
    other_load: Option<OtherLoad>,
}

impl Watch {
    pub fn start(engine_pid: u32) -> Option<Self> {
        Some(Self {
            engine_pid,
            started: std::time::Instant::now(),
            cores: core_ticks(),
            engine: ProcessCounters::read(engine_pid)?,
            client: ProcessCounters::read(std::process::id())?,
        })
    }

    /// Call just before the Stop clock starts.
    pub fn stop(self) -> Option<AtStop> {
        let engine = ProcessCounters::read(self.engine_pid)?;
        let client = ProcessCounters::read(std::process::id())?.since(self.client);
        let used = engine.since(self.engine);
        let ours = ProcessCounters {
            cpu_ms: used.cpu_ms + client.cpu_ms,
            fastest_core_ms: used.fastest_core_ms + client.fastest_core_ms,
            ..used
        };
        Some(AtStop {
            engine_pid: self.engine_pid,
            engine,
            recording: used.into(),
            other_load: OtherLoad::new(
                &self.cores,
                &core_ticks(),
                fastest_core_count(),
                self.started.elapsed().as_secs_f64() * 1000.0,
                ours,
            ),
        })
    }
}

impl AtStop {
    /// Call after the Stop clock was read.
    pub fn finish(self) -> Option<Conditions> {
        let engine = ProcessCounters::read(self.engine_pid)?;
        Some(Conditions {
            recording: self.recording,
            stop: engine.since(self.engine).into(),
            other_load: self.other_load,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn reads_the_processor_time_of_a_thread_that_is_still_running() {
        let before = ProcessCounters::read(std::process::id()).unwrap();
        let spin = Instant::now();
        while spin.elapsed() < Duration::from_millis(30) {
            std::hint::spin_loop();
        }
        let used: EngineUse = ProcessCounters::read(std::process::id())
            .unwrap()
            .since(before)
            .into();
        // A loaded Mac may take the processor away, but never all of it.
        assert!(used.cpu_ms > 3.0, "{used:?}");
        match used.ghz {
            Some(ghz) => assert!((0.3..8.0).contains(&ghz), "{used:?}"),
            None => assert_eq!(sysctl(c"kern.hv_vmm_present"), 1, "{used:?}"),
        }
        assert!((0.0..=1.0).contains(&used.fastest_core_share.unwrap()));
    }

    #[test]
    fn an_idle_window_has_no_clock() {
        let idle: EngineUse = ProcessCounters::default().into();
        assert_eq!((idle.ghz, idle.fastest_core_share), (None, None));
    }

    #[test]
    fn other_load_leaves_out_our_own_work_and_splits_core_types() {
        // Two slower cores, then one fast core, over 1 s. Ticks: user, system, idle, nice.
        let before = [[0, 0, 0, 0], [u32::MAX, 0, 0, 0], [5, 5, 5, 0]];
        let after = [[50, 50, 0, 0], [49, 0, 50, 0], [5, 5, 105, 0]];
        let ours = ProcessCounters {
            cpu_ms: 400.0,
            fastest_core_ms: 100.0,
            ..Default::default()
        };
        let load = OtherLoad::new(&before, &after, 1, 1000.0, ours).unwrap();
        assert_eq!((load.other_cores, load.fastest_cores), (2, 1));
        assert!((load.other_busy - 1.2).abs() < 1e-9, "{load:?}");
        assert_eq!(load.fastest_busy, 0.0);
        assert!(OtherLoad::new(&before[..1], &after, 1, 1000.0, ours).is_none());
    }

    #[test]
    fn a_clip_is_watched_from_start_to_text() {
        let pid = std::process::id();
        let watch = Watch::start(pid).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        let conditions = watch.stop().unwrap().finish().unwrap();
        let load = conditions.other_load.unwrap();
        assert!(load.fastest_cores > 0 && load.other_busy <= load.other_cores as f64);
    }
}
