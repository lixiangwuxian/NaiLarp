//! Host CPU topology and thread placement masks shared by `larp-hle` and
//! `larp-gpu`.
//!
//! Reads `LARP_CORES` once (`fast`, `title`, `free`; default `fast`) and
//! queries the host's core classes and L3 cache domains (group 0) to select:
//! - [`PlacementMasks::primary`]: the better cores (largest L3 cache / fastest
//!   core class) for title threads and frame threads in `LARP_CORES=fast`.
//! - [`PlacementMasks::background`]: the non-primary L3 cache domain(s) on
//!   multi-CCD / multi-L3 hosts (e.g. CCD1 `16-31` on a dual-CCD Ryzen 9
//!   7950X3D whose primary 3D V-Cache CCD0 is `0-15`), so bulk storage
//!   decompression and texture detiling workers stay off the primary CCD's
//!   cache and SMT siblings. `None` on single-CCD / single-L3 hosts, when
//!   `LARP_CORES` is `title` or `free`, or when the process affinity mask
//!   leaves no usable secondary L3 domain.

use std::ffi::OsStr;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Processors the console gives a title, numbered from 0.
pub const CONSOLE_PROCESSORS: usize = 14;

/// Minimum logical processors required in a secondary L3 domain before bulk
/// background worker pools are pinned to it (avoids serializing worker pools
/// onto a degenerate 1-thread mask if the user externally constrained process
/// affinity).
const MIN_BACKGROUND_PROCESSORS: u32 = 2;

/// What `LARP_CORES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoresMode {
    Fast,
    Title,
    Free,
}

/// Why the host cannot describe its cores in a single processor group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// Affinity masks selected for this process (both strictly inside the
/// process's own affinity mask).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementMasks {
    /// Primary affinity mask (title + frame threads).
    pub primary: Option<usize>,
    /// Secondary-CCD affinity mask (bulk background streaming/detiling
    /// workers), strictly disjoint from `primary` and set only when the host
    /// exposes multiple L3 cache domains.
    pub background: Option<usize>,
}

/// `LARP_CORES` (`fast`, `title` or `free`), read via [`crate::switch::word_in`]:
/// anything else is [`CoresMode::Fast`].
pub fn parse_cores_mode(value: Option<&OsStr>) -> CoresMode {
    match crate::switch::word_in("LARP_CORES", value, &["fast", "title", "free"]) {
        Some("title") => CoresMode::Title,
        Some("free") => CoresMode::Free,
        _ => CoresMode::Fast,
    }
}

/// The `LARP_CORES` mode, read once and cached.
pub fn cores_mode() -> CoresMode {
    static MODE: OnceLock<CoresMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_cores_mode(std::env::var_os("LARP_CORES").as_deref());
        if mode == CoresMode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// The processors of `mask` as compact text: `"8-12"`, `"0-7, 13"`.
pub fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first {
            format!("{first}")
        } else {
            format!("{first}-{}", n - 1)
        });
    }
    out.join(", ")
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. Pick the lowest-numbered domain only
/// when it can provide all console processors; otherwise preserve the union.
pub fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// Pure topology selection for primary and secondary-CCD affinity masks.
///
/// - `mode`: parsed `LARP_CORES` setting; non-`Fast` modes disable both masks.
/// - `cores`: `(efficiency_class, logical_processor_mask)` for each group-0 core.
/// - `l3_caches`: `(l3_size_bytes, logical_processor_mask)` for each group-0 L3 cache.
/// - `allowed`: the process's own affinity mask.
pub fn select_masks(
    mode: CoresMode,
    cores: &[(u8, u64)],
    l3_caches: &[(u64, u64)],
    allowed: u64,
) -> PlacementMasks {
    if mode != CoresMode::Fast || allowed == 0 {
        return PlacementMasks::default();
    }
    let Some(fastest) = cores.iter().map(|&(class, _)| class).max() else {
        return PlacementMasks::default();
    };
    let all_cores = cores.iter().fold(0u64, |all, &(_, mask)| all | mask);
    let fast = cores
        .iter()
        .filter(|&&(class, _)| class == fastest)
        .fold(0u64, |all, &(_, mask)| all | mask);
    let under = largest_cache_mask(l3_caches, fast);
    let primary_raw = if under & fast != 0 { under & fast } else { fast };
    let primary = primary_raw & allowed;
    if primary == 0 || primary == allowed {
        return PlacementMasks::default();
    }
    // Secondary-CCD offload targets only L3 cache domains completely disjoint
    // from `primary_raw`. Single-CCD CPUs and single-L3 hybrid CPUs (e.g. P+E
    // cores sharing one L3 ring) have no disjoint L3 domain and stay `None`.
    let secondary_raw = l3_caches
        .iter()
        .map(|&(_, mask)| mask & all_cores)
        .filter(|&mask| mask != 0 && mask & primary_raw == 0)
        .fold(0u64, |all, mask| all | mask);
    let secondary = secondary_raw & allowed;
    let background = (secondary != 0
        && secondary != allowed
        && secondary.count_ones() >= MIN_BACKGROUND_PROCESSORS)
        .then_some(secondary as usize);
    PlacementMasks {
        primary: Some(primary as usize),
        background,
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;

    use super::NoCores;

    /// `RelationProcessorCore`.
    const CORE: u32 = 0;
    /// `RelationCache`.
    const CACHE: u32 = 2;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentThreadId() -> u32;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_affinity_mask: *mut usize,
            system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(thread: *mut c_void, thread_affinity_mask: usize) -> usize;
        fn SetThreadIdealProcessor(thread: *mut c_void, dw_ideal_processor: u32) -> u32;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
    }

    /// The `n` bytes of `bytes` at `at` as a little-endian unsigned integer.
    fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
        bytes[at..at + n]
            .iter()
            .rev()
            .fold(0u64, |v, &b| v << 8 | u64::from(b))
    }

    /// The host's description of itself by `relation`
    /// (`GetLogicalProcessorInformationEx`): of each entry, its raw bytes.
    fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
        let mut len = 0u32;
        // SAFETY: null buffer with length 0 queries the required buffer size.
        unsafe {
            GetLogicalProcessorInformationEx(relation, std::ptr::null_mut(), &mut len);
        }
        // In 8-byte words: the entries hold 8-byte affinity masks.
        let mut words = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: `words` is 8-byte aligned and holds at least `len` bytes.
        let ok = len != 0
            && unsafe {
                GetLogicalProcessorInformationEx(relation, words.as_mut_ptr().cast(), &mut len)
            } != 0;
        if !ok {
            return None;
        }
        let bytes: Vec<u8> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take(len as usize)
            .collect();
        let mut entries = Vec::new();
        let mut at = 0;
        while at + 8 <= bytes.len() {
            let size = word(&bytes, at + 4, 4) as usize;
            if size < 8 || at + size > bytes.len() {
                return None;
            }
            if word(&bytes, at, 4) as u32 == relation {
                entries.push(bytes[at..at + size].to_vec());
            }
            at += size;
        }
        Some(entries)
    }

    /// The host's group-0 cores: `(efficiency_class, logical_processor_mask)`.
    pub(super) fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
        /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
        /// relationship and size, flags, efficiency class, 20 reserved bytes,
        /// the group count at 30, the group's mask at 32 and its number at 40.
        const ENTRY: usize = 48;
        let mut found = Vec::new();
        for entry in described(CORE).ok_or(NoCores::NotTold)? {
            if entry.len() < ENTRY {
                return Err(NoCores::NotTold);
            }
            if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
                return Err(NoCores::Groups);
            }
            found.push((entry[9], word(&entry, 32, 8)));
        }
        Ok(found)
    }

    /// The host's group-0 L3 caches: `(size_bytes, logical_processor_mask)`.
    pub(super) fn l3_caches() -> Vec<(u64, u64)> {
        /// A cache's entry: its level at 8, its size at 12, its processors'
        /// mask at 40 and their group at 48.
        const ENTRY: usize = 56;
        described(CACHE)
            .unwrap_or_default()
            .iter()
            .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
            .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
            .collect()
    }

    /// The process's own affinity mask.
    pub(super) fn process_affinity_mask() -> Option<u64> {
        let (mut allowed, mut system) = (0usize, 0usize);
        // SAFETY: `GetCurrentProcess()` returns a valid pseudo-handle; output pointers are valid.
        let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) };
        (ok != 0).then_some(allowed as u64)
    }

    /// Sets the calling thread's affinity to `mask`; returns `true` if Windows accepted it.
    pub(super) fn set_current_thread_affinity(mask: usize) -> bool {
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and `mask`
        // is a non-empty subset of the process affinity mask.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }

    /// Sets the calling thread's ideal processor to `cpu`.
    pub(super) fn set_current_thread_ideal_processor(cpu: u32) {
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle.
        unsafe {
            let _ = SetThreadIdealProcessor(GetCurrentThread(), cpu);
        }
    }

    /// Sets the calling thread's Win32 relative priority (`-2..=2`).
    pub(super) fn set_current_thread_priority(priority: i32) -> bool {
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
    }

    /// Returns the calling thread's Win32 thread ID.
    pub(super) fn current_thread_id() -> u32 {
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        unsafe { GetCurrentThreadId() }
    }
}

#[cfg(not(windows))]
mod os {
    use super::NoCores;

    pub(super) fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
        Err(NoCores::NotTold)
    }

    pub(super) fn l3_caches() -> Vec<(u64, u64)> {
        Vec::new()
    }

    pub(super) fn process_affinity_mask() -> Option<u64> {
        None
    }

    pub(super) fn set_current_thread_affinity(_mask: usize) -> bool {
        false
    }

    pub(super) fn set_current_thread_ideal_processor(_cpu: u32) {}

    pub(super) fn set_current_thread_priority(_priority: i32) -> bool {
        false
    }

    pub(super) fn current_thread_id() -> u32 {
        0
    }
}

/// The host's group-0 cores: `(efficiency_class, logical_processor_mask)`.
pub fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    os::classed_cores()
}

/// The process's allowed logical-processor affinity mask, if available.
pub fn process_affinity_mask() -> Option<u64> {
    os::process_affinity_mask()
}

/// Computes and caches the process's primary and secondary-CCD placement masks.
pub fn masks() -> PlacementMasks {
    static MASKS: OnceLock<PlacementMasks> = OnceLock::new();
    *MASKS.get_or_init(|| {
        let mode = cores_mode();
        if mode != CoresMode::Fast {
            return PlacementMasks::default();
        }
        let Some(allowed) = os::process_affinity_mask() else {
            tracing::warn!(
                "thread placement: the host would not say the process's processors; nothing is bound"
            );
            return PlacementMasks::default();
        };
        let Ok(cores) = os::classed_cores() else {
            tracing::info!(
                "thread placement: the host does not describe its cores in one group; nothing is bound"
            );
            return PlacementMasks::default();
        };
        let caches = os::l3_caches();
        let chosen = select_masks(mode, &cores, &caches, allowed);
        match (chosen.primary, chosen.background) {
            (Some(primary), Some(background)) => {
                tracing::info!(
                    bound = listed(primary as u64),
                    background = listed(background as u64),
                    free = listed(allowed),
                    "thread placement: the title's threads and the layer's frame threads are bound to the \
                     primary L3 domain; bulk storage and texture detiling workers are offloaded to the \
                     secondary L3 domain; every other thread runs on all of the process's processors"
                );
            }
            (Some(primary), None) => {
                tracing::info!(
                    bound = listed(primary as u64),
                    free = listed(allowed),
                    "thread placement: the title's threads and the layer's frame threads are bound to the \
                     host's better cores as each starts; every other thread (pipeline compiles, the layer's \
                     writers, storage and XMA, the host libraries' threads) runs on all of the process's processors"
                );
            }
            (None, _) => {
                tracing::info!(
                    processors = listed(allowed),
                    "thread placement: the host's cores are all alike to the process; nothing is bound"
                );
            }
        }
        chosen
    })
}

/// Background threads bound to the secondary L3 domain, and binds the host refused.
static BACKGROUND_THREADS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Applies `mask` via `set_affinity`, updating counters and logging once on refusal.
fn bind_mask_with(
    mask: usize,
    bound_counter: &AtomicU64,
    refused_counter: &AtomicU64,
    set_affinity: impl FnOnce(usize) -> bool,
) -> bool {
    if set_affinity(mask) {
        bound_counter.fetch_add(1, Relaxed);
        true
    } else {
        if refused_counter.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                background = listed(mask as u64),
                "thread placement: the host refused to bind a background thread; it runs on all of the process's processors"
            );
        }
        false
    }
}

/// Win32 `THREAD_PRIORITY_BELOW_NORMAL` (-1, keeps bulk streaming/detiling
/// workers below `NORMAL` RAGE Pool 0 Sim / Pool 1 DrawPacket workers on the
/// secondary CCD so bulk background work never starves simulation threads).
const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
/// Win32 `THREAD_PRIORITY_NORMAL` (0).
const THREAD_PRIORITY_NORMAL: i32 = 0;
/// Win32 `THREAD_PRIORITY_ABOVE_NORMAL` (+1, preempts `NORMAL` RAGE workers on
/// CCD1 with zero delay).
const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

/// Secondary CCD / L3 domain masks (`masks().background`).
///
/// All secondary-CCD threads share the FULL secondary CCD affinity mask
/// (e.g. `0xFFFF_0000` = all 8 physical cores `16..31` on 7950X3D) so RAGE
/// Pool 0 (Sim) + Pool 1 (DrawPacket) never starve on a 6-core subset;
/// latency isolation for `larp-emit`, `larp-present`, and Audio (`Pool 3`) is
/// enforced via `THREAD_PRIORITY_ABOVE_NORMAL` (`+1`) and disjoint odd-SMT
/// ideal processors (`[17, 19, 21, 23, 25, 27, 29, 31]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecondaryPartition {
    /// Full secondary CCD mask for GPU runtime threads (`larp-emit`,
    /// `larp-present`, `larp-land`, `larp-relay`, `larp-late-wait`).
    pub reserved: Option<usize>,
    /// Full secondary CCD mask for unified RAGE Pool 0 (Sim) + Pool 1
    /// (DrawPacket) workers and bulk background workers.
    pub workers: Option<usize>,
}

/// Maps `background` to the unified full-CCD [`SecondaryPartition`], reclaiming
/// all physical cores of the secondary CCD for RAGE Pool 0 + Pool 1 while
/// keeping GPU runtime/background/audio threads separated by priority and odd
/// SMT-sibling ideal processors.
pub fn split_secondary_cores(_cores: &[(u8, u64)], background: u64) -> SecondaryPartition {
    if background == 0 {
        return SecondaryPartition { reserved: None, workers: None };
    }
    let full = background as usize;
    SecondaryPartition {
        reserved: Some(full),
        workers: Some(full),
    }
}

/// Returns `true` when `LARP_CORES=fast` is active and the host exposes a
/// disjoint secondary L3 / CCD domain (e.g. CCD1 on a dual-CCD Ryzen 9
/// 7950X3D/9950X3D/7900X3D/7950X).
pub fn is_dual_ccd() -> bool {
    masks().background.is_some()
}

/// Number of logical processors in the secondary L3 / CCD domain (`masks().background`),
/// or `None` on single-CCD / single-L3 hosts or when `LARP_CORES` disables placement.
pub fn background_logical_count() -> Option<usize> {
    masks().background.map(|m| m.count_ones() as usize)
}

/// Cached secondary-CCD masks (both equal to `masks().background` on dual-CCD
/// hosts, `None` on single-CCD hosts).
pub fn secondary_partition() -> SecondaryPartition {
    static PARTITION: OnceLock<SecondaryPartition> = OnceLock::new();
    *PARTITION.get_or_init(|| {
        let Some(background) = masks().background else {
            return SecondaryPartition { reserved: None, workers: None };
        };
        let cores = os::classed_cores().unwrap_or_default();
        split_secondary_cores(&cores, background as u64)
    })
}

/// Full secondary CCD affinity mask (`0xFFFF_0000` = CPUs `16..31` on 7950X3D)
/// for GPU runtime threads (`larp-emit`, `larp-present`, `larp-land`,
/// `larp-relay`, `larp-late-wait`).
pub fn secondary_reserved_mask() -> Option<usize> {
    secondary_partition().reserved
}

/// Full secondary CCD affinity mask (`0xFFFF_0000` = CPUs `16..31` on 7950X3D)
/// for unified RAGE Pool 0 (Sim) + Pool 1 (DrawPacket) workers and bulk
/// background workers. `None` on single-CCD hosts.
pub fn secondary_worker_mask() -> Option<usize> {
    secondary_partition().workers
}

/// Placement role for threads calling [`bind_background_thread`].
///
/// On dual-CCD hosts (e.g. Ryzen 9 7950X3D), RAGE Pool 0 (Sim) + Pool 1
/// (DrawPacket) occupy the 8 physical cores of CCD1 (`~7.3` cores) while
/// CCD0's 8 3D V-Cache cores hold `MainRender` + `8 Subrender` (`~2.8` cores,
/// >60% idle). Placing GPU-runtime threads (`larp-emit`, `larp-present`,
/// `larp-land`, `larp-relay`, `larp-late-wait`), `XMA`, and `Audio` on CCD0
/// odd SMT slots `[3, 5, 7, 9, 11, 13]` achieves both:
/// - **Zero `ABOVE_NORMAL` (+1) preemption on CCD1**, letting `8 Sim + 5 DP`
///   fit cleanly inside 8 dedicated 5.7 GHz cores;
/// - **Same-L3 V-Cache locality** between `Subrender`/`MainRender` and
///   `larp-emit`/`larp-land` (eliminating cross-CCD cache snoops on every
///   `HostList` and deferred transient heap batch).
/// Bulk background workers (`dstorage`, `texevents`, pipeline compile) stay
/// on CCD1 odd SMT slots at below-normal / normal priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackgroundRole {
    /// `larp-emit`: CCD0 (`masks().primary`), `ABOVE_NORMAL` (+1), ideal `primary_smt[1]` (`3`).
    RuntimeEmit,
    /// `larp-present`: CCD0 (`masks().primary`), `ABOVE_NORMAL` (+1), ideal `primary_smt[2]` (`5`).
    RuntimePresent,
    /// `larp-land`: CCD0 (`masks().primary`), `NORMAL` (0), ideal `primary_smt[3]` (`7`).
    RuntimeLand,
    /// `larp-relay`: CCD0 (`masks().primary`), `NORMAL` (0), ideal `primary_smt[4]` (`9`).
    RuntimeRelay,
    /// `larp-late-wait`: CCD0 (`masks().primary`), `NORMAL` (0), ideal `primary_smt[5]` (`11`).
    RuntimeLateWait,
    /// `larp XMA decoder`: CCD0 (`masks().primary`), `NORMAL` (0), ideal `primary_smt[5]` (`11`).
    RuntimeXma,
    /// Unnamed title thread (Pool 3 Audio via `apu.rs`): CCD0 (`masks().primary`),
    /// ideal `primary_smt[len - 2]` (`13`); `apu.rs` promotes to `ABOVE_NORMAL` (+1).
    AudioOrUnnamed,
    /// Bulk background workers (`dstorage`, texture detiling, pipeline compile):
    /// full CCD1 (`masks().background`), round-robin odd SMT ideal CPUs `[17..=31]`.
    BulkWorker,
}

fn classify_background_thread(name: Option<&str>) -> BackgroundRole {
    match name {
        Some("larp-emit") => BackgroundRole::RuntimeEmit,
        Some("larp-present") => BackgroundRole::RuntimePresent,
        Some("larp-land") => BackgroundRole::RuntimeLand,
        Some("larp-relay") => BackgroundRole::RuntimeRelay,
        Some("larp-late-wait") => BackgroundRole::RuntimeLateWait,
        Some("larp XMA decoder") => BackgroundRole::RuntimeXma,
        None => BackgroundRole::AudioOrUnnamed,
        Some(_) => BackgroundRole::BulkWorker,
    }
}

/// Returns `true` when `role` should be placed on the primary (3D V-Cache) CCD
/// on dual-CCD hosts to keep CCD1 free of `ABOVE_NORMAL` preemptors and share
/// CCD0 L3 with `Subrender`/`MainRender`.
fn role_prefers_primary_on_dual_ccd(role: BackgroundRole) -> bool {
    !matches!(role, BackgroundRole::BulkWorker)
}

/// Selects the fixed odd-SMT ideal CPU on CCD0 (`primary_smt`, e.g.
/// `[1, 3, 5, 7, 9, 11, 13, 15]` on 7950X3D) for latency-sensitive runtime and
/// audio roles, leaving slot `0` (`1`) for `MainRender` and the last slot (`15`)
/// for `title-main`. Returns `None` for [`BackgroundRole::BulkWorker`].
fn fixed_background_role_ideal(role: BackgroundRole, primary_smt: &[u32]) -> Option<u32> {
    let n = primary_smt.len();
    if n == 0 {
        return None;
    }
    match role {
        BackgroundRole::RuntimeEmit => Some(primary_smt[1 % n]),      // 3 (core 1)
        BackgroundRole::RuntimePresent => Some(primary_smt[2 % n]),   // 5 (core 2)
        BackgroundRole::RuntimeLand => Some(primary_smt[3 % n]),      // 7 (core 3)
        BackgroundRole::RuntimeRelay => Some(primary_smt[4 % n]),     // 9 (core 4)
        BackgroundRole::RuntimeLateWait | BackgroundRole::RuntimeXma => {
            Some(primary_smt[5 % n])                                  // 11 (core 5)
        }
        BackgroundRole::AudioOrUnnamed => Some(primary_smt[n.saturating_sub(2)]), // 13 (core 6)
        BackgroundRole::BulkWorker => None,
    }
}

/// Returns the Win32 relative thread priority to apply for `role` on dual-CCD
/// hosts, or `None` to leave the thread's existing priority untouched.
///
/// - `RuntimeEmit` / `RuntimePresent`: `THREAD_PRIORITY_ABOVE_NORMAL` (+1)
/// - `BulkWorker` (`dstorage`, `larp-textures`, `larp-mips-ahead`, pipeline
///   compile): `THREAD_PRIORITY_BELOW_NORMAL` (-1) so bulk workers sharing
///   CCD1 never starve the `NORMAL` (0) RAGE Pool 0 Sim workers.
fn background_role_priority(role: BackgroundRole) -> Option<i32> {
    match role {
        BackgroundRole::RuntimeEmit | BackgroundRole::RuntimePresent => {
            Some(THREAD_PRIORITY_ABOVE_NORMAL)
        }
        BackgroundRole::BulkWorker => Some(THREAD_PRIORITY_BELOW_NORMAL),
        BackgroundRole::RuntimeLand
        | BackgroundRole::RuntimeRelay
        | BackgroundRole::RuntimeLateWait
        | BackgroundRole::RuntimeXma
        | BackgroundRole::AudioOrUnnamed => None,
    }
}

/// Returns the Win32 relative thread priority to apply on single-CCD hosts
/// (where `masks().background` is `None`), or `None` to leave the thread's
/// priority untouched.
///
/// - `larp-emit` / `larp-present`: `THREAD_PRIORITY_ABOVE_NORMAL` (+1) so
///   GPU command submission and presentation never starve behind `ABOVE_NORMAL`
///   subrender threads or `NORMAL` streaming workers on saturated CPUs.
/// - `larp-textures*` / `larp-mips-ahead*` / `dstorage store`:
///   `THREAD_PRIORITY_BELOW_NORMAL` (-1) so bulk texture detiling, speculative
///   mip creation, and disk-cache persistence yield to frame rendering.
/// - `dstorage <n>` is intentionally left at `NORMAL` on single-CCD hosts
///   (low-core CPUs can starve `BELOW_NORMAL` reads and mistime dialogue or
///   scripts; contention is bounded by halving single-CCD worker count).
/// - `larp-pipelines-*` manages its own dynamic priority in `make.rs`, and
///   latency-sensitive helpers (`larp-wide-*`, `larp-land`, `larp-relay`,
///   audio) keep their existing priority.
fn single_ccd_thread_priority(name: Option<&str>) -> Option<i32> {
    let name = name?;
    if matches!(name, "larp-emit" | "larp-present") {
        Some(THREAD_PRIORITY_ABOVE_NORMAL)
    } else if name.starts_with("larp-textures")
        || name.starts_with("larp-mips-ahead")
        || name == "dstorage store"
    {
        Some(THREAD_PRIORITY_BELOW_NORMAL)
    } else {
        None
    }
}

/// Binds the calling background, audio, or GPU-runtime thread on multi-CCD
/// hosts, and applies safe relative thread priorities on single-CCD hosts:
/// - Multi-CCD: GPU runtime (`larp-emit`/`larp-present` at `ABOVE_NORMAL` +1,
///   `larp-land`, `larp-relay`, `larp-late-wait`, `larp XMA decoder`) and
///   unnamed Pool 3 Audio (`apu.rs`) -> primary CCD (`masks().primary`, 96 MB
///   V-Cache) on dedicated odd SMT slots `[3, 5, 7, 9, 11, 13]`; bulk workers
///   (`dstorage`, detiling, `larp-mips-ahead`, pipeline compile) -> secondary
///   CCD (`masks().background`) at `THREAD_PRIORITY_BELOW_NORMAL` (-1).
/// - Single-CCD: applies [`single_ccd_thread_priority`] (`ABOVE_NORMAL` for
///   `larp-emit`/`larp-present`, `BELOW_NORMAL` for `larp-textures*`,
///   `larp-mips-ahead*`, and `dstorage store`) without setting an affinity mask.
///
/// Returns `true` only when a multi-CCD placement mask was actually applied to
/// the calling thread, and `false` otherwise (single-CCD hosts, `LARP_CORES`
/// disabling fast placement, non-Windows targets, or OS refusal).
pub fn bind_background_thread() -> bool {
    let m = masks();
    let Some(secondary_mask) = m.background else {
        if let Some(priority) = single_ccd_thread_priority(std::thread::current().name()) {
            let _ = os::set_current_thread_priority(priority);
        }
        return false;
    };
    let role = classify_background_thread(std::thread::current().name());
    let (mask, ideal) = if role_prefers_primary_on_dual_ccd(role)
        && let Some(primary_mask) = m.primary
    {
        let ideal = fixed_background_role_ideal(role, primary_smt_ideal_processors())
            .or_else(next_primary_smt_ideal_processor);
        (primary_mask, ideal)
    } else {
        let ideal = next_secondary_smt_ideal_processor().or_else(next_background_ideal_processor);
        (secondary_mask, ideal)
    };
    if let Some(priority) = background_role_priority(role) {
        let _ = os::set_current_thread_priority(priority);
    }
    let bound = bind_mask_with(
        mask,
        &BACKGROUND_THREADS[0],
        &BACKGROUND_THREADS[1],
        os::set_current_thread_affinity,
    );
    if bound && let Some(cpu) = ideal {
        os::set_current_thread_ideal_processor(cpu);
    }
    bound
}

/// Orders one logical processor per physical core in `mask` (ascending, e.g.
/// `[16, 18, 20, 22, 24, 26, 28, 30]` on 7950X3D CCD1), excluding SMT siblings
/// so worker pools round-robin 1:1 across physical cores. Falls back to
/// [`primary_ideal_order`] when core topology is unavailable.
pub fn physical_core_ideal_order(cores: &[(u8, u64)], mask: u64) -> Vec<u32> {
    let mut core_masks: Vec<u64> = cores
        .iter()
        .map(|&(_, core_mask)| core_mask & mask)
        .filter(|&m| m != 0)
        .collect();
    core_masks.sort_unstable_by_key(|m| m.trailing_zeros());
    core_masks.dedup();

    if core_masks.is_empty() {
        return primary_ideal_order(cores, mask);
    }
    core_masks.iter().map(|&cm| cm.trailing_zeros()).collect()
}

/// Orders the logical processors in `mask` so physical cores come first
/// (one logical processor per core, ascending), followed by SMT siblings.
pub fn primary_ideal_order(cores: &[(u8, u64)], mask: u64) -> Vec<u32> {
    let mut core_masks: Vec<u64> = cores
        .iter()
        .map(|&(_, core_mask)| core_mask & mask)
        .filter(|&m| m != 0)
        .collect();
    core_masks.sort_unstable_by_key(|m| m.trailing_zeros());
    core_masks.dedup();

    let mut order = Vec::with_capacity(mask.count_ones() as usize);
    let mut covered = 0u64;
    for &cm in &core_masks {
        let first = cm.trailing_zeros();
        order.push(first);
        covered |= 1u64 << first;
    }
    for &cm in &core_masks {
        let mut rest = cm & !covered;
        while rest != 0 {
            let cpu = rest.trailing_zeros();
            order.push(cpu);
            covered |= 1u64 << cpu;
            rest &= rest - 1;
        }
    }
    let mut extra = mask & !covered;
    while extra != 0 {
        let cpu = extra.trailing_zeros();
        order.push(cpu);
        extra &= extra - 1;
    }
    order
}

/// Ordered logical processors in the primary L3 domain (physical cores first,
/// then SMT siblings), cached once.
pub fn primary_ideal_processors() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(|| {
        let Some(primary) = masks().primary else {
            return Vec::new();
        };
        let cores = os::classed_cores().unwrap_or_default();
        primary_ideal_order(&cores, primary as u64)
    })
}

/// Returns the next ideal logical processor in the primary L3 domain,
/// round-robin across physical cores first, then SMT siblings.
pub fn next_primary_ideal_processor() -> Option<u32> {
    let order = primary_ideal_processors();
    if order.is_empty() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let idx = (NEXT.fetch_add(1, Relaxed) as usize) % order.len();
    Some(order[idx])
}

/// Orders the SMT-sibling logical processors in `mask` (ascending by physical
/// core, e.g. `[1, 3, 5, 7, 9, 11, 13, 15]` on 7950X3D CCD0). Falls back to
/// [`primary_ideal_order`] on non-SMT CPUs or when core topology is unavailable.
pub fn primary_smt_ideal_order(cores: &[(u8, u64)], mask: u64) -> Vec<u32> {
    let mut core_masks: Vec<u64> = cores
        .iter()
        .map(|&(_, core_mask)| core_mask & mask)
        .filter(|&m| m != 0)
        .collect();
    core_masks.sort_unstable_by_key(|m| m.trailing_zeros());
    core_masks.dedup();

    let mut smt = Vec::with_capacity(core_masks.len());
    for &cm in &core_masks {
        let first = cm.trailing_zeros();
        let mut rest = cm & !(1u64 << first);
        while rest != 0 {
            let cpu = rest.trailing_zeros();
            smt.push(cpu);
            rest &= rest - 1;
        }
    }
    if !smt.is_empty() {
        smt
    } else {
        primary_ideal_order(cores, mask)
    }
}

/// Ordered SMT-sibling logical processors in the primary L3 domain (falling
/// back to [`primary_ideal_processors`] on non-SMT CPUs), cached once.
pub fn primary_smt_ideal_processors() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(|| {
        let Some(primary) = masks().primary else {
            return Vec::new();
        };
        let cores = os::classed_cores().unwrap_or_default();
        primary_smt_ideal_order(&cores, primary as u64)
    })
}

/// Returns the next ideal SMT-sibling logical processor in the primary L3
/// domain from the highest core down (e.g. `[15, 13, 11, 9, 7, 5, 3, 1]` on
/// 7950X3D CCD0), keeping early workers away from core `0` (`title-main` /
/// `MainRender`). Falls back to [`primary_ideal_processors`] on non-SMT CPUs.
pub fn next_primary_smt_ideal_processor() -> Option<u32> {
    let order = primary_smt_ideal_processors();
    if order.is_empty() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let idx = (NEXT.fetch_add(1, Relaxed) as usize) % order.len();
    Some(order[order.len() - 1 - idx])
}

thread_local! {
    /// Set on `title-main`, `MainRender`, and `Subrender` worker threads so
    /// secondary-CCD offload hooks (e.g. `drawpacket_built`) can never migrate
    /// latency-critical primary-CCD threads onto the secondary CCD.
    static RENDER_OR_MAIN_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Win32 thread IDs marked as protected CCD0 render/main threads (`title-main`,
/// `MainRender`, `Subrender` workers), so cross-thread Win32 calls using real
/// thread handles (`SetThreadPriority(handle, ...)`, `SetThreadAffinityMask`)
/// can never demote or offload them onto the secondary CCD.
static PROTECTED_RENDER_MAIN_TIDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn record_protected_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = PROTECTED_RENDER_MAIN_TIDS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !tids.contains(&tid) {
        tids.push(tid);
    }
}

/// Clears `tid` from [`PROTECTED_RENDER_MAIN_TIDS`] when Windows recycles a
/// TID for a newly created title thread.
pub fn unmark_protected_render_or_main_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = PROTECTED_RENDER_MAIN_TIDS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = tids.iter().position(|&t| t == tid) {
        tids.swap_remove(pos);
    }
}

/// Returns `true` if `tid` belongs to a protected CCD0 render/main thread.
pub fn is_protected_render_or_main_tid(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    let tids = PROTECTED_RENDER_MAIN_TIDS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    tids.contains(&tid)
}

/// Marks the calling thread as a CCD0 render thread (`MainRender` or a
/// `Subrender` worker) that must never be rebound onto the secondary CCD.
pub fn mark_render_thread() {
    RENDER_OR_MAIN_THREAD.set(true);
    record_protected_tid(os::current_thread_id());
}

/// Marks the calling thread as a CCD0 main/title thread that must never be
/// rebound onto the secondary CCD.
pub fn mark_main_thread() {
    RENDER_OR_MAIN_THREAD.set(true);
    record_protected_tid(os::current_thread_id());
}

/// Returns `true` if the calling thread was marked via [`mark_render_thread`]
/// or [`mark_main_thread`].
pub fn is_render_or_main_thread() -> bool {
    RENDER_OR_MAIN_THREAD.get()
}

/// Win32 thread IDs pinned intentionally to the primary CCD worker partition
/// (RAGE Pool 0 Sim workers benefiting from 3D V-Cache), so secondary hooks
/// (`heap_events.rs::drawpacket_built` when a Sim worker steals a DrawPacket
/// job) never migrate them off CCD0.
static PRIMARY_WORKER_TIDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Records `tid` as intentionally kept on the primary CCD (RAGE Pool 0 Sim).
pub fn mark_primary_worker_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = PRIMARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if !tids.contains(&tid) {
        tids.push(tid);
    }
}

/// Clears `tid` from [`PRIMARY_WORKER_TIDS`] when Windows recycles a TID for
/// a newly created title thread.
pub fn unmark_primary_worker_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = PRIMARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = tids.iter().position(|&t| t == tid) {
        tids.swap_remove(pos);
    }
}

/// Returns `true` if `tid` is intentionally pinned to the primary CCD.
pub fn is_primary_worker_tid(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    let tids = PRIMARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    tids.contains(&tid)
}

/// Win32 thread IDs already placed onto the secondary CCD worker pool at
/// thread creation (`placement.rs::SetThreadPriority`), so secondary hooks
/// (`heap_events.rs`) keep their 1:1 physical-core ideal CPU assignment
/// intact instead of re-rolling it.
static SECONDARY_WORKER_TIDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Records `tid` as already placed onto the unified secondary-CCD RAGE worker
/// pool (`masks().background`, `THREAD_PRIORITY_NORMAL`, physical ideal CPU).
pub fn mark_secondary_worker_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = SECONDARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if !tids.contains(&tid) {
        tids.push(tid);
    }
}

/// Clears `tid` from [`SECONDARY_WORKER_TIDS`] when Windows recycles a TID for
/// a newly created title thread.
pub fn unmark_secondary_worker_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = SECONDARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = tids.iter().position(|&t| t == tid) {
        tids.swap_remove(pos);
    }
}

/// Returns `true` if `tid` was already placed onto the secondary CCD worker pool.
pub fn is_secondary_worker_tid(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    let tids = SECONDARY_WORKER_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    tids.contains(&tid)
}

/// Binds the calling offloaded RAGE worker thread (Pool 0 Sim / Pool 1
/// DrawPacket) to the full secondary CCD (`masks().background`, e.g. CPUs
/// `16..31` on 7950X3D) with a physical-core ideal CPU
/// (`[16, 18, 20, 22, 24, 26, 28, 30]`) and `THREAD_PRIORITY_NORMAL` (`0`).
///
/// If the calling thread was already placed at thread creation via
/// [`mark_secondary_worker_tid`], preserves its assigned physical-core ideal
/// CPU and returns `true` immediately. Strictly a no-op returning `false` on
/// single-CCD hosts (`!is_dual_ccd()`) or when the calling thread is protected
/// by [`is_render_or_main_thread`].
pub fn bind_secondary_worker_normal() -> bool {
    if is_render_or_main_thread() || !is_dual_ccd() {
        return false;
    }
    let Some(mask) = masks().background else {
        return false;
    };
    let tid = os::current_thread_id();
    if is_primary_worker_tid(tid) {
        return false;
    }
    if is_secondary_worker_tid(tid) {
        return true;
    }
    let bound = bind_mask_with(
        mask,
        &BACKGROUND_THREADS[0],
        &BACKGROUND_THREADS[1],
        os::set_current_thread_affinity,
    );
    if bound {
        if let Some(cpu) = next_secondary_worker_ideal_processor() {
            os::set_current_thread_ideal_processor(cpu);
        }
        let _ = os::set_current_thread_priority(THREAD_PRIORITY_NORMAL);
        mark_secondary_worker_tid(tid);
    }
    bound
}

/// Ordered logical processors in the full secondary L3 domain (physical cores
/// first, then SMT siblings), cached once. Empty on single-CCD / single-L3 hosts.
pub fn background_ideal_processors() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(|| {
        let Some(background) = masks().background else {
            return Vec::new();
        };
        let cores = os::classed_cores().unwrap_or_default();
        primary_ideal_order(&cores, background as u64)
    })
}

/// Returns the next ideal logical processor in the full secondary L3 domain,
/// round-robin across physical cores first, then SMT siblings.
pub fn next_background_ideal_processor() -> Option<u32> {
    let order = background_ideal_processors();
    if order.is_empty() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let idx = (NEXT.fetch_add(1, Relaxed) as usize) % order.len();
    Some(order[idx])
}

/// Ordered odd SMT-sibling logical processors in the full secondary L3 domain
/// (e.g. `[17, 19, 21, 23, 25, 27, 29, 31]` on 7950X3D, falling back to
/// physical cores on non-SMT CPUs), cached once.
pub fn secondary_smt_ideal_processors() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(|| {
        let Some(background) = masks().background else {
            return Vec::new();
        };
        let cores = os::classed_cores().unwrap_or_default();
        primary_smt_ideal_order(&cores, background as u64)
    })
}

/// Returns the next odd SMT-sibling ideal processor in the secondary L3 domain
/// (`[17, 19, 21, 23, 25, 27, 29, 31]` on 7950X3D) for bulk background workers
/// (`dstorage`, `XMA`, texture detiling, pipeline compile).
pub fn next_secondary_smt_ideal_processor() -> Option<u32> {
    let order = secondary_smt_ideal_processors();
    if order.is_empty() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let idx = (NEXT.fetch_add(1, Relaxed) as usize) % order.len();
    Some(order[idx])
}

/// Returns the last odd SMT-sibling ideal processor in the secondary L3 domain
/// (`31` on 7950X3D) for Audio (`Pool 3`).
pub fn last_secondary_smt_ideal_processor() -> Option<u32> {
    secondary_smt_ideal_processors().last().copied()
}

/// Ordered odd SMT-sibling logical processors in `secondary_reserved_mask()`
/// (`[17, 19, 21, 23, 25, 27, 29, 31]` on 7950X3D), cached once.
pub fn secondary_reserved_ideal_processors() -> &'static [u32] {
    secondary_smt_ideal_processors()
}

/// Returns the next ideal logical processor inside the secondary CCD's runtime
/// SMT-sibling list.
pub fn next_secondary_reserved_ideal_processor() -> Option<u32> {
    let order = secondary_reserved_ideal_processors();
    if order.is_empty() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let idx = (NEXT.fetch_add(1, Relaxed) as usize) % order.len();
    Some(order[idx])
}

/// Ordered physical-core ideal processors in the full secondary CCD
/// (`[16, 18, 20, 22, 24, 26, 28, 30]` on 7950X3D), cached once.
pub fn secondary_worker_ideal_processors() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(|| {
        let Some(workers) = secondary_worker_mask() else {
            return Vec::new();
        };
        let cores = os::classed_cores().unwrap_or_default();
        physical_core_ideal_order(&cores, workers as u64)
    })
}

/// Returns the CCD0 odd-SMT ideal processor reserved for Pool 3 Audio
/// (`13` on 7950X3D, leaving `1` for `MainRender` and `15` for `title-main`).
pub fn primary_audio_smt_ideal_processor() -> Option<u32> {
    let smt = primary_smt_ideal_processors();
    (!smt.is_empty()).then(|| smt[smt.len().saturating_sub(2)])
}

/// Returns the next physical-core ideal processor inside the full secondary CCD
/// in **ping-pong** order (`[16, 18, 20, 22, 24, 26, 28, 30, 30, 28, 26, 24, 22, ...]`
/// on 7950X3D), so RAGE Pool 0 (Sim, first 8 workers) occupy `16..=30` while
/// Pool 1 (DrawPacket, next 5 workers) take `30..=22` — keeping the heaviest
/// lead Sim workers (`Sim[0..3]` on cores `16, 18, 20`) completely free of
/// DrawPacket collisions.
pub fn next_secondary_worker_ideal_processor() -> Option<u32> {
    let order = secondary_worker_ideal_processors();
    let n = order.len();
    if n == 0 {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Relaxed) as usize;
    let pass = seq / n;
    let offset = seq % n;
    let idx = if pass & 1 == 0 { offset } else { n - 1 - offset };
    Some(order[idx])
}

/// `(bound, refused)` counts for secondary-CCD background thread bindings.
pub fn background_counts() -> (u64, u64) {
    (
        BACKGROUND_THREADS[0].load(Relaxed),
        BACKGROUND_THREADS[1].load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{
        CONSOLE_PROCESSORS, CoresMode, PlacementMasks, largest_cache_mask, listed,
        parse_cores_mode, primary_ideal_order, select_masks,
    };

    fn uniform_cores(count: usize, smt: usize) -> Vec<(u8, u64)> {
        (0..count)
            .map(|c| {
                let mask = ((1u64 << smt) - 1) << (c * smt);
                (0u8, mask)
            })
            .collect()
    }

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_cores_mode(Some(OsStr::new(v)));
        assert_eq!(parse_cores_mode(None), CoresMode::Fast, "unset");
        assert_eq!(mode("fast"), CoresMode::Fast);
        assert_eq!(mode("title"), CoresMode::Title);
        assert_eq!(mode("free"), CoresMode::Free);
        assert_eq!(mode("FREE"), CoresMode::Free);
        assert_eq!(mode(" Title\r"), CoresMode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_cores_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), CoresMode::Fast, "{value:?}");
        }
    }

    #[test]
    fn dual_ccd_asymmetric_x3d_7950x3d_splits_primary_ccd0_and_secondary_ccd1() {
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let caches = [(96 << 20, ccd0), (32 << 20, ccd1)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0 | ccd1);
        assert_eq!(
            masks,
            PlacementMasks {
                primary: Some(ccd0 as usize),
                background: Some(ccd1 as usize),
            }
        );
    }

    #[test]
    fn dual_ccd_asymmetric_x3d_reversed_vcache_on_ccd1_offloads_to_ccd0() {
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let caches = [(32 << 20, ccd0), (96 << 20, ccd1)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0 | ccd1);
        assert_eq!(
            masks,
            PlacementMasks {
                primary: Some(ccd1 as usize),
                background: Some(ccd0 as usize),
            }
        );
    }

    #[test]
    fn dual_ccd_asymmetric_x3d_7900x3d_offloads_to_secondary_ccd() {
        let cores = uniform_cores(12, 2);
        let ccd0 = 0x0000_0FFFu64;
        let ccd1 = 0x00FF_F000u64;
        let caches = [(96 << 20, ccd0), (32 << 20, ccd1)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0 | ccd1);
        assert_eq!(
            masks,
            PlacementMasks {
                primary: Some(ccd0 as usize),
                background: Some(ccd1 as usize),
            }
        );
    }

    #[test]
    fn symmetric_dual_ccd_console_sized_7950x_splits_ccd0_and_ccd1() {
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let caches = [(32 << 20, ccd1), (32 << 20, ccd0)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0 | ccd1);
        assert_eq!(
            masks,
            PlacementMasks {
                primary: Some(ccd0 as usize),
                background: Some(ccd1 as usize),
            }
        );
    }

    #[test]
    fn symmetric_dual_ccd_smaller_than_console_7900x_binds_neither() {
        let cores = uniform_cores(12, 2);
        let ccd0 = 0x0000_0FFFu64;
        let ccd1 = 0x00FF_F000u64;
        let caches = [(32 << 20, ccd0), (32 << 20, ccd1)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0 | ccd1);
        assert_eq!(masks, PlacementMasks::default());
    }

    #[test]
    fn single_ccd_x3d_7800x3d_is_a_noop() {
        let cores = uniform_cores(8, 2);
        let ccd0 = 0x0000_FFFFu64;
        let caches = [(96 << 20, ccd0)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, ccd0);
        assert_eq!(masks, PlacementMasks::default());
    }

    #[test]
    fn single_l3_hybrid_p_and_e_cores_keep_primary_without_secondary_offload() {
        // Intel-style 8P (16T, class 1) + 16E (16T, class 0) sharing one 36 MiB L3.
        let mut cores = Vec::new();
        for p in 0..8 {
            cores.push((1u8, 0b11u64 << (p * 2)));
        }
        for e in 16..32 {
            cores.push((0u8, 1u64 << e));
        }
        let all = 0xFFFF_FFFFu64;
        let p_cores = 0x0000_FFFFu64;
        let caches = [(36 << 20, all)];
        let masks = select_masks(CoresMode::Fast, &cores, &caches, all);
        assert_eq!(
            masks,
            PlacementMasks {
                primary: Some(p_cores as usize),
                background: None,
            }
        );
    }

    #[test]
    fn explicit_larp_cores_title_or_free_disables_both_masks() {
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let caches = [(96 << 20, ccd0), (32 << 20, ccd1)];
        assert_eq!(
            select_masks(CoresMode::Free, &cores, &caches, ccd0 | ccd1),
            PlacementMasks::default()
        );
        assert_eq!(
            select_masks(CoresMode::Title, &cores, &caches, ccd0 | ccd1),
            PlacementMasks::default()
        );
    }

    #[test]
    fn external_process_affinity_restriction_is_respected() {
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let caches = [(96 << 20, ccd0), (32 << 20, ccd1)];

        // Process pinned strictly to CCD0: nothing bound (all allowed cores are alike).
        assert_eq!(
            select_masks(CoresMode::Fast, &cores, &caches, ccd0),
            PlacementMasks::default()
        );
        // Process pinned strictly to CCD1: primary is empty in allowed -> nothing bound.
        assert_eq!(
            select_masks(CoresMode::Fast, &cores, &caches, ccd1),
            PlacementMasks::default()
        );
        // Process pinned to CCD0 + 1 thread on CCD1: primary binds CCD0, but
        // background stays None to avoid serializing worker pools on 1 thread.
        assert_eq!(
            select_masks(CoresMode::Fast, &cores, &caches, ccd0 | (1u64 << 16)),
            PlacementMasks {
                primary: Some(ccd0 as usize),
                background: None,
            }
        );
        // Process pinned to half of each CCD: both masks intersect cleanly with `allowed`.
        let partial_ccd0 = 0x0000_00FFu64;
        let partial_ccd1 = 0x00FF_0000u64;
        assert_eq!(
            select_masks(CoresMode::Fast, &cores, &caches, partial_ccd0 | partial_ccd1),
            PlacementMasks {
                primary: Some(partial_ccd0 as usize),
                background: Some(partial_ccd1 as usize),
            }
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn no_l3_cache_data_falls_back_gracefully() {
        let cores = uniform_cores(8, 2);
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
        assert_eq!(
            select_masks(CoresMode::Fast, &cores, &[], 0x0000_FFFF),
            PlacementMasks::default()
        );
    }

    #[test]
    fn listed_formats_contiguous_and_disjoint_ranges() {
        assert_eq!(listed(0x0000_FFFF), "0-15");
        assert_eq!(listed(0xFFFF_0000), "16-31");
        assert_eq!(listed(0x20FF), "0-7, 13");
        assert_eq!(listed(0), "");
    }

    #[test]
    fn bind_mask_with_reports_success_and_refusal_and_updates_counters() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        let bound = AtomicU64::new(0);
        let refused = AtomicU64::new(0);

        let mut seen_mask = 0usize;
        assert!(super::bind_mask_with(0xFFFF_0000, &bound, &refused, |m| {
            seen_mask = m;
            true
        }));
        assert_eq!(seen_mask, 0xFFFF_0000);
        assert_eq!(bound.load(Relaxed), 1);
        assert_eq!(refused.load(Relaxed), 0);

        // Refused bind must return false so callers can fall back cleanly.
        assert!(!super::bind_mask_with(0xFFFF_0000, &bound, &refused, |_| false));
        assert_eq!(bound.load(Relaxed), 1);
        assert_eq!(refused.load(Relaxed), 1);

        assert!(!super::bind_mask_with(0xFFFF_0000, &bound, &refused, |_| false));
        assert_eq!(bound.load(Relaxed), 1);
        assert_eq!(refused.load(Relaxed), 2);
    }

    #[test]
    fn primary_ideal_order_visits_physical_cores_before_smt_siblings() {
        // 7950X3D CCD0: 8 physical cores x 2 SMT threads (0..15).
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        assert_eq!(
            primary_ideal_order(&cores, ccd0),
            vec![0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
        );

        // Reversed V-Cache on CCD1 (16..31).
        let ccd1 = 0xFFFF_0000u64;
        assert_eq!(
            primary_ideal_order(&cores, ccd1),
            vec![16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31]
        );

        // Non-SMT cores (1 thread per core).
        let no_smt = uniform_cores(8, 1);
        assert_eq!(primary_ideal_order(&no_smt, 0xFF), vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // Fallback when core topology is empty.
        assert_eq!(primary_ideal_order(&[], 0b10101), vec![0, 2, 4]);
    }

    #[test]
    fn primary_smt_ideal_order_prefers_smt_siblings_and_falls_back_on_non_smt() {
        use super::primary_smt_ideal_order;

        // 7950X3D CCD0: odd SMT siblings [1, 3, 5, 7, 9, 11, 13, 15] only.
        let cores = uniform_cores(16, 2);
        let ccd0 = 0x0000_FFFFu64;
        assert_eq!(
            primary_smt_ideal_order(&cores, ccd0),
            vec![1, 3, 5, 7, 9, 11, 13, 15]
        );

        // Reversed V-Cache on CCD1 (16..31).
        let ccd1 = 0xFFFF_0000u64;
        assert_eq!(
            primary_smt_ideal_order(&cores, ccd1),
            vec![17, 19, 21, 23, 25, 27, 29, 31]
        );

        // Non-SMT cores fall back to physical core order.
        let no_smt = uniform_cores(8, 1);
        assert_eq!(
            primary_smt_ideal_order(&no_smt, 0xFF),
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );

        // Empty core topology falls back to bit order; empty mask stays empty.
        assert_eq!(primary_smt_ideal_order(&[], 0b10101), vec![0, 2, 4]);
        assert!(primary_smt_ideal_order(&cores, 0).is_empty());
    }

    #[test]
    fn render_and_main_thread_guards_prevent_secondary_worker_offload() {
        let render_guarded = std::thread::spawn(|| {
            assert!(!super::is_render_or_main_thread());
            super::mark_render_thread();
            assert!(super::is_render_or_main_thread());
            super::bind_secondary_worker_normal()
        })
        .join()
        .expect("render guard worker");
        assert!(
            !render_guarded,
            "render thread must never be rebound to secondary CCD"
        );

        let main_guarded = std::thread::spawn(|| {
            assert!(!super::is_render_or_main_thread());
            super::mark_main_thread();
            assert!(super::is_render_or_main_thread());
            super::bind_secondary_worker_normal()
        })
        .join()
        .expect("main guard worker");
        assert!(
            !main_guarded,
            "main thread must never be rebound to secondary CCD"
        );
    }

    #[test]
    fn host_topology_masks_are_disjoint_and_bindable() {
        let m = super::masks();
        if let Some(bg) = m.background {
            let primary = m
                .primary
                .expect("background mask requires an active primary mask");
            assert_eq!(
                primary & bg,
                0,
                "primary and background masks must be disjoint"
            );
            assert!(
                bg.count_ones() >= super::MIN_BACKGROUND_PROCESSORS,
                "background mask must have at least {} processors",
                super::MIN_BACKGROUND_PROCESSORS
            );
            let before = super::background_counts();
            let active = std::thread::spawn(super::bind_background_thread)
                .join()
                .expect("background bind worker");
            assert!(active);
            let after = super::background_counts();
            assert!(
                after.0 > before.0,
                "expected background bind to succeed on host (primary={}, background={}, before={before:?}, after={after:?})",
                listed(primary as u64),
                listed(bg as u64),
            );
            assert!(super::is_dual_ccd());
            let part = super::secondary_partition();
            let reserved = part.reserved.expect("dual-CCD host has secondary runtime mask");
            let workers = part.workers.expect("dual-CCD host has full secondary worker mask");
            assert_eq!(reserved, bg, "runtime mask must cover full secondary CCD");
            assert_eq!(workers, bg, "worker mask must cover full secondary CCD (zero locked cores)");
            for &cpu in super::secondary_worker_ideal_processors() {
                assert_ne!((workers as u64) & (1u64 << cpu), 0, "worker cpu {cpu} outside worker mask");
            }
            assert!(super::next_secondary_worker_ideal_processor().is_some());
            let worker_bound = std::thread::spawn(super::bind_secondary_worker_normal)
                .join()
                .expect("secondary worker bind");
            assert!(worker_bound);
            for &cpu in super::primary_smt_ideal_processors() {
                assert_ne!((primary as u64) & (1u64 << cpu), 0, "primary smt cpu {cpu} outside primary mask");
            }
            assert!(super::next_primary_smt_ideal_processor().is_some());
            for &cpu in super::secondary_smt_ideal_processors() {
                assert_ne!((bg as u64) & (1u64 << cpu), 0, "secondary smt cpu {cpu} outside background mask");
            }
            assert!(super::next_secondary_smt_ideal_processor().is_some());
            assert!(super::last_secondary_smt_ideal_processor().is_some());
            for &cpu in super::secondary_reserved_ideal_processors() {
                assert_ne!((reserved as u64) & (1u64 << cpu), 0, "reserved cpu {cpu} outside reserved mask");
            }
            assert!(super::next_secondary_reserved_ideal_processor().is_some());
        } else {
            assert!(!super::is_dual_ccd());
            assert_eq!(super::secondary_partition(), super::SecondaryPartition { reserved: None, workers: None });
            assert!(super::secondary_worker_ideal_processors().is_empty());
            assert!(super::secondary_smt_ideal_processors().is_empty());
            assert!(super::secondary_reserved_ideal_processors().is_empty());
        }
        println!(
            "host topology: primary={:?} background={:?} reserved={:?} workers={:?}",
            m.primary.map(|v| listed(v as u64)),
            m.background.map(|v| listed(v as u64)),
            super::secondary_reserved_mask().map(|v| listed(v as u64)),
            super::secondary_worker_mask().map(|v| listed(v as u64)),
        );
    }

    #[test]
    fn split_secondary_cores_exposes_full_ccd1_with_disjoint_physical_and_smt_ideal_orders() {
        use super::{
            SecondaryPartition, physical_core_ideal_order, primary_smt_ideal_order,
            split_secondary_cores,
        };

        let cores_16 = uniform_cores(16, 2);
        let ccd1_8c = 0xFFFF_0000u64;
        let part_8c = split_secondary_cores(&cores_16, ccd1_8c);
        assert_eq!(
            part_8c,
            SecondaryPartition {
                reserved: Some(0xFFFF_0000),
                workers: Some(0xFFFF_0000),
            }
        );
        // RAGE Pool 0 (Sim) + Pool 1 (DrawPacket) round-robin all 8 CCD1 physical cores.
        assert_eq!(
            physical_core_ideal_order(&cores_16, part_8c.workers.unwrap() as u64),
            vec![16, 18, 20, 22, 24, 26, 28, 30]
        );
        // Runtime / bulk / audio threads use the odd SMT siblings of CCD1.
        assert_eq!(
            primary_smt_ideal_order(&cores_16, part_8c.reserved.unwrap() as u64),
            vec![17, 19, 21, 23, 25, 27, 29, 31]
        );

        let cores_12 = uniform_cores(12, 2);
        let ccd1_6c = 0x00FF_F000u64;
        assert_eq!(
            split_secondary_cores(&cores_12, ccd1_6c),
            SecondaryPartition {
                reserved: Some(0x00FF_F000),
                workers: Some(0x00FF_F000),
            }
        );
        assert_eq!(
            physical_core_ideal_order(&cores_12, ccd1_6c),
            vec![12, 14, 16, 18, 20, 22]
        );

        assert_eq!(
            split_secondary_cores(&cores_16, 0),
            SecondaryPartition { reserved: None, workers: None }
        );
    }

    #[test]
    fn classify_background_thread_assigns_dedicated_odd_smt_ideal_cpus_on_ccd1() {
        use super::{
            BackgroundRole, classify_background_thread, fixed_background_role_ideal,
            role_prefers_primary_on_dual_ccd,
        };

        let ccd0_smt = [1u32, 3, 5, 7, 9, 11, 13, 15];
        assert_eq!(classify_background_thread(Some("larp-emit")), BackgroundRole::RuntimeEmit);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimeEmit));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimeEmit, &ccd0_smt), Some(3));

        assert_eq!(classify_background_thread(Some("larp-present")), BackgroundRole::RuntimePresent);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimePresent));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimePresent, &ccd0_smt), Some(5));

        assert_eq!(classify_background_thread(Some("larp-land")), BackgroundRole::RuntimeLand);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimeLand));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimeLand, &ccd0_smt), Some(7));

        assert_eq!(classify_background_thread(Some("larp-relay")), BackgroundRole::RuntimeRelay);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimeRelay));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimeRelay, &ccd0_smt), Some(9));

        assert_eq!(classify_background_thread(Some("larp-late-wait")), BackgroundRole::RuntimeLateWait);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimeLateWait));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimeLateWait, &ccd0_smt), Some(11));

        assert_eq!(classify_background_thread(Some("larp XMA decoder")), BackgroundRole::RuntimeXma);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::RuntimeXma));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::RuntimeXma, &ccd0_smt), Some(11));

        // Unnamed Pool 3 Audio (`apu.rs`) takes CCD0 slot 13 (leaving 1 for MainRender, 15 for title-main).
        assert_eq!(classify_background_thread(None), BackgroundRole::AudioOrUnnamed);
        assert!(role_prefers_primary_on_dual_ccd(BackgroundRole::AudioOrUnnamed));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::AudioOrUnnamed, &ccd0_smt), Some(13));

        // Bulk workers (`dstorage`, detiling, `larp-mips-ahead`) stay on CCD1
        // odd SMT siblings at BELOW_NORMAL (-1) so they never starve CCD1 Sim.
        assert_eq!(classify_background_thread(Some("dstorage 0")), BackgroundRole::BulkWorker);
        assert_eq!(classify_background_thread(Some("larp-textures")), BackgroundRole::BulkWorker);
        assert_eq!(classify_background_thread(Some("larp-mips-ahead")), BackgroundRole::BulkWorker);
        assert!(!role_prefers_primary_on_dual_ccd(BackgroundRole::BulkWorker));
        assert_eq!(fixed_background_role_ideal(BackgroundRole::BulkWorker, &ccd0_smt), None);
        assert_eq!(
            super::background_role_priority(BackgroundRole::BulkWorker),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            super::background_role_priority(BackgroundRole::RuntimeEmit),
            Some(super::THREAD_PRIORITY_ABOVE_NORMAL)
        );
        assert_eq!(
            super::background_role_priority(BackgroundRole::RuntimePresent),
            Some(super::THREAD_PRIORITY_ABOVE_NORMAL)
        );
        assert_eq!(super::background_role_priority(BackgroundRole::RuntimeLand), None);
        assert_eq!(super::background_role_priority(BackgroundRole::AudioOrUnnamed), None);
    }

    #[test]
    fn single_ccd_thread_priority_promotes_submit_and_demotes_bulk_only() {
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-emit")),
            Some(super::THREAD_PRIORITY_ABOVE_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-present")),
            Some(super::THREAD_PRIORITY_ABOVE_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-textures")),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-textures-0")),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-mips-ahead")),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("larp-mips-ahead-1")),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            super::single_ccd_thread_priority(Some("dstorage store")),
            Some(super::THREAD_PRIORITY_BELOW_NORMAL)
        );
        // dstorage decompression workers keep NORMAL on single-CCD (script/dialogue safety).
        assert_eq!(super::single_ccd_thread_priority(Some("dstorage 0")), None);
        // Pipeline workers manage their own priority dynamically in make.rs.
        assert_eq!(super::single_ccd_thread_priority(Some("larp-pipelines-0")), None);
        // Synchronous helpers and unnamed audio threads stay untouched.
        assert_eq!(super::single_ccd_thread_priority(Some("larp-wide-0")), None);
        assert_eq!(super::single_ccd_thread_priority(Some("larp-land")), None);
        assert_eq!(super::single_ccd_thread_priority(Some("larp-relay")), None);
        assert_eq!(super::single_ccd_thread_priority(None), None);
    }

    #[test]
    fn secondary_worker_tid_tracking_marks_checks_and_unmarks_recycled_tids() {
        let tid = 0x7FFE_4321u32;
        assert!(!super::is_secondary_worker_tid(tid));
        super::mark_secondary_worker_tid(tid);
        assert!(super::is_secondary_worker_tid(tid));
        super::unmark_secondary_worker_tid(tid);
        assert!(!super::is_secondary_worker_tid(tid));
        assert!(!super::is_secondary_worker_tid(0));

        assert!(!super::is_primary_worker_tid(tid));
        super::mark_primary_worker_tid(tid);
        assert!(super::is_primary_worker_tid(tid));
        super::unmark_primary_worker_tid(tid);
        assert!(!super::is_primary_worker_tid(tid));
        assert!(!super::is_primary_worker_tid(0));

        assert!(!super::is_protected_render_or_main_tid(tid));
        super::record_protected_tid(tid);
        assert!(super::is_protected_render_or_main_tid(tid));
        super::unmark_protected_render_or_main_tid(tid);
        assert!(!super::is_protected_render_or_main_tid(tid));
        assert!(!super::is_protected_render_or_main_tid(0));
    }
}
