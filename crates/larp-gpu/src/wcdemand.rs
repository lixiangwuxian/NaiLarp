//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are given back ([`freeing`]). The process then
//! holds what the title has allocated, not the console's worst case.
//!
//! The pages are given back before the allocator hears of the free: until
//! then no other allocation can be handed their range, and one handed a
//! neighbouring range meanwhile commits its own pages again before its
//! caller has the address.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, VirtualAlloc, VirtualFree};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// A live allocation and the eager-commit bytes credited to it in `COUNTS[0]`.
/// Credits are per range, so a shared page can be counted more than once.
struct LiveRange {
    len: usize,
    eager_commit_credit: u64,
}

/// Live allocations by address.
static LIVE: Mutex<BTreeMap<usize, LiveRange>> = Mutex::new(BTreeMap::new());
/// Eager-commit credits for live ranges now and at most (a shared page may
/// count once per range), pages committed by the handler, and commits the
/// host refused; then, since [`figures`] last took them, the commits of
/// [`allocated`], nanoseconds in them, the decommits of [`freeing`] and
/// nanoseconds in them (each under the live allocations' lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);

/// Minimum host memory required to skip on-demand `VirtualAlloc`/`VirtualFree`
/// churn on the 3.75 GiB write-combined heap and let the title commit it whole:
/// 30 GiB total RAM (matching 32 GB+ systems after BIOS/hardware reservation),
/// 10 GiB currently available physical RAM, and 6 GiB free commit charge (leaving
/// 2.25+ GiB headroom before Windows auto-expands a dynamic pagefile).
const WHOLE_COMMIT_TOTAL_PHYS: u64 = 30 << 30;
const WHOLE_COMMIT_AVAIL_PHYS: u64 = 10 << 30;
const WHOLE_COMMIT_AVAIL_COMMIT: u64 = 6 << 30;

/// Minimum currently available physical RAM (6 GiB) to enter high-RAM
/// memory-churn optimizations (warm committed pager pool, skipping
/// `DiscardVirtualMemory`, longer spare staging arena retention).
pub(crate) const HIGH_RAM_AVAIL_BYTES: u64 = 6 << 30;
/// Hysteresis exit threshold (4 GiB): once high-RAM mode is active, keep it
/// enabled until available physical RAM drops below 4 GiB so fluctuations near
/// the enter boundary never thrash the warm pool.
const HIGH_RAM_EXIT_BYTES: u64 = 4 << 30;

/// Whether `avail_phys` represents abundant free physical RAM (`>= 6 GiB`).
#[cfg(test)]
#[inline]
pub(crate) fn has_abundant_physical_ram(avail_phys: Option<u64>) -> bool {
    avail_phys.is_some_and(|bytes| bytes >= HIGH_RAM_AVAIL_BYTES)
}

/// Evaluates high-RAM mode with hysteresis: enters at `>= 6 GiB` free physical
/// RAM (`HIGH_RAM_AVAIL_BYTES`) and exits only once free RAM drops strictly
/// below `4 GiB` (`HIGH_RAM_EXIT_BYTES`) or cannot be queried.
#[inline]
fn next_abundant_physical_ram(was_abundant: bool, avail_phys: Option<u64>) -> bool {
    let threshold = if was_abundant { HIGH_RAM_EXIT_BYTES } else { HIGH_RAM_AVAIL_BYTES };
    avail_phys.is_some_and(|bytes| bytes >= threshold)
}

/// Cached (`1 s` TTL) check of `crate::host::available_physical_ram()` with
/// 6 GiB enter / 4 GiB exit hysteresis. Avoids per-allocation
/// `GlobalMemoryStatusEx` syscalls on hot streaming paths while reacting
/// promptly if system memory pressure rises.
pub(crate) fn abundant_physical_ram() -> bool {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    // Packed `(next_refresh_ms << 1) | cached_flag`; 0 means uninitialized.
    static CACHE: AtomicU64 = AtomicU64::new(0);
    let now_ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let packed = CACHE.load(Relaxed);
    if packed != 0 && now_ms < (packed >> 1) {
        return (packed & 1) != 0;
    }
    let was_abundant = packed != 0 && (packed & 1) != 0;
    let abundant = next_abundant_physical_ram(was_abundant, crate::host::available_physical_ram());
    let next_ms = now_ms.saturating_add(1_000).max(1);
    CACHE.store((next_ms << 1) | u64::from(abundant), Relaxed);
    abundant
}

fn should_skip_on_demand(total_phys: u64, avail_phys: u64, avail_commit: u64) -> bool {
    total_phys >= WHOLE_COMMIT_TOTAL_PHYS
        && avail_phys >= WHOLE_COMMIT_AVAIL_PHYS
        && avail_commit >= WHOLE_COMMIT_AVAIL_COMMIT
}

fn host_allows_whole_commit() -> bool {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain POD structure populated by `GlobalMemoryStatusEx`.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `dwLength` is initialized to the exact struct size.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return false;
    }
    let skip = should_skip_on_demand(m.ullTotalPhys, m.ullAvailPhys, m.ullAvailPageFile);
    if skip {
        tracing::info!(
            total_phys_mb = m.ullTotalPhys >> 20,
            avail_phys_mb = m.ullAvailPhys >> 20,
            avail_commit_mb = m.ullAvailPageFile >> 20,
            "write-combined heap: abundant host RAM/commit, committing whole instead of on-demand VirtualAlloc/VirtualFree"
        );
    }
    skip
}

/// Whether the write-combined heap is currently managed on demand (reserved
/// without upfront commit, pages committed/decommitted per allocation).
#[inline]
pub(crate) fn is_active() -> bool {
    RANGE[0].load(Relaxed) != 0
}

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed unless the host has abundant RAM and commit headroom to commit
/// the 3.75 GiB heap whole without VirtualAlloc/VirtualFree churn. Call
/// before the title runs.
pub fn arm(allocator: usize) {
    if host_allows_whole_commit() {
        return;
    }
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install();
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, BTreeMap<usize, LiveRange>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn page_up(at: usize) -> Option<usize> {
    at.checked_add(PAGE - 1).map(|end| end & !(PAGE - 1))
}

fn page_span(at: usize, len: usize) -> Option<(usize, usize)> {
    let end = at.checked_add(len.max(1))?;
    Some((at & !(PAGE - 1), page_up(end)?))
}

/// Tracks `(at, len)` in `live` before committing `[from, to)`, so a failed
/// commit still protects the allocation's range from a neighbour's free.
fn commit_and_track(
    live: &mut BTreeMap<usize, LiveRange>,
    committed: &AtomicU64,
    peak: &AtomicU64,
    at: usize,
    len: usize,
    commit: impl FnOnce(usize, usize) -> bool,
) -> bool {
    let len = len.max(1);
    let Some((from, to)) = page_span(at, len) else {
        return false;
    };
    if let Some(previous) = live.insert(
        at,
        LiveRange {
            len,
            eager_commit_credit: 0,
        },
    ) && previous.eager_commit_credit > 0
    {
        committed.fetch_sub(previous.eager_commit_credit, Relaxed);
    }
    if !commit(from, to - from) {
        return false;
    }
    let bytes = (to - from) as u64;
    live.get_mut(&at)
        .expect("the range was just inserted")
        .eager_commit_credit = bytes;
    let now = committed.fetch_add(bytes, Relaxed) + bytes;
    peak.fetch_max(now, Relaxed);
    true
}

/// Untracks `at` from `live`, subtracts its eager-committed bytes from
/// `committed`, and returns the `[from, to)` page range not shared by any
/// live neighbour.
fn untrack_and_decommit_range(
    live: &mut BTreeMap<usize, LiveRange>,
    committed: &AtomicU64,
    at: usize,
) -> Option<(usize, usize)> {
    let range = live.get(&at)?;
    let (span_from, span_to) = page_span(at, range.len)?;
    let below_end = live
        .range(..at)
        .next_back()
        .map_or(Some(0), |(&a, range)| a.checked_add(range.len))?;
    let below = page_up(below_end)?;
    let above = live
        .range((std::ops::Bound::Excluded(at), std::ops::Bound::Unbounded))
        .next()
        .map_or(usize::MAX, |(&a, _)| a);
    let from = span_from.max(below);
    let to = span_to.min(above & !(PAGE - 1));
    let range = live.remove(&at)?;
    if range.eager_commit_credit > 0 {
        committed.fetch_sub(range.eager_commit_credit, Relaxed);
    }
    Some((from, to))
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut live = live();
    let ok = commit_and_track(&mut live, &COUNTS[0], &COUNTS[1], at, len, |from, bytes| {
        let started = std::time::Instant::now();
        // SAFETY: pages of the heap's reservation; committing a committed page
        // leaves it as it is.
        let done = unsafe {
            VirtualAlloc(
                from as *const _,
                bytes,
                MEM_COMMIT,
                PROTECT.load(Relaxed) as u32,
            )
        };
        COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[COMMITS].fetch_add(1, Relaxed);
        !done.is_null()
    });
    if !ok {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
    }
}

/// The allocator object `allocator` is about to free the allocation at
/// `at`: the pages no live neighbour shares are given back.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut live = live();
    let Some((from, to)) = untrack_and_decommit_range(&mut live, &COUNTS[0], at) else {
        return;
    };
    if from < to {
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation that no live
        // allocation reaches; the allocator has not freed the range yet,
        // so none is handed it meanwhile.
        unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    }
}

/// Per-range eager-commit credits for live allocations now and at most (a
/// page shared by allocations is counted once for each range), pages the
/// handler committed for an access outside a live allocation, and commits
/// the host refused; then per frame since the last call, commits, milliseconds
/// in them, decommits and milliseconds in them. These diagnostic credits are
/// not a unique-page total or a budget measurement. `None` while the heap is
/// the title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS {
            n / 1e6
        } else {
            n
        }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

/// Installs the handler for an access of the heap outside a live
/// allocation, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: a page of the heap's reservation. No lock is taken: a
        // free giving the same page back at this moment leaves it to fault
        // once more.
        if unsafe {
            VirtualAlloc(
                page as *const _,
                PAGE,
                MEM_COMMIT,
                PROTECT.load(Relaxed) as u32,
            )
        }
        .is_null()
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[2].fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = what == 1,
                "write-combined heap: an access outside a live allocation, its page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_commit_then_first_touch_preserves_shared_page_until_a_frees() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let mut pages = BTreeMap::new();

        let a = 0x10000;
        let b = 0x10100;
        assert!(!commit_and_track(
            &mut live,
            &committed,
            &peak,
            a,
            64,
            |_, _| false
        ));
        assert_eq!(live.get(&a).unwrap().eager_commit_credit, 0);
        assert_eq!(committed.load(Relaxed), 0);

        assert!(commit_and_track(
            &mut live,
            &committed,
            &peak,
            b,
            64,
            |from, bytes| {
                pages.insert(from, vec![0; bytes]);
                true
            }
        ));
        assert_eq!(committed.load(Relaxed), PAGE as u64);
        assert_eq!(peak.load(Relaxed), PAGE as u64);

        // Lock-free first-touch handler (`outside`) commits page 0x10000
        // without touching `live` or `committed`, and A writes to it.
        pages.entry(0x10000).or_insert_with(|| vec![0; PAGE]);
        let marker = [0x5a; 8];
        pages.get_mut(&0x10000).unwrap()[..marker.len()].copy_from_slice(&marker);

        let decommit_b = untrack_and_decommit_range(&mut live, &committed, b).unwrap();
        assert!(decommit_b.0 >= decommit_b.1);
        assert_eq!(committed.load(Relaxed), 0);
        assert_eq!(&pages[&0x10000][..marker.len()], marker);
        assert!(live.contains_key(&a));

        let (from_a, to_a) = untrack_and_decommit_range(&mut live, &committed, a).unwrap();
        assert_eq!((from_a, to_a), (0x10000, 0x11000));
        for page in (from_a..to_a).step_by(PAGE) {
            pages.remove(&page);
        }
        assert!(pages.is_empty());
        assert_eq!(committed.load(Relaxed), 0);
    }

    #[test]
    fn failed_commit_alone_and_duplicate_address_keep_committed_exact() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);

        assert!(!commit_and_track(
            &mut live,
            &committed,
            &peak,
            0x20000,
            64,
            |_, _| false
        ));
        assert_eq!(committed.load(Relaxed), 0);
        assert_eq!(
            untrack_and_decommit_range(&mut live, &committed, 0x20000),
            Some((0x20000, 0x21000))
        );
        assert_eq!(committed.load(Relaxed), 0);

        assert!(commit_and_track(
            &mut live,
            &committed,
            &peak,
            0x30000,
            64,
            |_, _| true
        ));
        assert_eq!(committed.load(Relaxed), PAGE as u64);

        // Re-allocating the same address without a free drops the previous credit.
        assert!(!commit_and_track(
            &mut live,
            &committed,
            &peak,
            0x30000,
            64,
            |_, _| false
        ));
        assert_eq!(committed.load(Relaxed), 0);
        assert_eq!(
            untrack_and_decommit_range(&mut live, &committed, 0x30000),
            Some((0x30000, 0x31000))
        );
        assert_eq!(committed.load(Relaxed), 0);
    }

    #[test]
    fn successful_overlapping_ranges_credit_shared_page_until_both_are_freed() {
        for free_first in [0x10000, 0x10100] {
            let mut live = BTreeMap::new();
            let committed = AtomicU64::new(0);
            let peak = AtomicU64::new(0);
            let a = 0x10000;
            let b = 0x10100;

            assert!(commit_and_track(
                &mut live,
                &committed,
                &peak,
                a,
                64,
                |_, _| true
            ));
            assert!(commit_and_track(
                &mut live,
                &committed,
                &peak,
                b,
                64,
                |_, _| true
            ));
            assert_eq!(committed.load(Relaxed), (2 * PAGE) as u64);
            assert_eq!(peak.load(Relaxed), (2 * PAGE) as u64);

            let free_second = if free_first == a { b } else { a };
            let first_span = untrack_and_decommit_range(&mut live, &committed, free_first).unwrap();
            assert!(first_span.0 >= first_span.1);
            assert_eq!(committed.load(Relaxed), PAGE as u64);

            let last_span = untrack_and_decommit_range(&mut live, &committed, free_second).unwrap();
            assert_eq!(last_span, (0x10000, 0x11000));
            assert_eq!(committed.load(Relaxed), 0);
        }
    }

    #[test]
    fn overflowing_page_spans_are_rejected_before_tracking_or_committing() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);

        for (at, len) in [(usize::MAX - 7, 16), (usize::MAX - PAGE + 1, 1)] {
            assert!(!commit_and_track(
                &mut live,
                &committed,
                &peak,
                at,
                len,
                |_, _| panic!("an overflowing span must not be committed")
            ));
        }

        assert!(live.is_empty());
        assert_eq!(committed.load(Relaxed), 0);
        assert_eq!(peak.load(Relaxed), 0);
    }

    #[test]
    fn whole_commit_skips_on_demand_only_with_abundant_ram_and_commit_headroom() {
        let gib = |n: u64| n << 30;
        // 16 GiB and 24 GiB systems must keep on-demand commit enabled.
        assert!(!should_skip_on_demand(gib(16), gib(14), gib(32)));
        assert!(!should_skip_on_demand(gib(24), gib(20), gib(32)));
        assert!(!should_skip_on_demand(gib(30) - 1, gib(24), gib(36)));
        // 32 GiB+ system under memory or commit pressure keeps on-demand commit enabled.
        assert!(!should_skip_on_demand(gib(32), gib(10) - 1, gib(40)));
        assert!(!should_skip_on_demand(gib(32), gib(20), gib(6) - 1));
        // 32 GiB+ / 64 GiB system at or above 10 GiB avail phys and 6 GiB avail commit
        // (including 64 GiB Windows hosts with ~8 GiB free dynamic-pagefile commit) skips churn.
        assert!(should_skip_on_demand(gib(30), gib(10), gib(6)));
        assert!(should_skip_on_demand(gib(31), gib(12), gib(8)));
        assert!(should_skip_on_demand(gib(64), gib(22), gib(8)));
        assert!(should_skip_on_demand(gib(64), gib(52), gib(60)));
    }

    #[test]
    fn abundant_physical_ram_thresholds_and_hysteresis() {
        let gib = |n: u64| n << 30;
        assert_eq!(HIGH_RAM_AVAIL_BYTES, gib(6));
        assert_eq!(HIGH_RAM_EXIT_BYTES, gib(4));

        assert!(!has_abundant_physical_ram(None));
        assert!(!has_abundant_physical_ram(Some(0)));
        assert!(!has_abundant_physical_ram(Some(HIGH_RAM_AVAIL_BYTES - 1)));
        assert!(has_abundant_physical_ram(Some(HIGH_RAM_AVAIL_BYTES)));
        assert!(has_abundant_physical_ram(Some(gib(12))));
        assert!(has_abundant_physical_ram(Some(gib(48))));

        // Inactive -> requires >= 6 GiB to enter.
        assert!(!next_abundant_physical_ram(false, None));
        assert!(!next_abundant_physical_ram(false, Some(gib(4))));
        assert!(!next_abundant_physical_ram(false, Some(gib(5))));
        assert!(!next_abundant_physical_ram(false, Some(HIGH_RAM_AVAIL_BYTES - 1)));
        assert!(next_abundant_physical_ram(false, Some(HIGH_RAM_AVAIL_BYTES)));

        // Active -> stays active down to 4 GiB, exits strictly below 4 GiB (or None).
        assert!(next_abundant_physical_ram(true, Some(gib(12))));
        assert!(next_abundant_physical_ram(true, Some(HIGH_RAM_AVAIL_BYTES - 1)));
        assert!(next_abundant_physical_ram(true, Some(gib(5))));
        assert!(next_abundant_physical_ram(true, Some(HIGH_RAM_EXIT_BYTES)));
        assert!(!next_abundant_physical_ram(true, Some(HIGH_RAM_EXIT_BYTES - 1)));
        assert!(!next_abundant_physical_ram(true, None));

        // After exit, 5 GiB stays inactive until free RAM recovers to >= 6 GiB.
        assert!(!next_abundant_physical_ram(false, Some(gib(5))));
        assert!(next_abundant_physical_ram(false, Some(gib(6))));
    }
}
