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
//!
//! At the system's commit limit an allocation's commit is tried again a few
//! times, the live allocations' lock let go meanwhile so a free can give
//! pages back ([`COMMIT_RETRIES`]); still refused, the allocation stays
//! live and uncommitted, its pages committed one by one as they are touched,
//! and a page the handler cannot commit either is recorded
//! (`larp_core::commit`) and left to the crash report.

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
    /// Its eager commit was refused: its pages are committed as they are
    /// touched ([`install`]'s handler).
    commit_failed: bool,
}

/// Tries of a commit refused at the commit limit, again, after a yield
/// each: a free on another thread meanwhile gives commit back.
const COMMIT_RETRIES: usize = 3;
/// Refused commits said in full before only the powers of two are.
const SAID_REFUSALS: u64 = 8;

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
            commit_failed: false,
        },
    ) && previous.eager_commit_credit > 0
    {
        committed.fetch_sub(previous.eager_commit_credit, Relaxed);
    }
    let range = live.get_mut(&at).expect("the range was just inserted");
    if !commit(from, to - from) {
        range.commit_failed = true;
        return false;
    }
    credit(range, committed, peak, (to - from) as u64);
    true
}

/// Credits `bytes` committed eagerly to `range`.
fn credit(range: &mut LiveRange, committed: &AtomicU64, peak: &AtomicU64, bytes: u64) {
    range.eager_commit_credit = bytes;
    range.commit_failed = false;
    let now = committed.fetch_add(bytes, Relaxed) + bytes;
    peak.fetch_max(now, Relaxed);
}

/// How a commit tried again for a live allocation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recommit {
    /// The allocation `(at, len)` is no longer live with its commit
    /// refused (freed, or handed out again and committed): nothing tried.
    Gone,
    Committed,
    Refused,
}

/// Tries again the commit of `[at, at + len)`, if that is still a live
/// allocation whose commit was refused: a free while the lock was let go
/// may have given its pages back, and they must not be committed again.
fn recommit_if_still_failed(
    live: &mut BTreeMap<usize, LiveRange>,
    committed: &AtomicU64,
    peak: &AtomicU64,
    at: usize,
    len: usize,
    commit: impl FnOnce(usize, usize) -> bool,
) -> Recommit {
    let len = len.max(1);
    let Some(range) = live.get_mut(&at).filter(|r| r.len == len && r.commit_failed) else {
        return Recommit::Gone;
    };
    let Some((from, to)) = page_span(at, len) else {
        return Recommit::Gone;
    };
    if !commit(from, to - from) {
        return Recommit::Refused;
    }
    credit(range, committed, peak, (to - from) as u64);
    Recommit::Committed
}

/// Commits `[from, from + bytes)` of the heap, timed and counted; the
/// host's error if it refused.
fn commit_pages(from: usize, bytes: usize) -> Result<(), std::io::Error> {
    let started = std::time::Instant::now();
    // SAFETY: pages of the heap's reservation; committing a committed page
    // leaves it as it is.
    let done = unsafe { VirtualAlloc(from as *const _, bytes, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
    // Read before anything else can set the thread's last error.
    let error = done.is_null().then(std::io::Error::last_os_error);
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    error.map_or(Ok(()), Err)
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
    let mut refused = None;
    let ok = commit_and_track(&mut live(), &COUNTS[0], &COUNTS[1], at, len, |from, bytes| {
        commit_pages(from, bytes).map_err(|e| refused = Some(e)).is_ok()
    });
    if ok {
        return;
    }
    // The range overflows the address space: nothing was tried.
    let Some(mut error) = refused else {
        refused_commit(at, len, None);
        return;
    };
    // At the commit limit, again after a yield, without the lock: a free on
    // another thread can give pages back meanwhile.
    for _ in 0..COMMIT_RETRIES {
        if !larp_core::commit::is_commitment_limit(&error) {
            break;
        }
        std::thread::yield_now();
        let mut again = None;
        let outcome = recommit_if_still_failed(&mut live(), &COUNTS[0], &COUNTS[1], at, len, |from, bytes| {
            commit_pages(from, bytes).map_err(|e| again = Some(e)).is_ok()
        });
        match (outcome, again) {
            (Recommit::Refused, Some(e)) => error = e,
            // Committed, or no longer this allocation's to commit.
            _ => return,
        }
    }
    if larp_core::commit::is_commitment_limit(&error) {
        larp_core::commit::record_failure(
            larp_core::commit::Subsystem::WriteCombinedHeap,
            at,
            len,
            larp_core::commit::ERROR_COMMITMENT_LIMIT,
        );
    }
    refused_commit(at, len, Some(&error));
}

/// An allocation whose eager commit stays refused (`error`, `None` for a
/// range past the address space): counted, and said for the first
/// [`SAID_REFUSALS`] and then at each power of two.
fn refused_commit(at: usize, len: usize, error: Option<&std::io::Error>) {
    let n = COUNTS[3].fetch_add(1, Relaxed) + 1;
    if n > SAID_REFUSALS && !n.is_power_of_two() {
        return;
    }
    let error = error.map_or_else(|| "the range overflows the address space".to_owned(), ToString::to_string);
    let figures = larp_core::commit::system_commit_mib();
    tracing::error!(
        at = format_args!("{at:#x}"),
        len,
        error,
        refused = n,
        committed_mib = figures.map(|f| f.committed_mib),
        limit_mib = figures.map(|f| f.limit_mib),
        "write-combined heap: an allocation's pages could not be committed; they are committed as they are \
         touched (said for the first {SAID_REFUSALS}, then at each power of two)"
    );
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

/// Whether `at` lies in a live allocation of `live` whose eager commit was
/// refused.
fn refused_live_at(live: &BTreeMap<usize, LiveRange>, at: usize) -> bool {
    live.range(..=at)
        .next_back()
        .is_some_and(|(&start, range)| range.commit_failed && at - start < range.len)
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
        let commit = || unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
        // Refused (the commit limit): again after a yield, a few times, with
        // no lock held and nothing allocated; then recorded for the crash
        // report, which this fault, passed on, ends in.
        let mut done = commit();
        for _ in 0..COMMIT_RETRIES {
            if !done.is_null() {
                break;
            }
            std::thread::yield_now();
            done = commit();
        }
        if done.is_null() {
            // `raw_os_error` of the last error: a plain code, no allocation.
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            larp_core::commit::record_failure(larp_core::commit::Subsystem::WriteCombinedFault, page, PAGE, code);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[2].fetch_add(1, Relaxed) < 8 {
            // A page of a live allocation whose eager commit was refused is
            // that allocation's, not an access outside it. Only looked up if
            // the lock is free: a handler never waits for it.
            let of_refused = match LIVE.try_lock() {
                Ok(live) => refused_live_at(&live, at),
                Err(std::sync::TryLockError::Poisoned(e)) => refused_live_at(&e.into_inner(), at),
                Err(std::sync::TryLockError::WouldBlock) => false,
            };
            if of_refused {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.ExceptionAddress as usize),
                    write = what == 1,
                    "write-combined heap: a page of an uncommitted live allocation was committed on fault"
                );
            } else {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.ExceptionAddress as usize),
                    write = what == 1,
                    "write-combined heap: an access outside a live allocation, its page committed"
                );
            }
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
    fn a_refused_commit_marks_the_range_and_a_retry_commits_only_a_still_refused_range() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let a = 0x40000;

        assert!(!commit_and_track(&mut live, &committed, &peak, a, 64, |_, _| false));
        assert!(live[&a].commit_failed);
        // Refused again: still marked, nothing credited.
        let refused = recommit_if_still_failed(&mut live, &committed, &peak, a, 64, |_, _| false);
        assert_eq!(refused, Recommit::Refused);
        assert!(live[&a].commit_failed);
        assert_eq!(committed.load(Relaxed), 0);
        // Committed on a retry: credited and no longer marked.
        let mut asked = None;
        let retried = recommit_if_still_failed(&mut live, &committed, &peak, a, 64, |from, bytes| {
            asked = Some((from, bytes));
            true
        });
        assert_eq!(retried, Recommit::Committed);
        assert_eq!(asked, Some((0x40000, PAGE)));
        assert!(!live[&a].commit_failed);
        assert_eq!(committed.load(Relaxed), PAGE as u64);
        assert_eq!(peak.load(Relaxed), PAGE as u64);
        // Committed now: a later retry touches nothing.
        let again = recommit_if_still_failed(&mut live, &committed, &peak, a, 64, |_, _| {
            panic!("a committed range is not committed again")
        });
        assert_eq!(again, Recommit::Gone);
        assert_eq!(untrack_and_decommit_range(&mut live, &committed, a), Some((0x40000, 0x41000)));
        assert_eq!(committed.load(Relaxed), 0);
    }

    #[test]
    fn a_retry_never_commits_a_range_freed_or_handed_out_again_meanwhile() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let a = 0x50000;
        let never = |_: usize, _: usize| -> bool { panic!("a range no longer refused is not committed") };

        // Freed while the lock was let go: its pages went back.
        assert!(!commit_and_track(&mut live, &committed, &peak, a, 64, |_, _| false));
        untrack_and_decommit_range(&mut live, &committed, a).unwrap();
        assert_eq!(recommit_if_still_failed(&mut live, &committed, &peak, a, 64, never), Recommit::Gone);
        assert!(live.is_empty());

        // Handed out again at the same address with another size.
        assert!(!commit_and_track(&mut live, &committed, &peak, a, 64, |_, _| false));
        untrack_and_decommit_range(&mut live, &committed, a).unwrap();
        assert!(!commit_and_track(&mut live, &committed, &peak, a, 0x2000, |_, _| false));
        assert_eq!(recommit_if_still_failed(&mut live, &committed, &peak, a, 64, never), Recommit::Gone);
        assert!(live[&a].commit_failed, "the new allocation's own mark is kept");

        // Handed out again with the same size and committed by its own call.
        untrack_and_decommit_range(&mut live, &committed, a).unwrap();
        assert!(commit_and_track(&mut live, &committed, &peak, a, 64, |_, _| true));
        assert_eq!(recommit_if_still_failed(&mut live, &committed, &peak, a, 64, never), Recommit::Gone);
        assert_eq!(committed.load(Relaxed), PAGE as u64, "credited once");
    }

    #[test]
    fn a_fault_is_told_as_a_refused_allocations_only_inside_one() {
        let mut live = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let (refused, fine) = (0x60000, 0x70000);
        assert!(!commit_and_track(&mut live, &committed, &peak, refused, 0x1800, |_, _| false));
        assert!(commit_and_track(&mut live, &committed, &peak, fine, 0x1800, |_, _| true));

        assert!(refused_live_at(&live, refused));
        assert!(refused_live_at(&live, refused + 0x17ff));
        // Past its end (the rest of its last page), a committed allocation,
        // below every allocation and above the last.
        assert!(!refused_live_at(&live, refused + 0x1800));
        assert!(!refused_live_at(&live, fine + 0x10));
        assert!(!refused_live_at(&live, refused - 1));
        assert!(!refused_live_at(&live, fine + 0x10_0000));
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
