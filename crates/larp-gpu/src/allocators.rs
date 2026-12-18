//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and returned to the
//! thread that created it (or dropped if that thread has ended, or if that
//! thread already keeps [`HOME_MOST`] reset allocators of its kind). Keeping
//! reset allocators affine to their thread prevents a thread that records
//! dozens of lists a frame from rotating its allocators into lighter
//! threads' pools and inflating every pool's command-buffer high-water
//! mark. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether each opened host list takes its own dedicated allocator instead of
/// sharing one per thread/frame (`LARP_ALLOCATOR_PER_LIST`; on by default on an Intel
/// card under Windows, `crate::host::is_intel`, off on every other host, whose lists
/// take their allocators as before). From MaxiMaster3557's cnf-larp-arc-b580
/// (`ed0a635e`, #2246).
///
/// On Intel Arc Battlemage (`32.0.101.9175`), sharing one allocator across many
/// lists grows its command memory past the first 64 KiB piece (`0x8000_xxxx_f000`),
/// triggering `DXGI_ERROR_DEVICE_HUNG` GPU page faults; paired with
/// `LARP_LIST_CUT`, one allocator per list keeps every allocator within its
/// first piece and `FREE` keeps all allocators alive for reuse.
/// [`per_list`] from `LARP_ALLOCATOR_PER_LIST` and the host: a set value wins; else on on a
/// native-Windows Intel card that is not Alchemist. On an A750 one allocator a list made the
/// driver make and free memory in each list's `Reset`, half the title's render and recording
/// threads' time: shared, 96 -> 83 ms a frame with ray tracing, 80 -> 55 ms without (Arc VI's
/// larp-on-arc `34bdc9b`, no device loss).
fn per_list_for(env: Option<&str>, intel: bool, xe_hpg: bool) -> bool {
    match env.map(str::trim) {
        Some("0" | "off" | "false") => false,
        Some("1" | "on" | "true") => true,
        _ => intel && !xe_hpg,
    }
}

#[cfg(test)]
#[test]
fn alchemist_shares_allocators_battlemage_does_not_and_the_switch_wins() {
    assert!(!per_list_for(None, true, true), "Alchemist: shared");
    assert!(per_list_for(None, true, false), "other Intel (Battlemage): one a list");
    assert!(!per_list_for(None, false, false), "not Intel: shared");
    assert!(per_list_for(Some("1"), true, true));
    assert!(!per_list_for(Some(" 0 "), true, false));
}

fn per_list() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = per_list_for(
            std::env::var("LARP_ALLOCATOR_PER_LIST").ok().as_deref(),
            crate::host::is_intel(),
            crate::host::is_intel_xe_hpg(),
        );
        if on {
            tracing::info!(
                "command allocators: one allocator per host list (LARP_ALLOCATOR_PER_LIST=0: share per thread/frame)"
            );
        }
        on
    })
}

/// The kinds of allocator: for direct lists (both host queues run them,
/// `crate::queues::COMPUTE_TYPE`) and for the copy queue's.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 2] = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COPY];

/// The most reset allocators of one kind a thread's [`Home`] keeps for its
/// later lists; one given back past that is dropped ([`home_keeps`]). Above
/// what a thread opens at once in a frame times the frames whose lists are
/// still on the card, so steady recording takes them all back from its pool
/// (the report line counts the drops); a burst (a title making hundreds of
/// lists, open, at its start) is not kept for the run. A dropped allocator
/// is made again at the next need, with its command memory.
const HOME_MOST: usize = 16;

/// Whether a [`Home`] already keeping `kept` reset allocators of a kind keeps
/// one more: below [`HOME_MOST`], or always where command memory is never
/// released (`keep_all`, `crate::list::keep_command_memory`).
fn home_keeps(kept: usize, keep_all: bool) -> bool {
    keep_all || kept < HOME_MOST
}

/// One thread's reset-and-free allocators, by kind (LIFO for hot reuse).
struct Home<T> {
    by_kind: Mutex<[Vec<T>; 2]>,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self { by_kind: Mutex::new([Vec::new(), Vec::new()]) }
    }

    /// Keeps `item` for a later [`Home::pop`] if [`home_keeps`] lets it, else
    /// gives it back: the caller drops it once the pool is unlocked.
    fn keep(&self, kind: usize, item: T, keep_all: bool, free_count: &AtomicUsize) -> Option<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        if !home_keeps(by_kind[kind].len(), keep_all) {
            return Some(item);
        }
        by_kind[kind].push(item);
        free_count.fetch_add(1, Relaxed);
        None
    }

    fn pop(&self, kind: usize, free_count: &AtomicUsize) -> Option<T> {
        let item = self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
        if item.is_some() {
            free_count.fetch_sub(1, Relaxed);
        }
        item
    }

    fn drain_all(&self, free_count: &AtomicUsize) -> Vec<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = Vec::with_capacity(by_kind[DIRECT].len() + by_kind[COPY].len());
        for q in &mut *by_kind {
            free_count.fetch_sub(q.len(), Relaxed);
            drained.append(q);
        }
        drained
    }
}

/// Reset allocators currently held across all threads' [`Home`] pools.
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Bit layout of [`Pooled::bits`]:
/// - bits `0..32`: active lease count (`u32`)
/// - bit `32`: one list is currently recording on this allocator
/// - bit `33`: owned by a thread's [`Taken`] pool for the current frame
const LEASES_MASK: u64 = 0xFFFF_FFFF;
const RECORDING_BIT: u64 = 1u64 << 32;
const TAKEN_BIT: u64 = 1u64 << 33;

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    home: Weak<Home<Arc<Pooled>>>,
    /// Packed `(leases: u32, recording: bool, taken: bool)` for lock-free
    /// `claim`, `closed`, `Drop`, and `let_go`.
    bits: AtomicU64,
    /// The last frame a list was opened on it, for the counts.
    frame: AtomicU64,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed via `bits` (`RECORDING_BIT`
// and `LEASES_MASK`) first, so two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Ordering::AcqRel) {
            self.pooled.bits.fetch_and(!RECORDING_BIT, Ordering::Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let sub = 1u64 | if *self.recording.get_mut() { RECORDING_BIT } else { 0 };
        let prev = self.pooled.bits.fetch_sub(sub, Ordering::AcqRel);
        let next = prev - sub;
        if (next & LEASES_MASK) == 0 && (next & TAKEN_BIT) == 0 {
            free(self.pooled.clone());
        }
    }
}

/// Resets an allocator no lease and no thread holds and returns it to its
/// owning thread's [`Home`] pool, or drops it if that thread has ended or
/// its pool keeps [`HOME_MOST`] of its kind already. (Nothing else can reach
/// it: no thread takes it, no list is on it; so the card runs nothing
/// recorded from it, which is what both its reset and its release need.)
fn free(pooled: Arc<Pooled>) {
    let Some(home) = pooled.home.upgrade() else {
        return;
    };
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    if let Some(over) = home.keep(kind, pooled, crate::list::keep_command_memory(), &FREE_COUNT) {
        // Let go with the pool unlocked: the last reference to go (this one,
        // or the lease's being dropped) releases the allocator, a host call.
        COUNTS[DROPPED].fetch_add(1, Relaxed);
        drop(over);
    }
}

/// A thread's allocators for the frame, by kind, and its affine free pool.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 2],
    home: Option<Arc<Home<Arc<Pooled>>>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};

    use super::{
        COPY, DIRECT, HOME_MOST, Home, LEASES_MASK, RECORDING_BIT, TAKEN_BIT,
        drain_preserving_capacity, home_keeps,
    };

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn home_keeps_allocators_affine_per_thread_and_tracks_free_count() {
        let free_count = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        assert!(heavy.keep(DIRECT, "heavy-1", false, &free_count).is_none());
        assert!(heavy.keep(DIRECT, "heavy-2", false, &free_count).is_none());
        assert!(light.keep(DIRECT, "light-1", false, &free_count).is_none());
        assert!(light.keep(COPY, "light-copy", false, &free_count).is_none());
        assert_eq!(free_count.load(Relaxed), 4);

        assert_eq!(light.pop(DIRECT, &free_count), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free_count), None);
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free_count), Some("light-copy"));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn dropping_home_drains_buffered_items_and_invalidates_weak_return() {
        let free_count = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        assert!(home.keep(DIRECT, 10u32, false, &free_count).is_none());
        assert!(home.keep(COPY, 20u32, false, &free_count).is_none());
        assert_eq!(free_count.load(Relaxed), 2);

        let drained = home.drain_all(&free_count);
        assert_eq!(drained, [10, 20]);
        assert_eq!(free_count.load(Relaxed), 0);

        drop(home);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn atomic_state_bits_track_recording_leases_and_taken_without_overlap() {
        assert_eq!(LEASES_MASK & RECORDING_BIT, 0);
        assert_eq!(LEASES_MASK & TAKEN_BIT, 0);
        assert_eq!(RECORDING_BIT & TAKEN_BIT, 0);

        let bits = AtomicU64::new(TAKEN_BIT);
        // First claim sets RECORDING_BIT and increments leases to 1.
        let cur = bits.load(Ordering::Acquire);
        assert_eq!(cur & RECORDING_BIT, 0);
        bits.store((cur + 1) | RECORDING_BIT, Ordering::Release);
        assert_eq!(bits.load(Ordering::Acquire) & LEASES_MASK, 1);
        assert_ne!(bits.load(Ordering::Acquire) & RECORDING_BIT, 0);

        // Close clears RECORDING_BIT while keeping lease count 1 and TAKEN_BIT.
        bits.fetch_and(!RECORDING_BIT, Ordering::Release);
        assert_eq!(bits.load(Ordering::Acquire) & RECORDING_BIT, 0);
        assert_eq!(bits.load(Ordering::Acquire) & LEASES_MASK, 1);

        // let_go clears TAKEN_BIT while lease is still active (does not free yet).
        let prev = bits.fetch_and(!TAKEN_BIT, Ordering::AcqRel);
        assert_ne!(prev & TAKEN_BIT, 0);
        assert_eq!(prev & LEASES_MASK, 1);

        // Final Lease::drop transitions leases 1 -> 0 with TAKEN_BIT clear -> ready to free.
        let prev = bits.fetch_sub(1, Ordering::AcqRel);
        let next = prev - 1;
        assert_eq!(next & LEASES_MASK, 0);
        assert_eq!(next & TAKEN_BIT, 0);
    }

    #[test]
    fn home_keeps_below_its_most_and_always_where_command_memory_is_kept() {
        assert!(home_keeps(0, false));
        assert!(home_keeps(HOME_MOST - 1, false), "the last place below the most");
        assert!(!home_keeps(HOME_MOST, false), "full");
        assert!(!home_keeps(HOME_MOST + 600, false), "a startup burst");
        assert!(home_keeps(HOME_MOST, true), "command memory kept: no most");
        assert!(home_keeps(HOME_MOST + 600, true));
    }

    #[test]
    fn home_gives_back_what_it_does_not_keep_per_kind() {
        let free_count = AtomicUsize::new(0);
        let home = Home::new();
        for i in 0..HOME_MOST {
            assert!(home.keep(DIRECT, i, false, &free_count).is_none(), "kept below the most: {i}");
        }
        // Past the most, the very allocator given back comes back out to be
        // dropped, and the count of free ones stays at the most.
        assert_eq!(home.keep(DIRECT, 1000, false, &free_count), Some(1000));
        assert_eq!(home.keep(DIRECT, 1001, false, &free_count), Some(1001));
        assert_eq!(free_count.load(Relaxed), HOME_MOST);
        // The other kind has a most of its own.
        assert!(home.keep(COPY, 2000, false, &free_count).is_none(), "copy allocators: their own most");
        assert_eq!(free_count.load(Relaxed), HOME_MOST + 1);
        // What was kept comes out last first; nothing given back is in it.
        assert_eq!(home.pop(DIRECT, &free_count), Some(HOME_MOST - 1));
        let mut rest = Vec::new();
        while let Some(item) = home.pop(DIRECT, &free_count) {
            rest.push(item);
        }
        assert_eq!(rest.len(), HOME_MOST - 1);
        assert!(rest.iter().all(|&item| item < HOME_MOST), "a dropped allocator came back: {rest:?}");
        // A place freed by a pop is taken again.
        assert!(home.keep(DIRECT, 3000, false, &free_count).is_none());
        assert_eq!(home.pop(COPY, &free_count), Some(2000));
        assert_eq!(home.pop(DIRECT, &free_count), Some(3000));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn home_keeps_every_allocator_where_command_memory_is_never_released() {
        let free_count = AtomicUsize::new(0);
        let home = Home::new();
        let burst = HOME_MOST * 4;
        for i in 0..burst {
            assert!(home.keep(DIRECT, i, true, &free_count).is_none(), "dropped with command memory kept: {i}");
        }
        assert_eq!(free_count.load(Relaxed), burst);
        assert_eq!(home.drain_all(&free_count).len(), burst);
        assert_eq!(free_count.load(Relaxed), 0);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let prev = pooled.bits.fetch_and(!TAKEN_BIT, Ordering::AcqRel);
                if (prev & TAKEN_BIT) != 0 && (prev & LEASES_MASK) == 0 {
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
        if let Some(home) = self.home.take() {
            drop(home.drain_all(&FREE_COUNT));
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new()], home: None })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = if per_list() {
        let p = take(kind, false, None)?;
        claim(&p, frame);
        p
    } else {
        TAKEN
            .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
                let mut taken = taken.borrow_mut();
                if taken.frame != frame {
                    taken.let_go();
                    taken.frame = frame;
                }
                let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
                match found {
                    Some(p) => Ok(p),
                    None => {
                        let home = taken.home.get_or_insert_with(|| Arc::new(Home::new())).clone();
                        let p = take(kind, true, Some(&home))?;
                        claim(&p, frame);
                        taken.by_kind[kind].push(p.clone());
                        Ok(p)
                    }
                }
            })
            .unwrap_or_else(|_| {
                // The thread is ending: one allocator for this list alone.
                let p = take(kind, false, None)?;
                claim(&p, frame);
                Ok(p)
            })?
    };
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut cur = pooled.bits.load(Ordering::Acquire);
    loop {
        if (cur & RECORDING_BIT) != 0 {
            return false;
        }
        let next = (cur + 1) | RECORDING_BIT;
        match pooled
            .bits
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if pooled.frame.swap(frame, Relaxed) != frame {
                    COUNTS[USED].fetch_add(1, Relaxed);
                }
                return true;
            }
            Err(actual) => cur = actual,
        }
    }
}

/// A reset allocator of `kind`, kept in this thread's [`Home`] pool or made,
/// taken by a thread (`taken`) or by one list alone.
fn take(kind: usize, taken: bool, home: Option<&Arc<Home<Arc<Pooled>>>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| h.pop(kind, &FREE_COUNT));
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                bits: AtomicU64::new(0),
                frame: AtomicU64::new(0),
            })
        }
    };
    if taken {
        pooled.bits.fetch_or(TAKEN_BIT, Ordering::AcqRel);
    } else {
        pooled.bits.fetch_and(!TAKEN_BIT, Ordering::AcqRel);
    }
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const DROPPED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]), reset allocators dropped as their thread's pool kept
/// [`HOME_MOST`] of their kind ([`free`]); and allocators alive.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): untouched host lists skipped without
/// submission (`crate::host::HostList::untouched`: no draw, dispatch, copy,
/// clear, texture state, barrier, or bottom-of-pipe write).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// An untouched host list with no work was skipped without submission (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn skipped_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped, dropped] =
        [USED, RESET, LISTS, SKIPPED, DROPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE_COUNT.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists skipped as untouched (no work or barriers) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {:.1} reset and dropped as their thread kept {HOME_MOST} of their \
         kind; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        dropped as f64 / frames,
        skipped as f64 / frames,
    );
}
