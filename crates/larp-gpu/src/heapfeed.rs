//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, RingHeap, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own, or a file/storage read, into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    set_hooked(true);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    is_hooked() && !is_not_fed()
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if is_not_fed() {
        return false;
    }
    if made() {
        return true;
    }
    if !is_hooked() {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if mark_not_fed() {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    watch_range().1 != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
}

#[cfg(test)]
pub(crate) fn test_upload(buffer: ID3D12Resource, len: u64) -> Queued {
    Queued { buffer, offset: 0, arena: None, at: 0, len, pieces: 1 }
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// Maximum announcement size buffered into cached RAM for coalescing before
/// upload staging (`heapfeed` write coalescer). Set to 64 KiB to absorb
/// transient page releases cleanly without triggering `pending_conflicts()`
/// mid-submission flushes.
const SMALL_MAX: usize = 64 << 10;
/// Default maximum byte gap between two buffered fed-heap writes that may be
/// bridged (from CPU title memory, only when outside `cards_own`) into a single
/// sequential staging write and `CopyBufferRegion` (covers the ~670-byte gaps
/// between small writes into consecutive draw records as well as 4 KiB page
/// coalescing).
const COALESCE_GAP: u64 = 4096;
/// Maximum cached-RAM scratch buffered before forcing a flush to upload staging.
/// Sized to 16 MiB so multi-megabyte Downtown sends do not overflow mid-submission.
const SCRATCH_CAP: usize = 16 << 20;
/// Maximum buffered small writes. `SCRATCH_CAP` bounds the snapshotted payload
/// bytes, but each announcement also keeps a `SmallWrite` and each flush plan a
/// `CoalescedBlock` per sparse write, so the count is capped separately: the
/// metadata peak stays below `MAX_PENDING_WRITES * (16 + 40)` B (~896 KiB on
/// x64, still under 1 MiB) however small the payload writes are.
const MAX_PENDING_WRITES: usize = 16384;
/// Maximum length of a single coalesced upload span (caps both `block_buf` and
/// per-block upload staging allocation even under sparse 1-byte writes, while
/// staying well below `Staging::ARENA_PIECE_MOST` = 4 MiB).
const MAX_SPAN_BYTES: u64 = 512 << 10;
/// Maximum total gap bytes bridged across one flush batch: upload memory and bus
/// traffic one flush may add to its payload. Gaps over 64 B may take three
/// quarters of it ([`coalesce_spans_into`]), which holds the ~500 KB of a flush
/// full of draw records.
const MAX_BRIDGED_GAP_BYTES: u64 = 1 << 20;

/// Whether small heap-feed write coalescing is enabled (`LARP_HEAP_COALESCE`
/// defaults to on; `0`/`off`/`false`/`no` preserves exact announcement ranges).
pub fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_HEAP_COALESCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Whether a small write of `next` bytes must flush first: the buffered
/// metadata (write count) or the snapshot scratch (payload bytes) would exceed
/// its cap. Both are bounded independently of how small the writes are.
fn pending_over_cap(pending: usize, scratch: usize, next: usize) -> bool {
    pending >= MAX_PENDING_WRITES || scratch + next > SCRATCH_CAP
}

/// A snapshotted small fed-heap write buffered in `Feed::scratch`.
/// Every entry has `len > 0`, so `scratch_off` is strictly monotonically
/// increasing in chronological capture order across partial flush retries.
/// At most `MAX_PENDING_WRITES` entries are buffered ([`pending_over_cap`]),
/// bounding the coalescer's metadata independently of the payload bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallWrite {
    at: u64,
    scratch_off: u32,
    len: u32,
}

/// A coalesced `[start, end)` upload span referencing a contiguous slice
/// `writes[first..first + count]` inside the sorted `writes` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedBlock {
    start: u64,
    end: u64,
    first: usize,
    count: usize,
    has_overlap: bool,
    has_gap: bool,
}

/// Merges `cards_own` with already-queued copy destinations (`extra` `(at, len)`
/// relative to `heap_start`) into sorted, disjoint `[from, to)` title-address
/// intervals in `out` so gap bridging never reads live CPU memory over an
/// earlier queued snapshot or GPU-owned range.
fn merge_skip_ranges(
    cards_own: &[(usize, usize)],
    heap_start: usize,
    extra: impl IntoIterator<Item = (u64, u64)>,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    out.extend_from_slice(cards_own);
    for (at, len) in extra {
        let from = heap_start.saturating_add(at as usize);
        let to = from.saturating_add(len as usize);
        if from < to {
            out.push((from, to));
        }
    }
    if out.len() <= 1 {
        return;
    }
    out.sort_unstable_by_key(|&(a, b)| (a, b));
    let mut write = 0usize;
    for read in 1..out.len() {
        let (a, b) = out[read];
        if a <= out[write].1 {
            if b > out[write].1 {
                out[write].1 = b;
            }
        } else {
            write += 1;
            out[write] = (a, b);
        }
    }
    out.truncate(write + 1);
}

/// Returns the maximum bridgeable gap in bytes for [`Feed::flush_pending`].
/// Disabled before `cards_own` is populated, under `LARP_HEAP_CHECK=1`, or
/// while retained writes are retrying after an OOM drain of `self.queued`.
#[inline]
fn effective_max_gap(cards_own_empty: bool, check_active: bool, forbid_gap_until_drained: bool) -> u64 {
    if cards_own_empty || check_active || forbid_gap_until_drained {
        0
    } else {
        COALESCE_GAP
    }
}

/// Returns whether `[from, to)` intersects any sorted, disjoint range in `skip`.
fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Groups `writes` in-place into strictly disjoint coalesced `[start, end)`
/// blocks appended to `out`.
///
/// Strictly overlapping writes (`w.at < last.end`) always merge into the active
/// block so adjacent emitted blocks never overlap (preserving chronological
/// last-writer-wins across `copy_runs`). Touching writes merge while the span
/// stays within `max_span`. Gaps up to `max_gap` merge when `max_gap > 0`, the
/// title-memory gap `[heap_start + last.end, heap_start + w.at)` does not
/// intersect `cards_own`, the resulting span stays within `max_span`, and
/// cumulative bridged gap bytes stay within `max_total_gap` (reserving 25% of
/// `max_total_gap` for narrow `<= 64` B gaps so high-address pools are not
/// starved under large `max_gap`).
fn coalesce_spans_into(
    writes: &mut [SmallWrite],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    out.clear();
    if writes.is_empty() {
        return;
    }
    writes.sort_unstable_by_key(|w| (w.at, w.scratch_off));
    let mut bridged_gap_total: u64 = 0;
    let large_gap_budget = (max_total_gap * 3) / 4;
    for (idx, &w) in writes.iter().enumerate() {
        let w_end = w.at + u64::from(w.len);
        let merged = if let Some(last) = out.last_mut() {
            if w.at < last.end {
                if w_end > last.end {
                    last.end = w_end;
                }
                last.count += 1;
                last.has_overlap = true;
                true
            } else if w.at == last.end {
                if w_end - last.start <= max_span {
                    last.end = w_end;
                    last.count += 1;
                    true
                } else {
                    false
                }
            } else {
                let gap = w.at - last.end;
                let gap_cap = if gap <= 64 { max_total_gap } else { large_gap_budget };
                if max_gap > 0
                    && gap <= max_gap
                    && w_end - last.start <= max_span
                    && bridged_gap_total.saturating_add(gap) <= gap_cap
                {
                    let gap_from = heap_start.saturating_add(last.end as usize);
                    let gap_to = heap_start.saturating_add(w.at as usize);
                    if !intersects_sorted(gap_from, gap_to, cards_own) {
                        bridged_gap_total += gap;
                        last.end = w_end;
                        last.count += 1;
                        last.has_gap = true;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !merged {
            out.push(CoalescedBlock {
                start: w.at,
                end: w_end,
                first: idx,
                count: 1,
                has_overlap: false,
                has_gap: false,
            });
        }
    }
    // Split any oversized overlap chain into strictly disjoint `<= max_span`
    // windows so `block_buf` and upload staging stay bounded while preserving
    // chronological last-writer-wins semantics across the shared `group`.
    let cap = max_span.max(1);
    if out.iter().any(|b| b.end - b.start > cap) {
        let mut split = Vec::with_capacity(out.len());
        for b in out.drain(..) {
            if b.end - b.start <= cap {
                split.push(b);
            } else {
                let mut cur = b.start;
                while cur < b.end {
                    let next = cur.saturating_add(cap).min(b.end);
                    split.push(CoalescedBlock {
                        start: cur,
                        end: next,
                        first: b.first,
                        count: b.count,
                        has_overlap: b.has_overlap,
                        has_gap: b.has_gap,
                    });
                    cur = next;
                }
            }
        }
        *out = split;
    }
}

/// If the chronologically latest write in `group` covers all of
/// `[span_start, span_end)`, returns it so the caller can stream it directly
/// into staging without reading gaps or replaying dominated older snapshots.
fn covering_latest(span_start: u64, span_end: u64, group: &[SmallWrite]) -> Option<SmallWrite> {
    let latest = *group.iter().max_by_key(|w| w.scratch_off)?;
    (latest.at <= span_start && latest.at + u64::from(latest.len) >= span_end).then_some(latest)
}

/// Assembles the exact bytes for coalesced block `[span_start, span_end)` into
/// `out`: scans `group` to fill uncovered gaps via `read_gap(heap_offset, dst)`
/// (only called for gaps verified outside `cards_own`, where title memory is
/// CPU-owned), then sorts `group` by chronological `scratch_off` and replays
/// all snapshotted writes clipped to `[span_start, span_end)` so later
/// overlapping writes win byte-for-byte.
fn assemble_block(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    scratch: &[u8],
    out: &mut Vec<u8>,
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    let block_len = (span_end - span_start) as usize;
    out.resize(block_len, 0);
    if group.len() > 1 && !group.is_sorted_by_key(|w| w.at) {
        group.sort_unstable_by_key(|w| w.at);
    }
    let mut cursor = span_start;
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        if a > cursor {
            let gap_len = (a - cursor) as usize;
            let dst_off = (cursor - span_start) as usize;
            read_gap(cursor, &mut out[dst_off..dst_off + gap_len]);
        }
        if b > cursor {
            cursor = b;
        }
    }
    if cursor < span_end {
        let gap_len = (span_end - cursor) as usize;
        let dst_off = (cursor - span_start) as usize;
        read_gap(cursor, &mut out[dst_off..dst_off + gap_len]);
    }
    if group.len() > 1 {
        group.sort_unstable_by_key(|w| w.scratch_off);
    }
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        let dst_off = (a - span_start) as usize;
        let trim = (a - w.at) as usize;
        let len = (b - a) as usize;
        let src_off = w.scratch_off as usize + trim;
        out[dst_off..dst_off + len].copy_from_slice(&scratch[src_off..src_off + len]);
    }
}

/// Compacts `scratch` slice in-place to retain only the bytes referenced by
/// `pending`, preserving chronological `scratch_off` ordering. Returns the new
/// compacted length.
fn compact_pending_slice(pending: &mut [SmallWrite], scratch: &mut [u8]) -> usize {
    if pending.is_empty() {
        return 0;
    }
    pending.sort_unstable_by_key(|w| w.scratch_off);
    let mut new_off = 0usize;
    for w in pending.iter_mut() {
        let old_off = w.scratch_off as usize;
        let len = w.len as usize;
        if old_off != new_off {
            scratch.copy_within(old_off..old_off + len, new_off);
        }
        w.scratch_off = new_off as u32;
        new_off += len;
    }
    new_off
}

/// Compacts `scratch` in-place to retain only the bytes referenced by `pending`,
/// preserving chronological `scratch_off` ordering.
#[cfg_attr(not(test), allow(dead_code))]
fn compact_pending_writes(pending: &mut [SmallWrite], scratch: &mut Vec<u8>) {
    let new_off = compact_pending_slice(pending, scratch.as_mut_slice());
    scratch.truncate(new_off);
}

/// Tracks unlocked copies executing outside `FEED` for one generation so
/// `drain_for_send` / `flush_pending` wait only for copies reserved in that
/// generation and never stall on new announcements in the next generation.
pub(crate) struct InFlight {
    count: AtomicUsize,
    waiters: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

impl InFlight {
    pub(crate) fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline]
    pub(crate) fn begin(&self) {
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn end(&self) {
        if self.count.fetch_sub(1, Ordering::SeqCst) == 1 && self.waiters.load(Ordering::SeqCst) != 0 {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    #[inline]
    pub(crate) fn active(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    pub(crate) fn wait_zero(&self) {
        for _ in 0..64 {
            if self.count.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while self.count.load(Ordering::SeqCst) != 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.waiters.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard decrementing an [`InFlight`] counter when an unlocked copy finishes
/// or unwinds.
pub(crate) struct InFlightGuard {
    group: Arc<InFlight>,
}

impl InFlightGuard {
    pub(crate) fn new(group: Arc<InFlight>) -> Self {
        group.begin();
        Self { group }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.group.end();
    }
}

/// Fixed-capacity cached-RAM slab for buffered small writes (`<= SMALL_MAX`).
/// Never reallocates, so disjoint `[scratch_off, scratch_off + len)` ranges
/// reserved under `FEED` can be copied concurrently with `FEED` unlocked.
struct ScratchSlab {
    ptr: *mut u8,
    cap: usize,
    in_flight: InFlight,
}

// SAFETY: `ptr` points to a fixed `cap`-byte heap allocation that never moves
// until `ScratchSlab::drop`; writers reserve strictly disjoint sub-ranges under
// `FEED`, and readers only inspect bytes after `in_flight.wait_zero()`.
unsafe impl Send for ScratchSlab {}
unsafe impl Sync for ScratchSlab {}

impl ScratchSlab {
    fn new(cap: usize) -> Arc<Self> {
        let buf = vec![0u8; cap].into_boxed_slice();
        let ptr = Box::into_raw(buf).cast::<u8>();
        Arc::new(Self { ptr, cap, in_flight: InFlight::new() })
    }

    /// Returns `&[u8]` over `[0..len)`.
    ///
    /// # Safety
    /// `len <= self.cap` and `self.in_flight` must have reached zero with no
    /// concurrent writers reserving ranges in this slab.
    #[inline]
    unsafe fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: caller guarantees `len <= self.cap` and no active writers.
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    /// Returns `&mut [u8]` over `[0..len)`.
    ///
    /// # Safety
    /// `len <= self.cap`, caller holds exclusive ownership of the slab (e.g.
    /// under `FEED`), and `self.in_flight` is zero.
    #[inline]
    unsafe fn as_mut_slice(&self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: caller guarantees exclusive access and no active writers.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for ScratchSlab {
    fn drop(&mut self) {
        let raw = std::ptr::slice_from_raw_parts_mut(self.ptr, self.cap);
        // SAFETY: `self.ptr` and `self.cap` were created by `Box::into_raw` on
        // a `Box<[u8]>` in `ScratchSlab::new`.
        unsafe { drop(Box::from_raw(raw)) };
    }
}

/// RAII guard decrementing a [`ScratchSlab`]'s `in_flight` counter when a
/// batch of unlocked small writes completes or unwinds.
struct SlabGuard {
    slab: Arc<ScratchSlab>,
}

impl SlabGuard {
    #[inline]
    fn new(slab: Arc<ScratchSlab>) -> Self {
        slab.in_flight.begin();
        Self { slab }
    }
}

impl Drop for SlabGuard {
    #[inline]
    fn drop(&mut self) {
        self.slab.in_flight.end();
    }
}

/// Deferred small-write copy into a reserved slice of a [`ScratchSlab`].
/// Lifetime of the backing slab and its `in_flight` guard is held once per
/// unique slab on [`PendingCopies`] instead of cloning `Arc<ScratchSlab>` and
/// taking `SeqCst` atomics per range.
#[derive(Clone, Copy)]
struct DeferredSmall {
    from: usize,
    dst: *mut u8,
    len: usize,
}

impl DeferredSmall {
    #[inline]
    fn execute(self) {
        take(self.from, self.dst, self.len);
    }
}

/// Coalesced mid-submission flush detached under `FEED` so write-combined
/// upload staging copies execute unlocked in [`PendingCopies::execute_all`],
/// guarded by `Feed::in_flight_large` so `DetachedSend::materialize` always
/// waits for completion before recording GPU copies.
struct DeferredFlush {
    writes: Vec<SmallWrite>,
    slab: Option<Arc<ScratchSlab>>,
    scratch_used: usize,
    blocks: Vec<CoalescedBlock>,
    gap_scratch: Vec<u8>,
    dst_ptrs: Vec<*mut u8>,
    block_buf: Vec<u8>,
    keep_buffers: Vec<ID3D12Resource>,
}

impl DeferredFlush {
    fn execute(mut self) {
        // SAFETY: `self.slab` was detached from `FEED` after `in_flight == 0`,
        // so no concurrent writers can touch it.
        let scratch_slice = self
            .slab
            .as_ref()
            .map_or(&[][..], |s| unsafe { s.as_slice(self.scratch_used) });
        let mut gap_cursor = 0usize;
        for (block, dst) in self.blocks.iter().zip(self.dst_ptrs.iter().copied()) {
            let group = &mut self.writes[block.first..block.first + block.count];
            // SAFETY: `dst` is an exclusively cut upload staging slice of
            // `block.end - block.start` bytes, kept alive by `self.keep_buffers`
            // and pinned in `Staging` until `large_guard` releases.
            unsafe {
                materialize_block_from_gaps(
                    block,
                    group,
                    scratch_slice,
                    &self.gap_scratch,
                    &mut gap_cursor,
                    &mut self.block_buf,
                    dst,
                );
            }
        }
        debug_assert_eq!(gap_cursor, self.gap_scratch.len());
        drop(self.keep_buffers);
        self.writes.clear();
        if self.writes.capacity() > 65536 {
            self.writes.shrink_to(65536);
        }
        self.blocks.clear();
        if self.blocks.capacity() > 65536 {
            self.blocks.shrink_to(65536);
        }
        self.gap_scratch.clear();
        if self.gap_scratch.capacity() > MAX_BRIDGED_GAP_BYTES as usize {
            self.gap_scratch.shrink_to(65536);
        }
        if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
            self.block_buf.clear();
            self.block_buf.shrink_to(65536);
        }
        return_drain_scratch(DrainScratch {
            writes: self.writes,
            slab: self.slab,
            blocks: self.blocks,
            gap_scratch: self.gap_scratch,
            block_buf: self.block_buf,
        });
    }
}

/// Deferred direct copy into a reserved staging [`Piece`].
/// Lifetime of the backing upload buffer(s) and `InFlightGuard` is held once
/// per batch on [`PendingCopies`] instead of cloning COM resources and taking
/// `SeqCst` atomics per range.
#[derive(Clone, Copy)]
struct DeferredLarge {
    from: usize,
    dst: *mut u8,
    len: usize,
}

impl DeferredLarge {
    #[inline]
    fn execute(self) {
        take(self.from, self.dst, self.len);
    }
}

enum PendingCopy {
    Small(DeferredSmall),
    Large(DeferredLarge, ID3D12Resource),
}

/// Outcome of reserving a range in [`Feed::queue`].
enum QueueOutcome {
    /// Range reserved (and optionally deferred for unlocked copy outside `FEED`).
    Done(Option<PendingCopy>),
    /// Small-write scratch flush needs in-flight copies in this slab to finish first.
    NeedWait(Arc<ScratchSlab>),
    /// Small-write path needs a fresh 16 MiB [`ScratchSlab`] allocated unlocked.
    NeedSlab,
    /// Upload staging needs a new arena or standalone buffer made unlocked.
    NeedMemory(Want),
}

/// Stack-first list of unlocked copies reserved during one `FEED` critical section.
/// Holds at most ONE [`SlabGuard`] per unique [`ScratchSlab`] for all
/// `DeferredSmall` copies and at most ONE [`InFlightGuard`] plus deduplicated
/// [`ID3D12Resource`] refs for all `DeferredFlush`/`DeferredLarge` copies in the
/// batch, eliminating per-range `Arc` / COM refcount and `SeqCst` atomic RMWs.
struct PendingCopies {
    inline_small: [DeferredSmall; OUTSIDE_INLINE],
    inline_small_len: usize,
    spilled_small: Vec<DeferredSmall>,
    small_slab: Option<SlabGuard>,
    extra_small_slabs: Vec<SlabGuard>,
    deferred_flushes: Vec<DeferredFlush>,
    inline_large: [DeferredLarge; OUTSIDE_INLINE],
    inline_large_len: usize,
    spilled_large: Vec<DeferredLarge>,
    large_buffers: Vec<ID3D12Resource>,
    large_guard: Option<InFlightGuard>,
}

impl PendingCopies {
    #[inline]
    fn new() -> Self {
        Self {
            inline_small: [DeferredSmall { from: 0, dst: std::ptr::null_mut(), len: 0 }; OUTSIDE_INLINE],
            inline_small_len: 0,
            spilled_small: Vec::new(),
            small_slab: None,
            extra_small_slabs: Vec::new(),
            deferred_flushes: Vec::new(),
            inline_large: [DeferredLarge { from: 0, dst: std::ptr::null_mut(), len: 0 }; OUTSIDE_INLINE],
            inline_large_len: 0,
            spilled_large: Vec::new(),
            large_buffers: Vec::new(),
            large_guard: None,
        }
    }

    #[inline]
    fn push_small(&mut self, copy: DeferredSmall, slab: &Arc<ScratchSlab>) {
        if let Some(g) = &self.small_slab {
            if !Arc::ptr_eq(&g.slab, slab)
                && !self.extra_small_slabs.iter().any(|e| Arc::ptr_eq(&e.slab, slab))
            {
                self.extra_small_slabs.push(SlabGuard::new(Arc::clone(slab)));
            }
        } else {
            self.small_slab = Some(SlabGuard::new(Arc::clone(slab)));
        }
        if self.inline_small_len < OUTSIDE_INLINE {
            self.inline_small[self.inline_small_len] = copy;
            self.inline_small_len += 1;
        } else {
            self.spilled_small.push(copy);
        }
    }

    #[inline]
    fn push_flush(&mut self, flush: DeferredFlush, feed: &mut Feed) {
        if self.large_guard.is_none() {
            self.large_guard = Some(InFlightGuard::new(feed.large_in_flight_group()));
        }
        self.deferred_flushes.push(flush);
    }

    #[inline]
    fn push_large(&mut self, copy: DeferredLarge, buffer: ID3D12Resource, feed: &mut Feed) {
        if self.large_guard.is_none() {
            self.large_guard = Some(InFlightGuard::new(feed.large_in_flight_group()));
        }
        if self.large_buffers.last() != Some(&buffer) {
            self.large_buffers.push(buffer);
        }
        if self.inline_large_len < OUTSIDE_INLINE {
            self.inline_large[self.inline_large_len] = copy;
            self.inline_large_len += 1;
        } else {
            self.spilled_large.push(copy);
        }
    }

    #[inline]
    fn push(&mut self, copy: PendingCopy, feed: &mut Feed) {
        match copy {
            PendingCopy::Small(c) => {
                let slab = feed.scratch_slab.as_ref().expect("small write reserved in scratch_slab");
                self.push_small(c, slab);
            }
            PendingCopy::Large(c, buf) => self.push_large(c, buf, feed),
        }
    }

    fn execute_all_reuse(&mut self) {
        let small_len = std::mem::replace(&mut self.inline_small_len, 0);
        for copy in self.inline_small[..small_len].iter().copied() {
            copy.execute();
        }
        for copy in self.spilled_small.drain(..) {
            copy.execute();
        }
        // Release small-slab guards strictly AFTER all small copies complete.
        drop(self.small_slab.take());
        self.extra_small_slabs.clear();
        for flush in self.deferred_flushes.drain(..) {
            flush.execute();
        }
        let large_len = std::mem::replace(&mut self.inline_large_len, 0);
        for copy in self.inline_large[..large_len].iter().copied() {
            copy.execute();
        }
        for copy in self.spilled_large.drain(..) {
            copy.execute();
        }
        // Release `large_guard` and deduplicated COM refs strictly AFTER all
        // deferred flushes and large copies complete.
        drop(self.large_guard.take());
        self.large_buffers.clear();
    }

    fn execute_all(mut self) {
        self.execute_all_reuse();
    }
}

/// Maximum retained capacity in each thread's recycled `PendingCopies` buffers.
const PENDING_COPIES_RETAIN_CAP: usize = 4096;

std::thread_local! {
    static PENDING_COPIES_POOL: std::cell::RefCell<Option<PendingCopies>> = const { std::cell::RefCell::new(None) };
}

struct PooledPendingCopies {
    copies: Option<PendingCopies>,
}

impl PooledPendingCopies {
    #[inline]
    fn take(expected_ranges: usize) -> Self {
        let mut copies = PENDING_COPIES_POOL
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(PendingCopies::new);
        let spill = expected_ranges.saturating_sub(OUTSIDE_INLINE);
        if spill > copies.spilled_small.capacity() {
            copies.spilled_small.reserve(spill - copies.spilled_small.len());
        }
        Self { copies: Some(copies) }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut PendingCopies {
        self.copies.as_mut().expect("PooledPendingCopies active")
    }
}

impl Drop for PooledPendingCopies {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut copies) = self.copies.take() {
            copies.execute_all_reuse();
            if copies.spilled_small.capacity() > PENDING_COPIES_RETAIN_CAP {
                copies.spilled_small.shrink_to(PENDING_COPIES_RETAIN_CAP);
            }
            if copies.spilled_large.capacity() > 256 {
                copies.spilled_large.shrink_to(256);
            }
            if copies.extra_small_slabs.capacity() > 8 {
                copies.extra_small_slabs.shrink_to(8);
            }
            if copies.deferred_flushes.capacity() > 8 {
                copies.deferred_flushes.shrink_to(8);
            }
            if copies.large_buffers.capacity() > 32 {
                copies.large_buffers.shrink_to(32);
            }
            let _ = PENDING_COPIES_POOL.try_with(|cell| {
                *cell.borrow_mut() = Some(copies);
            });
        }
    }
}

/// Returns whether a direct write `[rel_from, rel_to)` intersects any buffered
/// small write or lies within `pad` bytes of one (which could be bridged during
/// coalescing). `[min_at, max_end)` is the bounding envelope of `pending`.
fn pending_conflicts(
    pending: &[SmallWrite],
    min_at: u64,
    max_end: u64,
    rel_from: u64,
    rel_to: u64,
    pad: u64,
) -> bool {
    let lo = rel_from.saturating_sub(pad);
    let hi = rel_to.saturating_add(pad);
    if lo >= max_end || hi <= min_at {
        return false;
    }
    pending.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo)
}

/// Maximum chunk size for a single coalesced deferred transient piece (4 MiB,
/// matching `staging::ARENA_PIECE_MOST` so pieces cut cleanly from recycled
/// upload arenas without allocating standalone buffers).
const MAX_TRANSIENT_CHUNK: usize = 4 << 20;

/// Appends half-open `[start, end)` to `pending`, cheaply coalescing with the
/// immediately preceding entry when adjacent or overlapping.
#[inline]
fn push_pending_transient(pending: &mut Vec<(usize, usize)>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if let Some(last) = pending.last_mut()
        && start <= last.1
        && end >= last.0
    {
        last.0 = last.0.min(start);
        last.1 = last.1.max(end);
    } else {
        pending.push((start, end));
    }
}

/// Sorts and merges overlapping/adjacent `[start, end)` ranges in `ranges`
/// (collapsing overlapping "begin before it" spikes), splitting any span wider
/// than `max_chunk` into bounded chunks.
fn coalesce_transient_ranges(ranges: &mut Vec<(usize, usize)>, max_chunk: usize) {
    ranges.retain(|&(a, b)| a < b);
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (a, b) = ranges[read];
        if a <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(b);
        } else {
            write += 1;
            ranges[write] = (a, b);
        }
    }
    ranges.truncate(write + 1);
    if max_chunk > 0 && ranges.iter().any(|&(a, b)| b - a > max_chunk) {
        let mut split = Vec::with_capacity(ranges.len() + 4);
        for &(mut a, b) in ranges.iter() {
            while b - a > max_chunk {
                split.push((a, a + max_chunk));
                a += max_chunk;
            }
            if a < b {
                split.push((a, b));
            }
        }
        *ranges = split;
    }
}

/// O(1) check whether a non-transient write `[from, to)` intersects the tracked
/// transient pool bounds.
#[inline]
fn transient_overlaps_range(pool: Option<(usize, usize)>, from: usize, to: usize) -> bool {
    pool.is_some_and(|(lo, hi)| from < hi && to > lo)
}

/// Coalesces `pending` and invokes `cut(start, end)` for each span in order.
/// On `Err(err)`, preserves the exact un-cut tail back in `pending` so retries
/// or subsequent submissions never drop ranges or invert order.
fn transient_drain_with<P, E>(
    pending: &mut Vec<(usize, usize)>,
    max_chunk: usize,
    mut cut: impl FnMut(usize, usize) -> Result<P, E>,
) -> (Vec<(usize, usize, P)>, Option<E>) {
    coalesce_transient_ranges(pending, max_chunk);
    let mut cut_ok = Vec::with_capacity(pending.len());
    let mut err: Option<(usize, E)> = None;
    for (idx, &(start, end)) in pending.iter().enumerate() {
        match cut(start, end) {
            Ok(p) => cut_ok.push((start, end, p)),
            Err(e) => {
                err = Some((idx, e));
                break;
            }
        }
    }
    if let Some((failed_idx, e)) = err {
        pending.drain(..failed_idx);
        (cut_ok, Some(e))
    } else {
        pending.clear();
        (cut_ok, None)
    }
}

/// Keeps only the un-flushed tail of `writes` starting at `first_unflushed`.
fn retain_unflushed_writes(writes: &mut Vec<SmallWrite>, first_unflushed: usize) {
    writes.drain(..first_unflushed);
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
/// Snapshot of an uncut deferred transient range whose bytes were captured
/// into host RAM on staging OOM so a later submission never reads reused
/// title transient pages past their original GPU fence lifetime.
struct CapturedTransient {
    at: u64,
    bytes: Vec<u8>,
}

struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    pending_small: Vec<SmallWrite>,
    pending_min_at: u64,
    pending_max_end: u64,
    pending_transient: Vec<(usize, usize)>,
    pending_transient_captured: Vec<CapturedTransient>,
    transient_pool: Option<(usize, usize)>,
    coalesced_blocks: Vec<CoalescedBlock>,
    scratch_slab: Option<Arc<ScratchSlab>>,
    scratch_used: usize,
    in_flight_large: Option<Arc<InFlight>>,
    block_buf: Vec<u8>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// Bounding envelope `[cards_own_min, cards_own_max)` of `cards_own` for O(1)
    /// bypass before calling [`outside`].
    cards_own_min: usize,
    cards_own_max: usize,
    /// Scratch buffer holding the sorted union of `cards_own`, already-queued
    /// destination ranges, and any `early_sent` ranges drained earlier in this
    /// submission whenever `flush_pending` or `drain_for_send` bridges gaps.
    skip_buf: Vec<(usize, usize)>,
    /// Destination `(at, len)` ranges already drained onto `copy_queue` by
    /// `take_for_send_early` during the active submission; excluded from gap
    /// bridging until the submission's tail drain completes so unannounced CPU
    /// mutations over early-sent bytes cannot overwrite them on `copy_queue`.
    early_sent: Vec<(u64, u64)>,
    /// Set when `drain_for_send` drains `self.queued` while leaving un-flushed
    /// writes in `pending_small` after staging OOM; disables gap bridging until
    /// the retained writes flush cleanly so earlier drained snapshots stay intact.
    forbid_gap_until_drained: bool,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    pending_small: Vec::new(),
    pending_min_at: u64::MAX,
    pending_max_end: 0,
    pending_transient: Vec::new(),
    pending_transient_captured: Vec::new(),
    transient_pool: None,
    coalesced_blocks: Vec::new(),
    scratch_slab: None,
    scratch_used: 0,
    in_flight_large: None,
    block_buf: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", RingHeap::CardMappedOnWine, uploads_made),
    cards_own: Vec::new(),
    cards_own_min: usize::MAX,
    cards_own_max: 0,
    skip_buf: Vec::new(),
    early_sent: Vec::new(),
    forbid_gap_until_drained: false,
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "1")))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
#[derive(Clone, Copy)]
struct TestWatchState {
    start: u64,
    end: u64,
    hooked: bool,
    not_fed: bool,
}

#[cfg(test)]
std::thread_local! {
    static TEST_WATCH_STATE: std::cell::Cell<Option<TestWatchState>> =
        const { std::cell::Cell::new(None) };
}

#[inline]
fn watch_range() -> (u64, u64) {
    #[cfg(test)]
    if let Some(state) = TEST_WATCH_STATE.with(|slot| slot.get()) {
        return (state.start, state.end);
    }
    (
        RANGE[0].load(Ordering::Acquire),
        RANGE[1].load(Ordering::Acquire),
    )
}

#[inline]
fn is_hooked() -> bool {
    #[cfg(test)]
    if let Some(state) = TEST_WATCH_STATE.with(|slot| slot.get()) {
        return state.hooked;
    }
    HOOKED.load(Ordering::Relaxed)
}

#[inline]
fn is_not_fed() -> bool {
    #[cfg(test)]
    if let Some(state) = TEST_WATCH_STATE.with(|slot| slot.get()) {
        return state.not_fed;
    }
    NOT_FED.load(Ordering::Acquire)
}

fn set_hooked(value: bool) {
    #[cfg(test)]
    if TEST_WATCH_STATE.with(|slot| {
        if let Some(mut state) = slot.get() {
            state.hooked = value;
            slot.set(Some(state));
            true
        } else {
            false
        }
    }) {
        return;
    }
    HOOKED.store(value, Ordering::Relaxed);
}

#[inline]
fn mark_not_fed() -> bool {
    #[cfg(test)]
    if let Some(was_not_fed) = TEST_WATCH_STATE.with(|slot| {
        let Some(mut state) = slot.get() else {
            return None;
        };
        let was_not_fed = state.not_fed;
        state.not_fed = true;
        slot.set(Some(state));
        Some(was_not_fed)
    }) {
        return !was_not_fed;
    }
    !NOT_FED.swap(true, Ordering::AcqRel)
}

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the active submission has early-drained destination ranges in
/// `Feed::early_sent` awaiting tail-drain cleanup.
static HAS_EARLY_SENT: AtomicBool = AtomicBool::new(false);

/// The bytes of the copies queued since they last went to the copy queue.
static QUEUED_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn queued_bytes() -> u64 {
    QUEUED_BYTES.load(Ordering::Relaxed)
}

/// Queued bytes from which an announcement sends them to the copy queue
/// at once, ahead of the next submission (`crate::host::heap_early`). The
/// card's link to the PC moves some 6 GB/s at best (PCIe 3.0 x8 on a
/// laptop card), and a frame announces some 22-25 MB: sent only with the
/// next submission, a frame's last batch made the graphics queue wait for
/// it, about 5 ms a frame of a 6 GB card's 44. Sent as they come, the copy
/// queue moves them while the title still records and the graphics queue
/// still runs the frame before.
pub(crate) const EARLY_BYTES: u64 = 512 << 10;

/// Whether the queued copies are [`EARLY_BYTES`] or more.
fn early_due(queued: u64) -> bool {
    queued >= EARLY_BYTES
}

pub(crate) fn try_early(bytes: u64, send: impl FnOnce()) {
    if early_due(bytes) {
        send();
    }
}

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is writable memory of `len` bytes, owned exclusively by
    // this thread under the feed's lock. Zero-initialize before creating a
    // `&mut [u8]` so callers passing spare `Vec` capacity never observe
    // uninitialized bytes.
    unsafe { std::ptr::write_bytes(dst, 0, len) };
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Snapshots all bridged gap bytes required by `blocks` from live title memory
/// into `gap_scratch` in the exact deterministic traversal order used by
/// [`materialize_block_from_gaps`]. Must run while `FEED` is held so concurrent
/// announcements after unlock cannot mutate bridged gaps out-of-order.
fn snapshot_blocks_gaps(
    blocks: &[CoalescedBlock],
    writes: &[SmallWrite],
    gap_scratch: &mut Vec<u8>,
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    gap_scratch.clear();
    for block in blocks {
        // If no gap was bridged while building this block, `[start, end)` is
        // 100% covered by `group` (including split sub-windows).
        if !block.has_gap {
            continue;
        }
        let group = &writes[block.first..block.first + block.count];
        if !block.has_overlap {
            let mut cursor = block.start;
            for w in group {
                if w.at > cursor {
                    let gap_len = (w.at - cursor) as usize;
                    let off = gap_scratch.len();
                    gap_scratch.resize(off + gap_len, 0);
                    read_gap(cursor, &mut gap_scratch[off..off + gap_len]);
                }
                cursor = w.at + u64::from(w.len);
            }
        } else if covering_latest(block.start, block.end, group).is_none() {
            // `writes` is sorted by `(w.at, w.scratch_off)` from `coalesce_spans_into`.
            let mut cursor = block.start;
            for w in group {
                let a = w.at.max(block.start);
                let b = (w.at + u64::from(w.len)).min(block.end);
                if a >= b {
                    continue;
                }
                if a > cursor {
                    let gap_len = (a - cursor) as usize;
                    let off = gap_scratch.len();
                    gap_scratch.resize(off + gap_len, 0);
                    read_gap(cursor, &mut gap_scratch[off..off + gap_len]);
                }
                if b > cursor {
                    cursor = b;
                }
            }
            if cursor < block.end {
                let gap_len = (block.end - cursor) as usize;
                let off = gap_scratch.len();
                gap_scratch.resize(off + gap_len, 0);
                read_gap(cursor, &mut gap_scratch[off..off + gap_len]);
            }
        }
    }
}

/// Materializes one coalesced `block` into `dst` (e.g. write-combined upload
/// staging memory) using snapshotted write payloads in `scratch` and
/// pre-snapshotted gap bytes consumed sequentially from `gap_scratch[*gap_cursor..]`.
/// Safe to execute with `FEED` unlocked.
///
/// # Safety
/// `dst` must point to at least `(block.end - block.start)` writable bytes owned
/// exclusively by the caller.
unsafe fn materialize_block_from_gaps(
    block: &CoalescedBlock,
    group: &mut [SmallWrite],
    scratch: &[u8],
    gap_scratch: &[u8],
    gap_cursor: &mut usize,
    block_buf: &mut Vec<u8>,
    dst: *mut u8,
) {
    let block_len = (block.end - block.start) as usize;
    if !block.has_overlap {
        if !block.has_gap {
            for w in group.iter() {
                let dst_off = (w.at - block.start) as usize;
                let len = w.len as usize;
                // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(scratch.as_ptr().add(w.scratch_off as usize), dst.add(dst_off), len);
                }
            }
            return;
        }
        let mut cursor = block.start;
        for w in group.iter() {
            if w.at > cursor {
                let gap_len = (w.at - cursor) as usize;
                let dst_off = (cursor - block.start) as usize;
                let src = &gap_scratch[*gap_cursor..*gap_cursor + gap_len];
                *gap_cursor += gap_len;
                // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(dst_off), gap_len) };
            }
            let dst_off = (w.at - block.start) as usize;
            let len = w.len as usize;
            // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(scratch.as_ptr().add(w.scratch_off as usize), dst.add(dst_off), len);
            }
            cursor = w.at + u64::from(w.len);
        }
    } else if let Some(latest) = covering_latest(block.start, block.end, group) {
        let trim = (block.start - latest.at) as usize;
        let src_off = latest.scratch_off as usize + trim;
        // SAFETY: caller guarantees `dst` has `block_len` writable bytes, and
        // `latest` covers `[block.start, block.end)` inside `scratch`.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch.as_ptr().add(src_off), dst, block_len);
        }
    } else {
        assemble_block(block.start, block.end, group, scratch, block_buf, |_gap_at, out_gap| {
            let len = out_gap.len();
            out_gap.copy_from_slice(&gap_scratch[*gap_cursor..*gap_cursor + len]);
            *gap_cursor += len;
        });
        // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(block_buf.as_ptr(), dst, block_len);
        }
    }
}

/// Materializes one coalesced `block` directly into `dst` while reading any
/// uncovered gaps live via `take(heap_start + gap_at, ...)` (used under `FEED`
/// on capacity-triggered mid-announcement flushes and rare OOM partial flushes).
///
/// # Safety
/// `dst` must point to at least `(block.end - block.start)` writable bytes owned
/// exclusively by the caller.
unsafe fn materialize_block_live(
    block: &CoalescedBlock,
    group: &mut [SmallWrite],
    heap_start: usize,
    scratch: &[u8],
    block_buf: &mut Vec<u8>,
    dst: *mut u8,
) {
    let block_len = (block.end - block.start) as usize;
    if !block.has_overlap {
        if !block.has_gap {
            for w in group.iter() {
                let dst_off = (w.at - block.start) as usize;
                let len = w.len as usize;
                // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(scratch.as_ptr().add(w.scratch_off as usize), dst.add(dst_off), len);
                }
            }
            return;
        }
        let mut cursor = block.start;
        for w in group.iter() {
            if w.at > cursor {
                let gap_len = (w.at - cursor) as usize;
                let dst_off = (cursor - block.start) as usize;
                // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
                take(heap_start + cursor as usize, unsafe { dst.add(dst_off) }, gap_len);
            }
            let dst_off = (w.at - block.start) as usize;
            let len = w.len as usize;
            // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(scratch.as_ptr().add(w.scratch_off as usize), dst.add(dst_off), len);
            }
            cursor = w.at + u64::from(w.len);
        }
    } else if let Some(latest) = covering_latest(block.start, block.end, group) {
        let trim = (block.start - latest.at) as usize;
        let src_off = latest.scratch_off as usize + trim;
        // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch.as_ptr().add(src_off), dst, block_len);
        }
    } else {
        assemble_block(block.start, block.end, group, scratch, block_buf, |gap_at, out_gap| {
            take(heap_start + gap_at as usize, out_gap.as_mut_ptr(), out_gap.len());
        });
        // SAFETY: caller guarantees `dst` has `block_len` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(block_buf.as_ptr(), dst, block_len);
        }
    }
}

/// Appends a queued copy to `queued`, coalescing contiguous same-arena spans.
fn append_queued(queued: &mut Vec<Queued>, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64) {
    if let Some(prev) = queued.last_mut()
        && prev.buffer == buffer
        && let Some(merged_len) =
            can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
    {
        prev.len = merged_len;
        prev.pieces += 1;
        return;
    }
    queued.push(Queued { buffer, offset, arena, at, len, pieces: 1 });
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    fn reset_pending_bounds(&mut self) {
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
    }

    fn recompute_pending_bounds(&mut self) {
        self.reset_pending_bounds();
        for w in &self.pending_small {
            self.pending_min_at = self.pending_min_at.min(w.at);
            self.pending_max_end = self.pending_max_end.max(w.at + u64::from(w.len));
        }
    }

    /// Returns the active large-copy in-flight group if any unlocked large
    /// copies are still running, swapping in a fresh group for subsequent
    /// announcements.
    fn detach_large_in_flight(&mut self) -> Option<Arc<InFlight>> {
        let cur = self.in_flight_large.as_ref()?;
        if cur.active() {
            self.in_flight_large.replace(Arc::new(InFlight::new()))
        } else {
            None
        }
    }

    fn large_in_flight_group(&mut self) -> Arc<InFlight> {
        Arc::clone(self.in_flight_large.get_or_insert_with(|| Arc::new(InFlight::new())))
    }

    fn acquire_scratch_slab(&mut self, made_slab: &mut Option<Arc<ScratchSlab>>) -> Option<&Arc<ScratchSlab>> {
        if self.scratch_slab.is_none() {
            let slab = made_slab.take().or_else(take_recycled_slab)?;
            self.scratch_slab = Some(slab);
        }
        self.scratch_slab.as_ref()
    }

    /// Flushes `pending_small` into `self.queued` as coalesced sequential
    /// upload-staging writes. Caller must ensure no small-write copies into
    /// `self.scratch_slab` are still in flight. On the common path (all staging
    /// pieces cut cleanly), detaches the slab and returns `Ok(Some(DeferredFlush))`
    /// so write-combined staging materialization runs with `FEED` unlocked (guarded
    /// by `in_flight_large`). Returns `Err(want)` if upload staging needs a new
    /// buffer; remaining blocks stay in `pending_small` to resume on retry.
    fn flush_pending(&mut self, made: &mut Option<Made>) -> Result<Option<DeferredFlush>, Want> {
        if self.pending_small.is_empty() {
            return Ok(None);
        }
        let Some(heap) = &self.heap else {
            self.pending_small.clear();
            self.reset_pending_bounds();
            self.scratch_used = 0;
            return Ok(None);
        };
        let heap_start = heap.start;
        let check_active = {
            #[cfg(feature = "diagnostics")]
            {
                self.model.is_some()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                false
            }
        };
        // Keep gap bridging disabled while `cards_own` is empty (before the first
        // frame-heap flip registers GPU-written heaps 4 & 5) or when LARP_HEAP_CHECK=1
        // is active, so CPU-side gap reads can never overwrite GPU-owned ranges.
        // When `self.queued` already contains earlier direct/flushed snapshots,
        // merge their destination ranges into `skip_buf` so gap bridging never
        // reads newer live CPU bytes over an earlier queued snapshot.
        let max_gap = effective_max_gap(self.cards_own.is_empty(), check_active, self.forbid_gap_until_drained);
        let mut writes = std::mem::take(&mut self.pending_small);
        let mut blocks = std::mem::take(&mut self.coalesced_blocks);
        let skip: &[(usize, usize)] =
            if max_gap > 0 && (!self.queued.is_empty() || !self.early_sent.is_empty()) {
                merge_skip_ranges(
                    &self.cards_own,
                    heap_start,
                    self.queued.iter().map(|q| (q.at, q.len)).chain(self.early_sent.iter().copied()),
                    &mut self.skip_buf,
                );
                &self.skip_buf
            } else {
                &self.cards_own
            };
        coalesce_spans_into(
            &mut writes,
            heap_start,
            skip,
            max_gap,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        let mut pieces = Vec::with_capacity(blocks.len());
        let mut failed: Option<(usize, Want)> = None;
        for (idx, block) in blocks.iter().enumerate() {
            match self.staging.cut_from(block.end - block.start, made) {
                Ok(p) => pieces.push(p),
                Err(want) => {
                    failed = Some((idx, want));
                    break;
                }
            }
        }
        if let Some((failed_idx, want)) = failed {
            if failed_idx > 0 {
                let slab = self.scratch_slab.clone();
                let scratch_used = self.scratch_used;
                for (block, piece) in blocks[..failed_idx].iter().zip(pieces.drain(..)) {
                    let group = &mut writes[block.first..block.first + block.count];
                    // SAFETY: caller ensured `slab.in_flight == 0` under `FEED`, and
                    // `piece.data` is mapped upload memory of `block.end - block.start` bytes.
                    let scratch_slice = slab.as_ref().map_or(&[][..], |s| unsafe { s.as_slice(scratch_used) });
                    unsafe {
                        materialize_block_live(block, group, heap_start, scratch_slice, &mut self.block_buf, piece.data);
                    }
                    self.push_queued(piece.buffer, piece.offset, piece.arena, block.start, block.end - block.start);
                }
            }
            // Keep remaining un-flushed writes in `pending_small` so
            // retrying after `want.make()` emits them in exact order.
            retain_unflushed_writes(&mut writes, blocks[failed_idx].first);
            self.pending_small = writes;
            self.recompute_pending_bounds();
            blocks.clear();
            self.coalesced_blocks = blocks;
            return Err(want);
        }

        // Common path: snapshot bridged gap bytes in cached RAM under `FEED`,
        // record all queued copies in chronological order, swap in recycled empty
        // scratch buffers, and defer WC staging writes to run unlocked.
        let mut scratch = take_drain_scratch();
        scratch.writes.clear();
        scratch.blocks.clear();
        snapshot_blocks_gaps(&blocks, &writes, &mut scratch.gap_scratch, |gap_at, dst| {
            take(heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
        });
        let mut keep_buffers: Vec<ID3D12Resource> = Vec::new();
        let mut dst_ptrs: Vec<*mut u8> = Vec::with_capacity(pieces.len());
        for (block, piece) in blocks.iter().zip(pieces) {
            if keep_buffers.last() != Some(&piece.buffer) {
                keep_buffers.push(piece.buffer.clone());
            }
            dst_ptrs.push(piece.data);
            self.push_queued(piece.buffer, piece.offset, piece.arena, block.start, block.end - block.start);
        }
        let detached_slab = std::mem::replace(&mut self.scratch_slab, scratch.slab.take().or_else(take_recycled_slab));
        let detached_scratch_used = std::mem::replace(&mut self.scratch_used, 0);
        self.pending_small = std::mem::take(&mut scratch.writes);
        self.reset_pending_bounds();
        self.coalesced_blocks = std::mem::take(&mut scratch.blocks);
        self.forbid_gap_until_drained = false;
        Ok(Some(DeferredFlush {
            writes,
            slab: detached_slab,
            scratch_used: detached_scratch_used,
            blocks,
            gap_scratch: std::mem::take(&mut scratch.gap_scratch),
            dst_ptrs,
            block_buf: std::mem::take(&mut scratch.block_buf),
            keep_buffers,
        }))
    }

    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64) {
        QUEUED_BYTES.fetch_add(len, Ordering::Relaxed);
        if let Some(prev) = self.queued.last_mut()
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1 });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Snapshots any remaining raw `(start, end)` ranges in `pending_transient`
    /// into `pending_transient_captured` (host RAM bytes) on staging OOM so no
    /// naked title transient address ever survives past its GPU fence lifetime.
    fn capture_pending_transient(&mut self, heap_start: usize) {
        if self.pending_transient.is_empty() {
            return;
        }
        coalesce_transient_ranges(&mut self.pending_transient, MAX_TRANSIENT_CHUNK);
        for (start, end) in self.pending_transient.drain(..) {
            if end <= start {
                continue;
            }
            let mut cur = start;
            while cur < end {
                let chunk_end = cur.saturating_add(MAX_TRANSIENT_CHUNK).min(end);
                let byte_len = chunk_end - cur;
                let mut bytes = vec![0u8; byte_len];
                take(cur, bytes.as_mut_ptr(), byte_len);
                self.pending_transient_captured.push(CapturedTransient {
                    at: (cur - heap_start) as u64,
                    bytes,
                });
                cur = chunk_end;
            }
        }
    }

    /// Drains previously captured transient byte snapshots into `self.queued`
    /// ahead of any newer writes; retains any still-uncut entries safely in
    /// `self.pending_transient_captured` on staging OOM.
    fn drain_captured_transient(&mut self, made: &mut Option<Made>) -> Result<(), Want> {
        if self.pending_transient_captured.is_empty() {
            return Ok(());
        }
        let mut drained = 0usize;
        let mut failed: Option<Want> = None;
        for cap in &self.pending_transient_captured {
            let byte_len = cap.bytes.len();
            if byte_len == 0 {
                drained += 1;
                continue;
            }
            match self.staging.cut_from(byte_len as u64, made) {
                Ok(piece) => {
                    // SAFETY: `piece.data` has `byte_len` writable bytes of upload staging.
                    unsafe {
                        std::ptr::copy_nonoverlapping(cap.bytes.as_ptr(), piece.data, byte_len);
                    }
                    append_queued(
                        &mut self.queued,
                        piece.buffer,
                        piece.offset,
                        piece.arena,
                        cap.at,
                        byte_len as u64,
                    );
                    drained += 1;
                }
                Err(want) => {
                    failed = Some(want);
                    break;
                }
            }
        }
        if drained > 0 {
            self.pending_transient_captured.drain(..drained);
        }
        if let Some(want) = failed {
            return Err(want);
        }
        Ok(())
    }

    /// Flushes deferred `pending_transient` (and any prior OOM-captured
    /// `pending_transient_captured`) into `self.queued` (with unlocked
    /// `DeferredLarge` staging copies in `copies`) so a conflicting
    /// non-transient write into `transient_pool` never inverts write order.
    fn flush_pending_transient(
        &mut self,
        heap_start: usize,
        made: &mut Option<Made>,
        copies: &mut PendingCopies,
    ) -> Result<(), Want> {
        self.drain_captured_transient(made)?;
        if self.pending_transient.is_empty() {
            return Ok(());
        }
        let Feed { pending_transient, staging, .. } = self;
        let (cut_ok, failed) = transient_drain_with(pending_transient, MAX_TRANSIENT_CHUNK, |start, end| {
            staging.cut_from((end - start) as u64, made)
        });
        for (start, end, piece) in cut_ok {
            let byte_len = end - start;
            let len = byte_len as u64;
            let keep_buffer = piece.buffer.clone();
            self.push_queued(piece.buffer, piece.offset, piece.arena, (start - heap_start) as u64, len);
            copies.push_large(DeferredLarge { from: start, dst: piece.data, len: byte_len }, keep_buffer, self);
        }
        if let Some(want) = failed {
            return Err(want);
        }
        Ok(())
    }

    /// Reserves upload staging or cached-RAM scratch and sequence order for
    /// title bytes `[from, to)` of the heap under `FEED`. On the normal path
    /// (when `LARP_HEAP_CHECK` model is inactive), returns `QueueOutcome::Done(Some(copy))`
    /// so the caller executes `take()` with `FEED` unlocked; `drain_for_send`
    /// and `flush_pending` wait on the corresponding in-flight counter before
    /// consuming the bytes.
    fn queue(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
        made_slab: &mut Option<Arc<ScratchSlab>>,
        copies: &mut PendingCopies,
    ) -> QueueOutcome {
        let byte_len = to - from;
        debug_assert!(byte_len > 0);
        // Guard rail: if any deferred transient writes exist and this non-transient
        // write overlaps the transient pool (O(1) 2-comparison check), materialize
        // `pending_transient` into `self.queued` first so write ordering is never inverted.
        if (!self.pending_transient.is_empty() || !self.pending_transient_captured.is_empty())
            && transient_overlaps_range(self.transient_pool, from, to)
        {
            if let Err(want) = self.flush_pending_transient(start, made, copies) {
                return QueueOutcome::NeedMemory(want);
            }
        }
        if coalesce_on() && byte_len <= SMALL_MAX {
            if pending_over_cap(self.pending_small.len(), self.scratch_used, byte_len) {
                if let Some(slab) = self.scratch_slab.as_ref().filter(|s| s.in_flight.active()) {
                    return QueueOutcome::NeedWait(Arc::clone(slab));
                }
                match self.flush_pending(made) {
                    Ok(Some(flush)) => copies.push_flush(flush, self),
                    Ok(None) => {}
                    Err(want) => return QueueOutcome::NeedMemory(want),
                }
            }
            let Some(slab_ptr) = self.acquire_scratch_slab(made_slab).map(|s| s.ptr) else {
                return QueueOutcome::NeedSlab;
            };
            let scratch_off = self.scratch_used;
            self.scratch_used = scratch_off + byte_len;
            let at = (from - start) as u64;
            self.pending_min_at = self.pending_min_at.min(at);
            self.pending_max_end = self.pending_max_end.max(at + byte_len as u64);
            self.pending_small.push(SmallWrite {
                at,
                scratch_off: scratch_off as u32,
                len: byte_len as u32,
            });
            if self.pending_small.len() == 1 {
                QUEUED.store(true, Ordering::Release);
            }
            // SAFETY: `scratch_off..scratch_off + byte_len` was just
            // reserved in `self.scratch_slab` for this call.
            let dst = unsafe { slab_ptr.add(scratch_off) };
            #[cfg(feature = "diagnostics")]
            if let Some(model) = &mut self.model {
                take(from, dst, byte_len);
                let written = unsafe { std::slice::from_raw_parts(dst, byte_len) };
                model[from - start..to - start].copy_from_slice(written);
                return QueueOutcome::Done(None);
            }
            return QueueOutcome::Done(Some(PendingCopy::Small(DeferredSmall { from, dst, len: byte_len })));
        }
        // Preserve strict chronological ordering only when the direct large
        // write overlaps or lies within a bridgeable gap of buffered writes.
        let rel_from = (from - start) as u64;
        let rel_to = (to - start) as u64;
        let pad = if self.cards_own.is_empty() { 0 } else { COALESCE_GAP };
        if !self.pending_small.is_empty()
            && pending_conflicts(
                &self.pending_small,
                self.pending_min_at,
                self.pending_max_end,
                rel_from,
                rel_to,
                pad,
            )
        {
            if let Some(slab) = self.scratch_slab.as_ref().filter(|s| s.in_flight.active()) {
                return QueueOutcome::NeedWait(Arc::clone(slab));
            }
            match self.flush_pending(made) {
                Ok(Some(flush)) => copies.push_flush(flush, self),
                Ok(None) => {}
                Err(want) => return QueueOutcome::NeedMemory(want),
            }
        }
        let len = byte_len as u64;
        let Piece { buffer, offset, data, arena } = match self.staging.cut_from(len, made) {
            Ok(p) => p,
            Err(want) => return QueueOutcome::NeedMemory(want),
        };
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), byte_len);
            // SAFETY: `data` is mapped upload memory of `byte_len` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, byte_len) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, len);
            return QueueOutcome::Done(None);
        }
        let keep_buffer = buffer.clone();
        self.push_queued(buffer, offset, arena, (from - start) as u64, len);
        QueueOutcome::Done(Some(PendingCopy::Large(
            DeferredLarge { from, dst: data, len: byte_len },
            keep_buffer,
        )))
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    let mut made_slab: Option<Arc<ScratchSlab>> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            if let Some(slab) = made_slab.take() {
                return_recycled_slab(slab);
            }
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        let mut copies = PendingCopies::new();
        match feed.queue(start, start, end, &mut made, &mut made_slab, &mut copies) {
            QueueOutcome::Done(copy) => {
                if let Some(copy) = copy {
                    copies.push(copy, &mut feed);
                }
                copies.execute_all();
            }
            QueueOutcome::NeedWait(slab) => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                copies.execute_all();
                slab.in_flight.wait_zero();
                continue;
            }
            QueueOutcome::NeedSlab => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                copies.execute_all();
                made_slab = Some(ScratchSlab::new(SCRATCH_CAP));
                continue;
            }
            QueueOutcome::NeedMemory(want) => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                copies.execute_all();
                drop(made.take());
                match want.make() {
                    Some(m) => {
                        made = Some(m);
                        continue;
                    }
                    None => {
                        if let Some(slab) = made_slab.take() {
                            return_recycled_slab(slab);
                        }
                        no_upload_memory();
                        return false;
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        if let Some(slab) = made_slab.take() {
            return_recycled_slab(slab);
        }
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let (start, end) = watch_range();
    end != 0 && at >= start && at.saturating_add(len) <= end
}

/// Lock-free 2-atomic-load check whether `addr` falls inside the fed graphics
/// heap `[start, end)`.
#[inline]
pub(crate) fn in_fed_heap(addr: usize) -> bool {
    let (start, end) = watch_range();
    end != 0 && addr < end as usize && addr >= start as usize
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let (start, end) = watch_range();
    if end == 0 {
        return None;
    }
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    let _ = try_written(address, len, event);
}

/// Like [`written`], returning `true` when the entire range was accepted (or
/// dropped/outside the heap as normal) and `false` only if upload staging
/// allocation failed so part of the range could not be queued.
pub fn try_written(address: usize, len: usize, event: Event) -> bool {
    if len == 0 || !on() {
        return true;
    }
    try_written_batch(&[(address, len)], event)
}

/// Announces a batch of `(address, len)` title-memory writes under one `FEED`
/// mutex acquisition in the common case, reserving all staging slots together
/// and executing the CPU copies unlocked via [`PendingCopies`] / [`InFlight`].
pub fn written_batch(ranges: &[(usize, usize)], event: Event) {
    let _ = try_written_batch(ranges, event);
}

/// Returns whether any non-empty `(address, len)` range in `ranges` may lie
/// inside the fed heap `[start, stop)` (or always `true` when `stop == 0`,
/// i.e. before the heap range is known, as long as at least one range is
/// non-empty).
#[inline]
fn any_range_in_bounds(ranges: &[(usize, usize)], start: usize, stop: usize) -> bool {
    ranges.iter().any(|&(address, len)| {
        if len == 0 {
            return false;
        }
        if stop == 0 {
            return true;
        }
        let end = address.saturating_add(len);
        address < stop && end > start
    })
}

/// Zero-copy `Main Render` deferral for transient pool announcements: accepts
/// half-open `[start, end)` spans known to reside in `[pool_lo, pool_hi)`,
/// coalescing them into `Feed::pending_transient` under one `FEED` lock with
/// ZERO staging cuts and ZERO title-memory reads on the calling thread.
/// Actual WC staging copies run asynchronously inside [`DetachedSend::materialize`]
/// on `larp-emit`. Falls back cleanly to [`try_written_batch`] whenever
/// `LARP_HEAP_CHECK=1`, the fed heap is not yet initialized, any span falls
/// outside `[pool_lo, pool_hi)`, `cards_own` overlaps the pool, or `pending_small`
/// has a conflicting buffered write.
/// Returns `true` when every range was accepted (either deferred into
/// `pending_transient` or queued by the immediate fallback), and `false` only
/// if the fallback failed due to upload staging OOM so callers keep retirement
/// marks intact for retry.
pub fn written_transient_batch(ranges: &[(usize, usize)], pool_lo: usize, pool_hi: usize) -> bool {
    if ranges.is_empty() || pool_lo >= pool_hi || !on() {
        return true;
    }
    let mut batch_lo = usize::MAX;
    let mut batch_hi = 0usize;
    let mut all_in_pool = true;
    for &(start, end) in ranges {
        if start == end {
            continue;
        }
        if start > end || start < pool_lo || end > pool_hi {
            all_in_pool = false;
            break;
        }
        batch_lo = batch_lo.min(start);
        batch_hi = batch_hi.max(end);
    }
    if all_in_pool && batch_lo >= batch_hi {
        return true;
    }
    let fallback = || -> bool {
        let mut converted: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges {
            if end > start {
                converted.push((start, end - start));
            }
        }
        if !converted.is_empty() {
            try_written_batch(&converted, Event::TransientRelease)
        } else {
            true
        }
    };
    if !all_in_pool {
        return fallback();
    }
    let mut feed = feed();
    #[cfg(feature = "diagnostics")]
    let held = std::time::Instant::now();
    let check_active = {
        #[cfg(feature = "diagnostics")]
        {
            feed.model.is_some()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            false
        }
    };
    let Some(heap) = &feed.heap else {
        drop(feed);
        return fallback();
    };
    let (heap_start, heap_end) = (heap.start, heap.end);
    let pool_in_heap = pool_lo >= heap_start && pool_hi <= heap_end;
    let disjoint_from_cards_own = pool_hi <= feed.cards_own_min || pool_lo >= feed.cards_own_max;
    let pad = if feed.cards_own.is_empty() { 0 } else { COALESCE_GAP };
    let small_conflict = !feed.pending_small.is_empty()
        && pool_in_heap
        && pending_conflicts(
            &feed.pending_small,
            feed.pending_min_at,
            feed.pending_max_end,
            (batch_lo - heap_start) as u64,
            (batch_hi - heap_start) as u64,
            pad,
        );
    if check_active
        || !pool_in_heap
        || !disjoint_from_cards_own
        || small_conflict
        || !feed.pending_transient_captured.is_empty()
    {
        drop(feed);
        return fallback();
    }
    feed.transient_pool = Some(match feed.transient_pool {
        Some((lo, hi)) => (lo.min(pool_lo), hi.max(pool_hi)),
        None => (pool_lo, pool_hi),
    });
    let was_empty = feed.pending_transient.is_empty();
    let mut ev_count = 0u64;
    let mut ev_bytes = 0u64;
    for &(start, end) in ranges {
        if start < end {
            push_pending_transient(&mut feed.pending_transient, start, end);
            ev_count += 1;
            ev_bytes += (end - start) as u64;
        }
    }
    if was_empty && !feed.pending_transient.is_empty() {
        QUEUED.store(true, Ordering::Release);
    }
    drop(feed);
    if ev_count > 0 {
        count(2 * Event::TransientRelease as usize, ev_count);
        count(2 * Event::TransientRelease as usize + 1, ev_bytes);
    }
    #[cfg(feature = "diagnostics")]
    count(HELD_US, held.elapsed().as_micros() as u64);
    true
}

/// Like [`written_batch`], returning `true` when every range was accepted (or
/// dropped/outside the heap as normal) and `false` only if upload staging
/// allocation failed so part of a range could not be queued.
pub fn try_written_batch(ranges: &[(usize, usize)], event: Event) -> bool {
    if ranges.is_empty() || !on() {
        return true;
    }
    // Outside the heap, once its range is known: no lock.
    let (range_start, range_stop) = watch_range();
    let (range_start, range_stop) = (range_start as usize, range_stop as usize);
    if !any_range_in_bounds(ranges, range_start, range_stop) {
        return true;
    }
    let mut idx = 0usize;
    let mut at_override: Option<usize> = None;
    let mut made: Option<Made> = None;
    let mut made_slab: Option<Arc<ScratchSlab>> = None;
    // Whether the current range `ranges[idx]` is counted among those refused in part.
    let mut refused = false;
    // Reuse a thread-local `PendingCopies` buffer and pre-reserve `spilled_small`
    // capacity OUTSIDE `FEED` so batch flushes never `mi_realloc` under the lock.
    let mut pooled_copies = PooledPendingCopies::take(ranges.len());
    loop {
        let mut feed = feed();
        #[cfg(feature = "diagnostics")]
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            let mut dropped_count = 0u64;
            let mut dropped_bytes = 0u64;
            for (offset, &(address, len)) in ranges[idx..].iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let rem = if offset == 0 {
                    let end = address.saturating_add(len);
                    let at = at_override.unwrap_or(address);
                    end.saturating_sub(at)
                } else {
                    len
                };
                if rem > 0 {
                    dropped_count += 1;
                    dropped_bytes = dropped_bytes.saturating_add(rem as u64);
                }
            }
            drop(feed);
            drop(made);
            if let Some(slab) = made_slab.take() {
                return_recycled_slab(slab);
            }
            if dropped_count > 0 {
                count(DROPPED, dropped_count);
                count(DROPPED + 1, dropped_bytes);
            }
            return true;
        };
        let (heap_start, heap_end) = (heap.start, heap.end);
        // The range that needs upload memory, a new scratch slab, or a slab wait, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        let mut wait_slab: Option<(Arc<ScratchSlab>, usize)> = None;
        let mut need_slab_at: Option<usize> = None;
        let copies = pooled_copies.get_mut();
        let mut ev_count = 0u64;
        let mut ev_bytes = 0u64;
        let mut refused_count = 0u64;
        let mut refused_bytes = 0u64;
        while idx < ranges.len() {
            let (address, len) = ranges[idx];
            if len == 0 {
                idx += 1;
                at_override = None;
                refused = false;
                continue;
            }
            let end = address.saturating_add(len);
            let at = at_override.unwrap_or(address);
            let (from, to) = (at.max(heap_start), end.min(heap_end));
            if from < to {
                if to <= feed.cards_own_min || from >= feed.cards_own_max {
                    match feed.queue(heap_start, from, to, &mut made, &mut made_slab, copies) {
                        QueueOutcome::Done(opt_copy) => {
                            if let Some(copy) = opt_copy {
                                copies.push(copy, &mut feed);
                            }
                            ev_count += 1;
                            ev_bytes += (to - from) as u64;
                            #[cfg(feature = "diagnostics")]
                            if let Feed { follow, model: Some(model), .. } = &mut *feed {
                                follow.stated(from, to, event, model, heap_start);
                            }
                        }
                        QueueOutcome::NeedWait(slab) => {
                            wait_slab = Some((slab, from));
                            break;
                        }
                        QueueOutcome::NeedSlab => {
                            need_slab_at = Some(from);
                            break;
                        }
                        QueueOutcome::NeedMemory(want) => {
                            wanted = Some((want, from));
                            break;
                        }
                    }
                } else {
                    let pieces = outside(from, to, &feed.cards_own);
                    let mut kept = 0;
                    for (a, b) in pieces {
                        match feed.queue(heap_start, a, b, &mut made, &mut made_slab, copies) {
                            QueueOutcome::Done(opt_copy) => {
                                if let Some(copy) = opt_copy {
                                    copies.push(copy, &mut feed);
                                }
                                kept += b - a;
                                ev_count += 1;
                                ev_bytes += (b - a) as u64;
                                // With the check: the differing runs this covers are stated.
                                #[cfg(feature = "diagnostics")]
                                if let Feed { follow, model: Some(model), .. } = &mut *feed {
                                    follow.stated(a, b, event, model, heap_start);
                                }
                            }
                            QueueOutcome::NeedWait(slab) => {
                                wait_slab = Some((slab, a));
                                break;
                            }
                            QueueOutcome::NeedSlab => {
                                need_slab_at = Some(a);
                                break;
                            }
                            QueueOutcome::NeedMemory(want) => {
                                wanted = Some((want, a));
                                break;
                            }
                        }
                    }
                    // The card's own bytes passed over in this section.
                    let stop_at = wanted
                        .as_ref()
                        .map(|w| w.1)
                        .or_else(|| wait_slab.as_ref().map(|w| w.1))
                        .or(need_slab_at)
                        .unwrap_or(to);
                    let passed = stop_at - from;
                    if kept < passed {
                        if !refused {
                            refused_count += 1;
                            refused = true;
                        }
                        refused_bytes += (passed - kept) as u64;
                    }
                    if wait_slab.is_some() || need_slab_at.is_some() || wanted.is_some() {
                        break;
                    }
                }
            }
            idx += 1;
            at_override = None;
            refused = false;
        }
        drop(feed);
        if ev_count > 0 {
            count(2 * event as usize, ev_count);
            count(2 * event as usize + 1, ev_bytes);
        }
        if refused_count > 0 {
            count(REFUSED, refused_count);
        }
        if refused_bytes > 0 {
            count(REFUSED + 1, refused_bytes);
        }
        #[cfg(feature = "diagnostics")]
        count(HELD_US, held.elapsed().as_micros() as u64);
        // Execute all reserved copies unlocked before waiting on any slab or
        // allocating staging/slab memory, so this thread never waits on itself.
        copies.execute_all_reuse();
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        if let Some((slab, a)) = wait_slab {
            slab.in_flight.wait_zero();
            at_override = Some(a);
            continue;
        }
        if let Some(a) = need_slab_at {
            if made_slab.is_none() {
                made_slab = Some(ScratchSlab::new(SCRATCH_CAP));
            }
            at_override = Some(a);
            continue;
        }
        if let Some(slab) = made_slab.take() {
            return_recycled_slab(slab);
        }
        let Some((want, a)) = wanted else {
            try_early(QUEUED_BYTES.load(Ordering::Relaxed), crate::host::heap_early);
            return true;
        };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return false;
            }
        }
        at_override = Some(a);
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory, a file or storage read into it:
/// `crate::watch::our_write`, `crate::watch::writing`,
/// `crate::watch::kernel_wrote`, `crate::queue::Written`): what of it lies
/// in the fed heap goes up to the card buffer as an announcement does, since
/// title memory is the truth of every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = watch_range();
    let (start, end) = (start as usize, end as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let mut guard = feed();
    guard.cards_own_min = joined.first().map_or(usize::MAX, |r| r.0);
    guard.cards_own_max = joined.last().map_or(0, |r| r.1);
    guard.cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Reusable buffers for unlocked WC-staging materialization across submit
/// Phase A ([`detach_for_send`]) and `larp-emit` ([`DetachedSend::materialize`]).
#[derive(Default)]
struct DrainScratch {
    writes: Vec<SmallWrite>,
    slab: Option<Arc<ScratchSlab>>,
    blocks: Vec<CoalescedBlock>,
    gap_scratch: Vec<u8>,
    block_buf: Vec<u8>,
}

/// Bounded 4-slot recycler for [`DrainScratch`] so Phase A (submit thread),
/// Phase B (`larp-emit`), and concurrent DrawPacket flushes recycle 16 MiB
/// slabs and scratch vectors without page-faulting under `FEED`.
const DRAIN_POOL_CAP: usize = 4;
static DRAIN_POOL: Mutex<Vec<DrainScratch>> = Mutex::new(Vec::new());

fn take_drain_scratch() -> DrainScratch {
    DRAIN_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

fn take_recycled_slab() -> Option<Arc<ScratchSlab>> {
    let mut pool = DRAIN_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for entry in pool.iter_mut().rev() {
        if let Some(slab) = entry.slab.take() {
            return Some(slab);
        }
    }
    None
}

fn return_recycled_slab(slab: Arc<ScratchSlab>) {
    if slab.cap != SCRATCH_CAP {
        return;
    }
    let mut pool = DRAIN_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for entry in pool.iter_mut() {
        if entry.slab.is_none() {
            entry.slab = Some(slab);
            return;
        }
    }
    if pool.len() < DRAIN_POOL_CAP {
        pool.push(DrainScratch { slab: Some(slab), ..DrainScratch::default() });
    }
}

fn return_drain_scratch(mut scratch: DrainScratch) {
    // Only recycle slabs sized to `SCRATCH_CAP` so undersized synthetic slabs
    // can never be handed out to `Feed::scratch_slab`.
    if scratch.slab.as_ref().is_some_and(|s| s.cap != SCRATCH_CAP) {
        scratch.slab = None;
    }
    let mut pool = DRAIN_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < DRAIN_POOL_CAP {
        pool.push(scratch);
    } else if let Some(slab) = scratch.slab.take() {
        // Never discard a warm 16 MiB slab while a pooled slot lacks one.
        for entry in pool.iter_mut() {
            if entry.slab.is_none() {
                entry.slab = Some(slab);
                break;
            }
        }
    }
}

/// A batch of coalesced small writes and pre-cut staging pieces detached from
/// `FEED` so write-combined staging copies execute without holding `FEED`.
struct DetachedPending {
    writes: Vec<SmallWrite>,
    slab: Option<Arc<ScratchSlab>>,
    scratch_used: usize,
    blocks: Vec<CoalescedBlock>,
    gap_scratch: Vec<u8>,
    pieces: Vec<Piece>,
}

/// One deferred transient upload span whose staging piece was cut under `FEED`
/// so its title-memory read (`take` / `larp_read_in_place_avx512`) into WC
/// upload staging executes asynchronously on `larp-emit` inside
/// [`DetachedSend::materialize`].
struct DetachedDirect {
    src: usize,
    at: u64,
    len: u64,
    piece: Piece,
}

/// Fed-heap copy payload detached from `FEED` on the submit thread (Phase A)
/// so write-combined upload staging materialization and `wait_large` can run
/// off-thread (e.g. on `larp-emit` in Phase B) via [`DetachedSend::materialize`].
pub struct DetachedSend {
    detached: Option<DetachedPending>,
    detached_direct: Vec<DetachedDirect>,
    out_queued: Vec<Queued>,
    card_buffer: Option<ID3D12Resource>,
    wait_large: Option<Arc<InFlight>>,
    block_buf: Vec<u8>,
}

// SAFETY: `DetachedPending::pieces` holds mapped upload staging pointers
// (`Piece::data`) exclusively cut for this submission from arenas pinned by
// `staging.taken(..., submission)` until the submission lands, and
// `DetachedPending::slab` was detached from `FEED` before creating `DetachedSend`.
unsafe impl Send for DetachedSend {}

impl DetachedSend {
    /// Whether [`Self::materialize`] performs CPU staging copies or waits (used
    /// by `larp-emit` to decide whether to kick already-staged `pieces + owned_up`
    /// onto `copy_queue` ahead of `materialize`).
    #[inline]
    pub fn needs_materialize(&self) -> bool {
        self.detached.is_some() || !self.detached_direct.is_empty() || self.wait_large.is_some()
    }

    /// Completes unlocked slab waits, materializes coalesced blocks into
    /// write-combined upload staging memory, waits on any in-flight direct
    /// large copies, recycles scratch buffers into `DRAIN_POOL`, and returns
    /// `(queued, card_buffer)` ready for `copy_queue` recording.
    pub fn materialize(mut self) -> Option<(Vec<Queued>, ID3D12Resource)> {
        if let Some(mut batch) = self.detached.take() {
            // Wait unlocked for all small-write copies into the detached slab to
            // finish before reading their bytes into WC staging memory.
            if let Some(slab) = &batch.slab {
                slab.in_flight.wait_zero();
            }
            // SAFETY: `batch.slab.in_flight == 0` above and `batch.slab` was
            // detached from `FEED`, so no writers can touch it.
            let scratch_slice = batch
                .slab
                .as_ref()
                .map_or(&[][..], |s| unsafe { s.as_slice(batch.scratch_used) });
            let mut gap_cursor = 0usize;
            self.out_queued.reserve(batch.blocks.len());
            for (block, piece) in batch.blocks.iter().zip(batch.pieces.into_iter()) {
                let group = &mut batch.writes[block.first..block.first + block.count];
                // SAFETY: `piece.data` is an exclusively cut staging slice of
                // `block.end - block.start` bytes in an arena pinned by `sent_in >= number`.
                unsafe {
                    materialize_block_from_gaps(
                        block,
                        group,
                        scratch_slice,
                        &batch.gap_scratch,
                        &mut gap_cursor,
                        &mut self.block_buf,
                        piece.data,
                    );
                }
                append_queued(
                    &mut self.out_queued,
                    piece.buffer,
                    piece.offset,
                    piece.arena,
                    block.start,
                    block.end - block.start,
                );
            }
            debug_assert_eq!(gap_cursor, batch.gap_scratch.len());

            // Recycle buffer capacities and the drained slab into `DRAIN_POOL`.
            batch.writes.clear();
            if batch.writes.capacity() > 65536 {
                batch.writes.shrink_to(65536);
            }
            batch.blocks.clear();
            if batch.blocks.capacity() > 65536 {
                batch.blocks.shrink_to(65536);
            }
            batch.gap_scratch.clear();
            if batch.gap_scratch.capacity() > MAX_BRIDGED_GAP_BYTES as usize {
                batch.gap_scratch.shrink_to(65536);
            }
            if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
                self.block_buf.clear();
                self.block_buf.shrink_to(65536);
            }
            return_drain_scratch(DrainScratch {
                writes: batch.writes,
                slab: batch.slab,
                blocks: batch.blocks,
                gap_scratch: batch.gap_scratch,
                block_buf: std::mem::take(&mut self.block_buf),
            });
        } else if self.block_buf.capacity() > 0 {
            let mut block_buf = std::mem::take(&mut self.block_buf);
            if block_buf.capacity() > MAX_SPAN_BYTES as usize {
                block_buf.clear();
                block_buf.shrink_to(65536);
            }
            return_drain_scratch(DrainScratch {
                block_buf,
                ..DrainScratch::default()
            });
        }

        // Wait unlocked for all direct (> SMALL_MAX) copies and deferred
        // mid-submission flushes reserved before this drain to finish writing
        // their staging pieces before `Host::submit` executes CopyBufferRegion.
        if let Some(group) = self.wait_large.take() {
            group.wait_zero();
        }

        // Materialize deferred transient pool spans unlocked into their pre-cut
        // WC upload staging pieces (offloading title-memory reads onto `larp-emit`).
        if !self.detached_direct.is_empty() {
            self.out_queued.reserve(self.detached_direct.len());
            for direct in self.detached_direct.drain(..) {
                take(direct.src, direct.piece.data, direct.len as usize);
                append_queued(
                    &mut self.out_queued,
                    direct.piece.buffer,
                    direct.piece.offset,
                    direct.piece.arena,
                    direct.at,
                    direct.len,
                );
            }
        }

        if self.out_queued.is_empty() {
            None
        } else {
            let queued = std::mem::take(&mut self.out_queued);
            let buffer = self.card_buffer.take()?;
            if crate::cardzones::times() {
                lie(&queued);
            }
            Some((queued, buffer))
        }
    }
}

/// Detaches queued fed-heap copies and pending small writes from `FEED` for
/// submission `number` (under `FEED`, coalescing spans, snapshotting bridged
/// gaps, marking `staging.taken`, and swapping in clean scratch buffers).
/// Call [`DetachedSend::materialize`] (either immediately or on `larp-emit`)
/// to wait on unlocked copies and materialize write-combined staging memory.
fn detach_for_send_inner(number: u64, is_early: bool) -> Option<DetachedSend> {
    let mut scratch = take_drain_scratch();
    let mut made: Option<Made> = None;
    let mut pieces: Vec<Piece> = Vec::new();
    let mut detached: Option<DetachedPending> = None;
    let mut detached_direct: Vec<DetachedDirect> = Vec::new();
    let mut wait_large: Option<Arc<InFlight>> = None;
    let mut out_queued: Vec<Queued> = Vec::new();
    let mut card_buffer: Option<ID3D12Resource> = None;

    loop {
        let mut guard = feed();
        let held = std::time::Instant::now();
        if guard.pending_small.is_empty()
            && guard.pending_transient.is_empty()
            && guard.pending_transient_captured.is_empty()
        {
            QUEUED_BYTES.store(0, Ordering::Relaxed);
            QUEUED.store(false, Ordering::Release);
            if !guard.queued.is_empty() {
                let queued = std::mem::take(&mut guard.queued);
                take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
                if is_early {
                    guard.early_sent.extend(queued.iter().map(|q| (q.at, q.len)));
                    HAS_EARLY_SENT.store(true, Ordering::Release);
                }
                out_queued = queued;
                card_buffer = guard.heap.as_ref().map(|h| h.shadow.buffer.clone());
                wait_large = guard.detach_large_in_flight();
            }
            if !is_early && !guard.early_sent.is_empty() {
                guard.early_sent.clear();
                if guard.early_sent.capacity() > 65536 {
                    guard.early_sent.shrink_to(65536);
                }
                HAS_EARLY_SENT.store(false, Ordering::Release);
            }
            drop(guard);
            count(HELD_US, held.elapsed().as_micros() as u64);
            break;
        }
        let Some(heap_start) = guard.heap.as_ref().map(|h| h.start) else {
            guard.pending_small.clear();
            guard.reset_pending_bounds();
            guard.pending_transient.clear();
            guard.pending_transient_captured.clear();
            guard.transient_pool = None;
            guard.scratch_used = 0;
            QUEUED_BYTES.store(0, Ordering::Relaxed);
            QUEUED.store(false, Ordering::Release);
            if !is_early && !guard.early_sent.is_empty() {
                guard.early_sent.clear();
                HAS_EARLY_SENT.store(false, Ordering::Release);
            }
            drop(guard);
            count(HELD_US, held.elapsed().as_micros() as u64);
            break;
        };
        if !guard.pending_transient_captured.is_empty() {
            if let Err(want) = guard.drain_captured_transient(&mut made) {
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                drop(made.take());
                if let Some(m) = want.make() {
                    made = Some(m);
                    continue;
                }
                no_upload_memory();
                let mut guard = feed();
                let held = std::time::Instant::now();
                guard.capture_pending_transient(heap_start);
                let still_pending = !guard.pending_small.is_empty()
                    || !guard.pending_transient_captured.is_empty();
                if still_pending && (!guard.queued.is_empty() || !guard.early_sent.is_empty()) {
                    guard.forbid_gap_until_drained = true;
                }
                QUEUED_BYTES.store(0, Ordering::Relaxed);
                QUEUED.store(still_pending, Ordering::Release);
                if !guard.queued.is_empty() {
                    let queued = std::mem::take(&mut guard.queued);
                    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
                    if is_early {
                        guard.early_sent.extend(queued.iter().map(|q| (q.at, q.len)));
                        HAS_EARLY_SENT.store(true, Ordering::Release);
                    }
                    out_queued = queued;
                    card_buffer = guard.heap.as_ref().map(|h| h.shadow.buffer.clone());
                    wait_large = guard.detach_large_in_flight();
                }
                if !is_early && !guard.early_sent.is_empty() {
                    guard.early_sent.clear();
                    if guard.early_sent.capacity() > 65536 {
                        guard.early_sent.shrink_to(65536);
                    }
                    HAS_EARLY_SENT.store(false, Ordering::Release);
                }
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                break;
            }
        }
        let has_small = !guard.pending_small.is_empty();
        let mut writes = Vec::new();
        let mut blocks = Vec::new();
        pieces.clear();
        if has_small {
            let check_active = {
                #[cfg(feature = "diagnostics")]
                {
                    guard.model.is_some()
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    false
                }
            };
            let max_gap = effective_max_gap(guard.cards_own.is_empty(), check_active, guard.forbid_gap_until_drained);
            writes = std::mem::take(&mut guard.pending_small);
            blocks = std::mem::take(&mut guard.coalesced_blocks);
            let skip: &[(usize, usize)] =
                if max_gap > 0 && (!guard.queued.is_empty() || !guard.early_sent.is_empty()) {
                    let Feed { cards_own, queued, early_sent, skip_buf, .. } = &mut *guard;
                    merge_skip_ranges(
                        cards_own,
                        heap_start,
                        queued.iter().map(|q| (q.at, q.len)).chain(early_sent.iter().copied()),
                        skip_buf,
                    );
                    skip_buf.as_slice()
                } else {
                    guard.cards_own.as_slice()
                };
            coalesce_spans_into(
                &mut writes,
                heap_start,
                skip,
                max_gap,
                MAX_SPAN_BYTES,
                MAX_BRIDGED_GAP_BYTES,
                &mut blocks,
            );
            pieces.reserve(blocks.len());
            let mut failed: Option<(usize, Want)> = None;
            for (idx, block) in blocks.iter().enumerate() {
                match guard.staging.cut_from(block.end - block.start, &mut made) {
                    Ok(p) => pieces.push(p),
                    Err(want) => {
                        failed = Some((idx, want));
                        break;
                    }
                }
            }
            if let Some((failed_idx, want)) = failed {
                // Rare path: staging needs a new arena. Wait for any in-flight
                // small-write copies into `scratch_slab` (safe under `FEED` since
                // unlocked writers never acquire `FEED`), commit any already-cut
                // prefix into `guard.queued`, and retain the tail in `pending_small`
                // so retry / OOM handling matches `flush_pending` bit-for-bit.
                if let Some(slab) = &guard.scratch_slab {
                    slab.in_flight.wait_zero();
                }
                let slab = guard.scratch_slab.clone();
                let scratch_used = guard.scratch_used;
                for (block, piece) in blocks[..failed_idx].iter().zip(pieces.drain(..)) {
                    let group = &mut writes[block.first..block.first + block.count];
                    // SAFETY: `slab.in_flight == 0` above and `piece.data` is
                    // mapped upload memory of `block.end - block.start` bytes.
                    let scratch_slice = slab.as_ref().map_or(&[][..], |s| unsafe { s.as_slice(scratch_used) });
                    unsafe {
                        materialize_block_live(block, group, heap_start, scratch_slice, &mut guard.block_buf, piece.data);
                    }
                    guard.push_queued(piece.buffer, piece.offset, piece.arena, block.start, block.end - block.start);
                }
                retain_unflushed_writes(&mut writes, blocks[failed_idx].first);
                guard.pending_small = writes;
                guard.recompute_pending_bounds();
                blocks.clear();
                guard.coalesced_blocks = blocks;
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                drop(made.take());
                if let Some(m) = want.make() {
                    made = Some(m);
                    continue;
                }
                no_upload_memory();
                // Preserve any remaining un-flushed `pending_small` / `pending_transient`
                // so the next submission retries them once upload memory frees up
                // instead of silently dropping part of the batch, and forbid gap
                // bridging until retained writes drain cleanly (`05efaac9`).
                let mut guard = feed();
                let held = std::time::Instant::now();
                // Snapshot any deferred transient addresses into RAM before this
                // submission runs and lets the title reuse its transient pages.
                guard.capture_pending_transient(heap_start);
                if !guard.pending_small.is_empty() {
                    if !guard.queued.is_empty() || !guard.early_sent.is_empty() {
                        guard.forbid_gap_until_drained = true;
                    }
                    if let Some(slab) = guard.scratch_slab.clone() {
                        slab.in_flight.wait_zero();
                        let used = guard.scratch_used;
                        // SAFETY: `FEED` held and `slab.in_flight == 0`.
                        let slice = unsafe { slab.as_mut_slice(used) };
                        guard.scratch_used = compact_pending_slice(&mut guard.pending_small, slice);
                    }
                }
                let still_pending = !guard.pending_small.is_empty()
                    || !guard.pending_transient.is_empty()
                    || !guard.pending_transient_captured.is_empty();
                if still_pending && (!guard.queued.is_empty() || !guard.early_sent.is_empty()) {
                    guard.forbid_gap_until_drained = true;
                }
                QUEUED_BYTES.store(0, Ordering::Relaxed);
                QUEUED.store(still_pending, Ordering::Release);
                if !guard.queued.is_empty() {
                    let queued = std::mem::take(&mut guard.queued);
                    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
                    if is_early {
                        guard.early_sent.extend(queued.iter().map(|q| (q.at, q.len)));
                        HAS_EARLY_SENT.store(true, Ordering::Release);
                    }
                    out_queued = queued;
                    card_buffer = guard.heap.as_ref().map(|h| h.shadow.buffer.clone());
                    wait_large = guard.detach_large_in_flight();
                }
                if !is_early && !guard.early_sent.is_empty() {
                    guard.early_sent.clear();
                    if guard.early_sent.capacity() > 65536 {
                        guard.early_sent.shrink_to(65536);
                    }
                    HAS_EARLY_SENT.store(false, Ordering::Release);
                }
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                break;
            }
        }

        // Drain and coalesce deferred `pending_transient` spans, cutting staging
        // pieces for unlocked materialization into `DetachedDirect` on `larp-emit`.
        let mut transient_cut: Vec<(usize, usize, Piece)> = Vec::new();
        if !guard.pending_transient.is_empty() {
            let Feed { pending_transient, staging, .. } = &mut *guard;
            let (cut_ok, failed_want) = transient_drain_with(pending_transient, MAX_TRANSIENT_CHUNK, |start, end| {
                staging.cut_from((end - start) as u64, &mut made)
            });
            transient_cut = cut_ok;
            if let Some(want) = failed_want {
                // Commit all already-cut `pending_small` blocks first to keep order,
                // then commit any cut prefix of `pending_transient`; the un-cut tail
                // is already retained inside `guard.pending_transient`.
                if has_small {
                    if let Some(slab) = &guard.scratch_slab {
                        slab.in_flight.wait_zero();
                    }
                    let slab = guard.scratch_slab.clone();
                    let scratch_used = guard.scratch_used;
                    for (block, piece) in blocks.iter().zip(pieces.drain(..)) {
                        let group = &mut writes[block.first..block.first + block.count];
                        let scratch_slice = slab.as_ref().map_or(&[][..], |s| unsafe { s.as_slice(scratch_used) });
                        unsafe {
                            materialize_block_live(block, group, heap_start, scratch_slice, &mut guard.block_buf, piece.data);
                        }
                        guard.push_queued(piece.buffer, piece.offset, piece.arena, block.start, block.end - block.start);
                    }
                    writes.clear();
                    guard.pending_small = writes;
                    guard.reset_pending_bounds();
                    guard.scratch_used = 0;
                    blocks.clear();
                    guard.coalesced_blocks = blocks;
                }
                for (start, end, piece) in transient_cut.drain(..) {
                    let byte_len = end - start;
                    take(start, piece.data, byte_len);
                    guard.push_queued(
                        piece.buffer,
                        piece.offset,
                        piece.arena,
                        (start - heap_start) as u64,
                        byte_len as u64,
                    );
                }
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                drop(made.take());
                if let Some(m) = want.make() {
                    made = Some(m);
                    continue;
                }
                no_upload_memory();
                let mut guard = feed();
                let held = std::time::Instant::now();
                // Snapshot the uncut transient tail as live bytes into host RAM
                // so a later submission after OOM never reads recycled transient pages.
                guard.capture_pending_transient(heap_start);
                let still_pending = !guard.pending_small.is_empty()
                    || !guard.pending_transient.is_empty()
                    || !guard.pending_transient_captured.is_empty();
                if still_pending && (!guard.queued.is_empty() || !guard.early_sent.is_empty()) {
                    guard.forbid_gap_until_drained = true;
                }
                QUEUED_BYTES.store(0, Ordering::Relaxed);
                QUEUED.store(still_pending, Ordering::Release);
                if !guard.queued.is_empty() {
                    let queued = std::mem::take(&mut guard.queued);
                    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
                    if is_early {
                        guard.early_sent.extend(queued.iter().map(|q| (q.at, q.len)));
                        HAS_EARLY_SENT.store(true, Ordering::Release);
                    }
                    out_queued = queued;
                    card_buffer = guard.heap.as_ref().map(|h| h.shadow.buffer.clone());
                    wait_large = guard.detach_large_in_flight();
                }
                if !is_early && !guard.early_sent.is_empty() {
                    guard.early_sent.clear();
                    if guard.early_sent.capacity() > 65536 {
                        guard.early_sent.shrink_to(65536);
                    }
                    HAS_EARLY_SENT.store(false, Ordering::Release);
                }
                drop(guard);
                count(HELD_US, held.elapsed().as_micros() as u64);
                break;
            }
        }

        // Common path: snapshot bridged gap bytes under `FEED` (small, cached RAM),
        // mark all staging pieces taken by this in-flight submission (`number > finished()`
        // keeps their arenas pinned until the submission lands), swap in clean empty
        // buffers for concurrent announcers, and release `FEED` before waiting on
        // unlocked copies and copying to WC memory.
        if has_small {
            snapshot_blocks_gaps(&blocks, &writes, &mut scratch.gap_scratch, |gap_at, dst| {
                take(heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
            });
        }
        let prior_queued = std::mem::take(&mut guard.queued);
        take_queued_pieces(&prior_queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
        for piece in &pieces {
            guard.staging.taken(piece.arena, number);
        }
        for &(_, _, ref piece) in &transient_cut {
            guard.staging.taken(piece.arena, number);
        }
        if is_early {
            guard.early_sent.extend(prior_queued.iter().map(|q| (q.at, q.len)));
            guard.early_sent.extend(blocks.iter().map(|b| (b.start, b.end - b.start)));
            guard.early_sent.extend(
                transient_cut
                    .iter()
                    .map(|&(start, end, _)| ((start - heap_start) as u64, (end - start) as u64)),
            );
            if !guard.early_sent.is_empty() {
                HAS_EARLY_SENT.store(true, Ordering::Release);
            }
        } else if !guard.early_sent.is_empty() {
            guard.early_sent.clear();
            if guard.early_sent.capacity() > 65536 {
                guard.early_sent.shrink_to(65536);
            }
            HAS_EARLY_SENT.store(false, Ordering::Release);
        }
        if guard.pending_transient.capacity() > 65536 {
            guard.pending_transient.shrink_to(65536);
        }
        card_buffer = guard.heap.as_ref().map(|h| h.shadow.buffer.clone());
        out_queued = prior_queued;
        wait_large = guard.detach_large_in_flight();
        let (detached_slab, detached_scratch_used) = if has_small {
            let slab = std::mem::replace(&mut guard.scratch_slab, scratch.slab.take().or_else(take_recycled_slab));
            let used = std::mem::replace(&mut guard.scratch_used, 0);
            guard.pending_small = std::mem::take(&mut scratch.writes);
            guard.reset_pending_bounds();
            guard.coalesced_blocks = std::mem::take(&mut scratch.blocks);
            (slab, used)
        } else {
            (None, 0)
        };
        guard.forbid_gap_until_drained = false;
        QUEUED_BYTES.store(0, Ordering::Relaxed);
        QUEUED.store(false, Ordering::Release);
        drop(guard);
        count(HELD_US, held.elapsed().as_micros() as u64);
        if has_small {
            detached = Some(DetachedPending {
                writes,
                slab: detached_slab,
                scratch_used: detached_scratch_used,
                blocks,
                gap_scratch: std::mem::take(&mut scratch.gap_scratch),
                pieces,
            });
        }
        if !transient_cut.is_empty() {
            detached_direct.reserve(transient_cut.len());
            for (start, end, piece) in transient_cut {
                detached_direct.push(DetachedDirect {
                    src: start,
                    at: (start - heap_start) as u64,
                    len: (end - start) as u64,
                    piece,
                });
            }
        }
        break;
    }

    drop(made);

    if detached.is_none() && detached_direct.is_empty() && out_queued.is_empty() {
        return_drain_scratch(scratch);
        return None;
    }

    let block_buf = std::mem::take(&mut scratch.block_buf);
    if detached.is_none() {
        // `scratch` still owns its recycled `writes`/`slab`/`blocks`/`gap_scratch`.
        return_drain_scratch(scratch);
    }

    Some(DetachedSend {
        detached,
        detached_direct,
        out_queued,
        card_buffer,
        wait_large,
        block_buf,
    })
}

/// Detaches queued fed-heap copies for `submission` (tail pass) so the caller
/// can offload write-combined staging materialization and `wait_large` onto a
/// worker thread (such as `larp-emit`) via [`DetachedSend::materialize`].
pub fn detach_for_send(submission: u64) -> Option<DetachedSend> {
    detach_for_send_inner(submission, false)
}

/// Early-pass variant of [`detach_for_send`] for `Host::early_copy_kick`.
#[allow(dead_code)]
pub(crate) fn detach_for_send_early(submission: u64) -> Option<DetachedSend> {
    detach_for_send_inner(submission, true)
}

/// Drains `pending_small` into `queued` and materializes into upload staging,
/// returning `(queued, card_buffer)` for submission `number`.
fn drain_for_send(number: u64, is_early: bool) -> Option<(Vec<Queued>, ID3D12Resource)> {
    detach_for_send_inner(number, is_early).and_then(DetachedSend::materialize)
}

/// Whether the active submission has early-drained ranges awaiting tail-drain cleanup.
#[inline]
pub(crate) fn has_early_sent() -> bool {
    HAS_EARLY_SENT.load(Ordering::Acquire)
}

/// Early-drains queued fed-heap copies at the start of `Host::submit`
/// (`Host::early_copy_kick`) and records their destination spans in
/// `Feed::early_sent` so later gap-bridging flushes in the same submission
/// cannot bridge across them.
pub(crate) fn take_for_send_early(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    drain_for_send(number, true)
}

/// Drains queued fed-heap copies for submission `number` (tail pass) so
/// `Host::submit` can batch them with disjoint `small_send` copies in one
/// `copy_send` call, clearing any `early_sent` exclusions from `early_copy_kick`.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    drain_for_send(number, false)
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let Some((queued, buffer)) = drain_for_send(number, false) else { return };
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
}

#[cfg(test)]
pub(crate) struct TestRangeGuard {
    prev: Option<TestWatchState>,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(test)]
impl Drop for TestRangeGuard {
    fn drop(&mut self) {
        TEST_WATCH_STATE.with(|slot| slot.set(self.prev));
    }
}

/// Temporarily exposes `[start, end)` as the fed-heap address range so GPU-free
/// unit tests can observe [`layer_wrote`] notifications via [`test_dropped_counts`].
/// Restores the prior thread-local test state on drop.
#[cfg(test)]
pub(crate) fn test_watch_range(start: usize, end: usize) -> TestRangeGuard {
    let prev = TEST_WATCH_STATE.with(|slot| {
        slot.replace(Some(TestWatchState {
            start: start as u64,
            end: end as u64,
            hooked: true,
            not_fed: false,
        }))
    });
    TestRangeGuard {
        prev,
        _not_send: std::marker::PhantomData,
    }
}

/// Cumulative `(events, bytes)` recorded by [`written`] when no card buffer is
/// installed yet (`DROPPED`), for delta assertions in GPU-free unit tests.
#[cfg(test)]
pub(crate) fn test_dropped_counts() -> (u64, u64) {
    (COUNTS[DROPPED].load(Ordering::Relaxed), COUNTS[DROPPED + 1].load(Ordering::Relaxed))
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    #[test]
    fn coalesces_overlapping_touching_and_nearby_outside_cards_own() {
        let heap_start = 0x1000_0000usize;
        let cards_own = vec![(heap_start + 500, heap_start + 600)];
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 64 },
            // Overlaps first write (later scratch_off wins)
            SmallWrite { at: 32, scratch_off: 64, len: 64 },
            // Gap of 128 bytes (<= 512, outside cards_own) -> merges
            SmallWrite { at: 224, scratch_off: 128, len: 64 },
            // Gap crosses cards_own [500, 600) -> MUST NOT merge
            SmallWrite { at: 620, scratch_off: 192, len: 32 },
            // Touching [620, 652) -> merges
            SmallWrite { at: 652, scratch_off: 224, len: 32 },
            // Gap > 512 -> separate block
            SmallWrite { at: 2000, scratch_off: 256, len: 16 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 512, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 288, true));
        assert_eq!(
            writes[blocks[0].first..blocks[0].first + blocks[0].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![0, 64, 128]
        );
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (620, 684, false));
        assert_eq!(
            writes[blocks[1].first..blocks[1].first + blocks[1].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![192, 224]
        );
        assert_eq!((blocks[2].start, blocks[2].end, blocks[2].has_overlap), (2000, 2016, false));
    }

    #[test]
    fn assemble_block_replays_snapshots_chronologically_and_bridges_gaps() {
        let heap_start = 0x2000_0000usize;
        // Simulated CPU title memory (mutated after snapshots to prove snapshot isolation).
        let mut title_mem = vec![0xAAu8; 64];
        // cards_own covers [40, 48): must never be bridged or read.
        let cards_own = vec![(heap_start + 40, heap_start + 48)];
        let mut scratch = Vec::new();
        let mut push_write = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // 0: [0..8) = 0x11
        let w0 = push_write(0, &[0x11; 8]);
        // 1: [4..12) = 0x22 (overlaps w0 on [4..8), must win)
        let w1 = push_write(4, &[0x22; 8]);
        // gap [12..20) in CPU title_mem = 0x77 (outside cards_own)
        title_mem[12..20].fill(0x77);
        // 2: [20..28) = 0x33
        let w2 = push_write(20, &[0x33; 8]);
        // 3: late write landing inside the gap [14..18) = 0x44 (must override gap read!)
        let w3 = push_write(14, &[0x44; 4]);
        // Touching write [28..32) = 0x55
        let w4 = push_write(28, &[0x55; 4]);
        // Separate write after cards_own [50..54) = 0x66
        let w5 = push_write(50, &[0x66; 4]);

        // Mutate title_mem at snapshotted offsets to prove snapshots (not live memory) win.
        title_mem[0..12].fill(0xEE);
        title_mem[14..18].fill(0xEE);
        title_mem[20..32].fill(0xEE);

        let mut writes = vec![w0, w1, w2, w3, w4, w5];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2, "cards_own must split the two blocks");
        assert_eq!((blocks[0].start, blocks[0].end), (0, 32));
        assert_eq!((blocks[1].start, blocks[1].end), (50, 54));

        let mut out = Vec::new();
        let mut gap_reads = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |at, dst| {
            gap_reads.push((at, at + dst.len() as u64));
            dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
        });
        // Only uncovered gaps [12..14) and [18..20) are read from title_mem (never [40..48)).
        assert_eq!(gap_reads, vec![(12, 14), (18, 20)]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x11; 4]); // [0..4)
        expected.extend_from_slice(&[0x22; 8]); // [4..12) w1 overwrote w0 on [4..8)
        expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap from title_mem
        expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 snapshot wins over title_mem
        expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap from title_mem
        expected.extend_from_slice(&[0x33; 8]); // [20..28) w2
        expected.extend_from_slice(&[0x55; 4]); // [28..32) w4 touching
        assert_eq!(out, expected);
    }

    #[test]
    fn caps_coalesced_span_and_total_bridged_gap_budget() {
        let heap_start = 0x3000_0000usize;
        // 2,000 sparse 1-byte writes separated by COALESCE_GAP: without caps
        // this would amplify 2 KB of scratch into a single span of ~2 MB!
        let mut writes: Vec<SmallWrite> = (0..2000u32)
            .map(|i| SmallWrite { at: u64::from(i) * (COALESCE_GAP + 1), scratch_off: i, len: 1 })
            .collect();
        let max_span = 64 << 10;
        let max_total_gap = 128 << 10;
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], COALESCE_GAP, max_span, max_total_gap, &mut blocks);
        let mut total_gap = 0u64;
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {}", b.end - b.start, max_span);
            let group = &writes[b.first..b.first + b.count];
            let payload: u64 = group.iter().map(|w| u64::from(w.len)).sum();
            total_gap += (b.end - b.start).saturating_sub(payload);
        }
        assert!(total_gap <= max_total_gap, "total bridged gap {total_gap} exceeded budget {max_total_gap}");
        assert!(blocks.len() > 2, "sparse writes must split once span/gap caps are hit");
    }

    /// `n` writes of `len` bytes, one every `stride` bytes.
    fn strided(n: u32, stride: u64, len: u32) -> Vec<SmallWrite> {
        (0..n).map(|i| SmallWrite { at: u64::from(i) * stride, scratch_off: i * len, len }).collect()
    }

    /// The flush's plan for `writes`, with the limits the feed runs with.
    fn planned(writes: &mut [SmallWrite], heap_start: usize, cards_own: &[(usize, usize)]) -> Vec<CoalescedBlock> {
        let mut blocks = Vec::new();
        coalesce_spans_into(
            writes,
            heap_start,
            cards_own,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        blocks
    }

    #[test]
    fn draw_record_writes_merge_up_to_the_span_cap() {
        // 92 bytes written of every 768-byte record: gaps of 676 bytes. With
        // MAX_SPAN_BYTES = 512 KiB (524,288 B), 683 records end at
        // 682 * 768 + 92 = 523,868 bytes, inside the span cap; the 684th would
        // end past it.
        let mut writes = strided(750, 768, 92);
        let blocks = planned(&mut writes, 0x3000_0000, &[]);
        assert_eq!(blocks.iter().map(|b| b.count).collect::<Vec<_>>(), [683, 67]);
        assert_eq!((blocks[0].start, blocks[0].end), (0, 682 * 768 + 92));
        for b in &blocks {
            assert!(b.end - b.start <= MAX_SPAN_BYTES, "span {} over the cap", b.end - b.start);
        }
    }

    #[test]
    fn a_gap_merges_at_the_limit_and_not_one_byte_past_it() {
        let after = |gap: u64| {
            let mut writes = vec![
                SmallWrite { at: 0, scratch_off: 0, len: 92 },
                SmallWrite { at: 92 + gap, scratch_off: 92, len: 92 },
            ];
            planned(&mut writes, 0x3000_0000, &[]).len()
        };
        assert_eq!(after(COALESCE_GAP), 1);
        assert_eq!(after(COALESCE_GAP + 1), 2);
    }

    #[test]
    fn the_cards_own_range_inside_a_record_gap_blocks_the_merge() {
        let heap_start = 0x3000_0000usize;
        // The 676-byte gap is [92, 768).
        let gap = (heap_start + 92, heap_start + 768);
        for own in [
            (gap.0 + 300, gap.0 + 301), // one byte in the middle
            (gap.0, gap.0 + 1),         // its first byte
            (gap.1 - 1, gap.1),         // its last byte
            gap,                        // all of it
        ] {
            let mut writes = strided(2, 768, 92);
            assert_eq!(planned(&mut writes, heap_start, &[own]).len(), 2, "bridged over {own:#x?}");
        }
        // Control: ranges that only touch the span or the gap do not block it.
        let beside = [(heap_start - 64, heap_start), (heap_start + 768 + 92, heap_start + 4096)];
        assert_eq!(planned(&mut strided(2, 768, 92), heap_start, &beside).len(), 1);
    }

    #[test]
    fn the_flushs_gap_budget_holds_a_frame_of_records_and_stops_past_its_share() {
        let bridged = |writes: &[SmallWrite], blocks: &[CoalescedBlock]| -> u64 {
            blocks
                .iter()
                .map(|b| {
                    let group = &writes[b.first..b.first + b.count];
                    (b.end - b.start) - group.iter().map(|w| u64::from(w.len)).sum::<u64>()
                })
                .sum()
        };
        // 750 records: 748 gaps of 676 bytes are bridged across 2 spans (the
        // other gap falls on the 512 KiB span boundary), and the budget breaks
        // none up.
        let mut records = strided(750, 768, 92);
        let blocks = planned(&mut records, 0, &[]);
        assert_eq!(blocks.len(), 2);
        assert_eq!(bridged(&records, &blocks), 748 * 676);
        // Many more: gaps over 64 bytes stop at three quarters of 1 MiB, and
        // the rest go up apart.
        let mut many = strided(MAX_PENDING_WRITES as u32, 768, 92);
        let blocks = planned(&mut many, 0, &[]);
        let total = bridged(&many, &blocks);
        assert!(total <= 786_432, "bridged {total} bytes");
        assert!(total > 786_432 - 676, "the budget must be used up before it stops: {total} bytes");
        assert!(blocks.len() > 6_000, "writes past the budget go up apart: {} blocks", blocks.len());
        // Narrow gaps may take all of it, and no more.
        let mut narrow = strided(40_000, 65, 1);
        let blocks = planned(&mut narrow, 0, &[]);
        let total = bridged(&narrow, &blocks);
        assert!(total <= 1 << 20 && total > (1 << 20) - 64, "bridged {total} bytes");
    }

    #[test]
    fn a_late_write_inside_a_bridged_record_gap_wins_over_title_memory() {
        let mut scratch = Vec::new();
        let mut push = |at: u64, bytes: &[u8]| {
            let w = SmallWrite { at, scratch_off: scratch.len() as u32, len: bytes.len() as u32 };
            scratch.extend_from_slice(bytes);
            w
        };
        let mut writes =
            vec![push(0, &[0x11; 92]), push(768, &[0x22; 92]), push(400, &[0x33; 16]), push(408, &[0x44; 16])];
        let blocks = planned(&mut writes, 0x3000_0000, &[]);
        assert_eq!(blocks.len(), 1);
        let b = blocks[0];
        assert_eq!((b.start, b.end, b.count), (0, 860, 4));
        let mut out = Vec::new();
        assemble_block(b.start, b.end, &mut writes[b.first..b.first + b.count], &scratch, &mut out, |_, dst| dst.fill(0x77));
        assert_eq!(out[..92], [0x11; 92]);
        assert_eq!(out[92..400], [0x77; 308]);
        assert_eq!(out[400..408], [0x33; 8]);
        assert_eq!(out[408..424], [0x44; 16], "the later of two writes in the gap");
        assert_eq!(out[424..768], [0x77; 344]);
        assert_eq!(out[768..], [0x22; 92]);
    }

    #[test]
    fn pending_metadata_cap_bounds_sparse_one_byte_writes() {
        // The predicate `queue()` uses: the count cap flips exactly at
        // `MAX_PENDING_WRITES`, the scratch cap still bounds payload bytes.
        assert!(!pending_over_cap(MAX_PENDING_WRITES - 1, 0, 1));
        assert!(pending_over_cap(MAX_PENDING_WRITES, 0, 1));
        assert!(!pending_over_cap(0, SCRATCH_CAP - 1, 1));
        assert!(pending_over_cap(0, SCRATCH_CAP, 1));

        // Adversarial feed: 1-byte writes one gap byte too far apart to merge
        // (gap COALESCE_GAP + 1), so none merge and each one needs its own `CoalescedBlock`. 16,384
        // writes is two full cap windows plus change.
        let step = COALESCE_GAP + 2;
        let mut pending: Vec<SmallWrite> = Vec::new();
        let mut scratch: Vec<u8> = Vec::new();
        let mut peak_writes = 0usize;
        let mut peak_metadata = 0usize;
        let mut flushes = 0usize;
        for i in 0..(MAX_PENDING_WRITES as u64 * 2) {
            if pending_over_cap(pending.len(), scratch.len(), 1) {
                // What `flush_pending` plans before handing blocks to staging.
                let mut blocks = Vec::new();
                coalesce_spans_into(
                    &mut pending,
                    0,
                    &[],
                    COALESCE_GAP,
                    MAX_SPAN_BYTES,
                    MAX_BRIDGED_GAP_BYTES,
                    &mut blocks,
                );
                assert_eq!(blocks.len(), pending.len(), "sparse writes must not merge");
                let retained = pending.len() * std::mem::size_of::<SmallWrite>()
                    + blocks.len() * std::mem::size_of::<CoalescedBlock>();
                assert!(retained <= 1 << 20, "flush metadata {retained} B over 1 MiB");
                pending.clear();
                scratch.clear();
                flushes += 1;
            }
            let off = scratch.len() as u32;
            scratch.push(0);
            pending.push(SmallWrite { at: i * step, scratch_off: off, len: 1 });
            peak_writes = peak_writes.max(pending.len());
            assert!(pending.len() <= MAX_PENDING_WRITES, "buffered {} writes over the cap", pending.len());
            // Worst-case plan for this buffered state: one block per write.
            let metadata = pending.len()
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>());
            peak_metadata = peak_metadata.max(metadata);
            assert!(metadata <= 1 << 20, "buffered metadata {metadata} B over 1 MiB");
        }
        assert_eq!(peak_writes, MAX_PENDING_WRITES, "the cap must actually be reached");
        assert_eq!(flushes, 1, "two cap windows need exactly one early flush");
        assert_eq!(
            peak_metadata,
            MAX_PENDING_WRITES
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>())
        );
        assert_eq!(peak_metadata, 917_504, "x64 metadata budget changed");
    }

    #[test]
    fn retry_after_partial_flush_preserves_chronological_order() {
        let heap_start = 0x4000_0000usize;
        let mut scratch = Vec::new();
        let mut pending = Vec::new();
        let push = |pending: &mut Vec<SmallWrite>, scratch: &mut Vec<u8>, at: u64, bytes: &[u8]| {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            pending.push(SmallWrite { at, scratch_off: off, len: bytes.len() as u32 });
        };
        // 3 early blocks that will "flush" before Err(want)
        push(&mut pending, &mut scratch, 0, &[0x01; 16]);
        push(&mut pending, &mut scratch, 2000, &[0x02; 16]);
        push(&mut pending, &mut scratch, 4000, &[0x03; 16]);
        // 2 later blocks that stay pending after Err(want)
        push(&mut pending, &mut scratch, 10_000, &[0xAA; 16]);
        push(&mut pending, &mut scratch, 20_000, &[0xBB; 16]);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 5);
        // Simulate Err(want) on block index 3: keep remaining tail [3..].
        retain_unflushed_writes(&mut pending, blocks[3].first);
        assert_eq!(pending.len(), 2);

        // While the Feed lock is dropped for want.make(), another thread writes
        // newer bytes overlapping the pending write at 10_000.
        push(&mut pending, &mut scratch, 10_000, &[0xCC; 16]);

        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (10_000, 10_016, true));

        let mut out = Vec::new();
        let group = &mut pending[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |_, _| unreachable!());
        assert_eq!(out, vec![0xCCu8; 16], "newer write arriving during retry must beat older pending snapshot");
    }

    #[test]
    fn overlapping_writes_across_max_span_boundary_keep_last_writer_wins() {
        let heap_start = 0x5000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // Older write straddling the max_span boundary [104..144) = 0x11
        let w_old = push(104, &[0x11; 40]);
        // Leading write [0..96) = 0x22
        let w_head = push(0, &[0x22; 96]);
        // Newer write [96..120) = 0x99 (touching w_head, overlapping w_old on [104..120))
        let w_new = push(96, &[0x99; 24]);

        let mut writes = vec![w_old, w_head, w_new];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);

        // Emitted blocks must be strictly disjoint so copy_runs never reorders overlaps.
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "emitted blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        // Apply all blocks sequentially to a simulated GPU buffer and verify byte-for-byte result.
        let mut gpu = vec![0u8; 160];
        let mut out = Vec::new();
        for b in &blocks {
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(&gpu[0..96], &[0x22; 96]);
        assert_eq!(&gpu[96..120], &[0x99; 24], "newer write must win over older write on [104..120)");
        assert_eq!(&gpu[120..144], &[0x11; 24]);
    }

    #[test]
    fn zero_max_gap_merges_only_overlapping_and_touching() {
        let heap_start = 0x6000_0000usize;
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 32 },
            SmallWrite { at: 16, scratch_off: 32, len: 32 },  // overlaps -> merges
            SmallWrite { at: 48, scratch_off: 64, len: 16 },  // touching -> merges
            SmallWrite { at: 65, scratch_off: 80, len: 16 },  // 1-byte gap -> MUST NOT merge when max_gap == 0
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 64, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (65, 81, false));
    }

    #[test]
    fn compact_pending_reclaims_flushed_scratch_and_preserves_order() {
        let mut scratch = Vec::new();
        scratch.extend_from_slice(&[0xFF; 100]); // dead flushed bytes [0..100)
        let off1 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x11; 8]);
        scratch.extend_from_slice(&[0xEE; 50]); // dead flushed bytes
        let off2 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x22; 12]);

        // Unsorted by scratch_off (e.g. after coalesce_spans_into sorted by `at`)
        let mut pending = vec![
            SmallWrite { at: 10, scratch_off: off2, len: 12 },
            SmallWrite { at: 500, scratch_off: off1, len: 8 },
        ];
        compact_pending_writes(&mut pending, &mut scratch);
        assert_eq!(scratch.len(), 20);
        assert_eq!(pending[0], SmallWrite { at: 500, scratch_off: 0, len: 8 });
        assert_eq!(pending[1], SmallWrite { at: 10, scratch_off: 8, len: 12 });
        assert_eq!(&scratch[0..8], &[0x11; 8]);
        assert_eq!(&scratch[8..20], &[0x22; 12]);
    }

    #[test]
    fn pending_conflicts_skips_disjoint_large_writes_and_catches_overlap_or_gap() {
        let pending = vec![
            SmallWrite { at: 1000, scratch_off: 0, len: 64 },
            SmallWrite { at: 5000, scratch_off: 64, len: 32 },
        ];
        // Far away in both directions -> no flush needed (O(1) envelope skip)
        assert!(!pending_conflicts(&pending, 1000, 5032, 20_000, 30_000, 512));
        assert!(!pending_conflicts(&pending, 1000, 5032, 0, 400, 512));
        // Strictly outside pad (1064 + 512 = 1576) -> no conflict
        assert!(!pending_conflicts(&pending, 1000, 5032, 1576, 4488, 512));
        // Within pad of [1000, 1064) -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 1500, 4000, 512));
        // Direct overlap with [5000, 5032) even with pad == 0 -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 5016, 12_000, 0));
    }

    #[test]
    fn long_overlap_chain_stays_within_max_span_and_preserves_order() {
        let heap_start = 0x7000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut writes = Vec::new();
        let mut expected = vec![0u8; 512];

        // Build an overlapping staircase [0..448) > 3 * max_span, then add an
        // older write straddling a split boundary followed by a newer override.
        for i in 0..27u64 {
            let at = i * 16;
            let val = (i as u8).wrapping_add(1);
            let bytes = [val; 32];
            let off = scratch.len() as u32;
            scratch.extend_from_slice(&bytes);
            writes.push(SmallWrite { at, scratch_off: off, len: 32 });
            expected[at as usize..at as usize + 32].fill(val);
        }
        // Newer write straddling the 128-byte and 256-byte boundaries ([120..264)).
        let override_bytes = [0xFEu8; 144];
        let off = scratch.len() as u32;
        scratch.extend_from_slice(&override_bytes);
        writes.push(SmallWrite { at: 120, scratch_off: off, len: 144 });
        expected[120..264].fill(0xFE);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert!(blocks.len() >= 4, "long overlap chain must split into <= max_span windows");
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "split blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        let mut gpu = vec![0u8; 512];
        let mut out = Vec::new();
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {max_span}", b.end - b.start);
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(gpu, expected);
    }

    #[test]
    fn coalesces_gaps_and_overlaps_outside_cards_own() {
        let heap_start = 0x8000_0000usize;
        // cards_own splits [160 KiB .. 164 KiB) so bridging must stop there.
        let cards_own = vec![(heap_start + (160 << 10), heap_start + (164 << 10))];
        let mut writes = vec![
            // Simulated overlapping page writes + full override.
            SmallWrite { at: 4096, scratch_off: 0, len: 12_288 },
            SmallWrite { at: 0, scratch_off: 12_288, len: 4096 },
            SmallWrite { at: 0, scratch_off: 16_384, len: 16_384 },
            // Next chunk 256 B past the page (<= COALESCE_GAP = 512) -> bridges!
            SmallWrite { at: 16_384 + 256, scratch_off: 32_768, len: 4096 },
            // Chunk after cards_own (gap crosses cards_own) -> must NOT bridge.
            SmallWrite { at: (164 << 10) + 64, scratch_off: 36_864, len: 4096 },
            // Gap of COALESCE_GAP + 1 -> must NOT bridge.
            SmallWrite { at: (164 << 10) + 64 + 4096 + COALESCE_GAP + 1, scratch_off: 40_960, len: 4096 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(
            &mut writes,
            heap_start,
            &cards_own,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 16_384 + 256 + 4096, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), ((164 << 10) + 64, (168 << 10) + 64, false));
        assert_eq!(blocks[2].count, 1);
    }

    #[test]
    fn covering_latest_detects_full_span_override_and_rejects_partial_newer_write() {
        let older_a = SmallWrite { at: 0, scratch_off: 0, len: 4096 };
        let older_b = SmallWrite { at: 4096, scratch_off: 4096, len: 61_440 };
        let full_latest = SmallWrite { at: 0, scratch_off: 65_536, len: 65_536 };
        assert_eq!(covering_latest(0, 65_536, &[older_a, full_latest, older_b]), Some(full_latest));

        // Newer partial write does NOT cover the full span -> must return None.
        let partial_newer = SmallWrite { at: 1024, scratch_off: 131_072, len: 256 };
        assert_eq!(covering_latest(0, 65_536, &[older_a, full_latest, partial_newer]), None);

        // Split sub-window inside a larger latest write -> covered!
        assert_eq!(covering_latest(16_384, 32_768, &[older_a, full_latest, older_b]), Some(full_latest));
    }

    #[test]
    fn queued_direct_destination_blocks_gap_bridging_while_disjoint_gaps_still_coalesce() {
        let heap_start = 0x5000_0000usize;
        let cards_own = vec![(heap_start + 0x10_0000, heap_start + 0x10_1000)];
        let mut skip = Vec::new();
        // Simulate an already-queued direct snapshot covering [0, 16640) plus an
        // overlapping/touching queued entry to verify interval merging too.
        merge_skip_ranges(&cards_own, heap_start, [(0, 16_640), (16_000, 640)], &mut skip);
        assert_eq!(
            skip,
            vec![
                (heap_start, heap_start + 16_640),
                (heap_start + 0x10_0000, heap_start + 0x10_1000),
            ]
        );

        // Small writes [0, 8192) and [8448, 16640) have a 256B gap inside [0, 16640):
        // must NOT bridge across [8192, 8448) so live CPU mutations cannot overwrite
        // the earlier queued snapshot. Meanwhile, disjoint [32768, 36864) and
        // [37120, 41216) with a 256B gap MUST still coalesce.
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 8192 },
            SmallWrite { at: 8448, scratch_off: 8192, len: 8192 },
            SmallWrite { at: 32_768, scratch_off: 16_384, len: 4096 },
            SmallWrite { at: 37_120, scratch_off: 20_480, len: 4096 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(
            &mut writes,
            heap_start,
            &skip,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end), (0, 8192));
        assert_eq!((blocks[1].start, blocks[1].end), (8448, 16_640));
        assert_eq!((blocks[2].start, blocks[2].end), (32_768, 41_216));

        // After an OOM drain empties `queued` while retaining pending writes
        // `[1024, 1040)` and `[1296, 1312)`, `forbid_gap_until_drained` forces
        // `effective_max_gap == 0` so `[1040, 1296)` cannot bridge over the
        // drained `[0, 16640)` snapshot on retry.
        assert_eq!(effective_max_gap(false, false, false), COALESCE_GAP);
        assert_eq!(effective_max_gap(false, false, true), 0);
        let mut retained = vec![
            SmallWrite { at: 1024, scratch_off: 0, len: 16 },
            SmallWrite { at: 1296, scratch_off: 16, len: 16 },
        ];
        coalesce_spans_into(
            &mut retained,
            heap_start,
            &cards_own,
            effective_max_gap(false, false, true),
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end), (1024, 1040));
        assert_eq!((blocks[1].start, blocks[1].end), (1296, 1312));
    }

    #[test]
    fn coalesce_gap_4096_bridges_up_to_4096_and_stops_at_4097_or_skip() {
        assert_eq!(SMALL_MAX, 64 << 10);
        assert_eq!(COALESCE_GAP, 4096);
        assert_eq!(SCRATCH_CAP, 16 << 20);
        assert_eq!(MAX_PENDING_WRITES, 16384);
        assert_eq!(MAX_BRIDGED_GAP_BYTES, 1 << 20);
        let heap_start = 0x9000_0000usize;
        let cards_own = vec![(heap_start + 200_000, heap_start + 200_064)];
        let page = SMALL_MAX as u32;
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: page },
            // Two 64 KiB transient pages separated by exactly 4096 B -> bridges!
            SmallWrite { at: u64::from(page) + 4096, scratch_off: page, len: page },
            // Gap of 4097 B -> must NOT bridge!
            SmallWrite {
                at: u64::from(page) * 2 + 4096 + 4097,
                scratch_off: page * 2,
                len: 64,
            },
            // Gap of 512 B crossing `cards_own` [200_000, 200_064) -> must NOT bridge!
            SmallWrite { at: 199_900, scratch_off: page * 2 + 64, len: 64 },
            SmallWrite { at: 200_100, scratch_off: page * 2 + 128, len: 64 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(
            &mut writes,
            heap_start,
            &cards_own,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 4);
        assert_eq!((blocks[0].start, blocks[0].end), (0, u64::from(page) * 2 + 4096));
        assert_eq!(
            (blocks[1].start, blocks[1].end),
            (u64::from(page) * 2 + 4096 + 4097, u64::from(page) * 2 + 4096 + 4097 + 64)
        );
        assert_eq!((blocks[2].start, blocks[2].end), (199_900, 199_964));
        assert_eq!((blocks[3].start, blocks[3].end), (200_100, 200_164));
    }

    #[test]
    fn detached_gap_snapshot_isolates_unlocked_materialization_from_concurrent_mutations() {
        let heap_start = 0xA000_0000usize;
        let mut title_mem = vec![0x5Au8; 4096];
        // Pre-detach gap bytes in live title memory.
        title_mem[16..1040].fill(0x33);
        title_mem[2064..2080].fill(0x66);
        let mut scratch = Vec::new();
        let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // Non-overlapping block with 1024 B gap (<= 2048).
        let w0 = push(0, &[0x11; 16]);
        let w1 = push(1040, &[0x22; 16]);
        // Overlapping block with gap + split-window coverage.
        let w2 = push(2048, &[0x44; 16]);
        let w3 = push(2080, &[0x55; 16]);
        let w4 = push(2056, &[0x77; 8]); // overlaps w2 tail, later scratch_off wins

        let mut writes = vec![w0, w1, w2, w3, w4];
        let mut blocks = Vec::new();
        // Force split between block 0 (0..1056) and block 1 (2048..2096) via skip range.
        let skip = vec![(heap_start + 1500, heap_start + 1600)];
        coalesce_spans_into(&mut writes, heap_start, &skip, COALESCE_GAP, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);

        // Snapshot gaps while "lock is held".
        let mut gap_scratch = Vec::new();
        snapshot_blocks_gaps(&blocks, &writes, &mut gap_scratch, |at, dst| {
            dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
        });

        // Simulate concurrent title thread mutating title memory AFTER lock release.
        title_mem.fill(0xEE);

        // Materialize unlocked into staging buffers and verify byte-exact isolation.
        let mut gap_cursor = 0usize;
        let mut block_buf = Vec::new();
        let mut out0 = vec![0u8; (blocks[0].end - blocks[0].start) as usize];
        let mut out1 = vec![0u8; (blocks[1].end - blocks[1].start) as usize];
        let outs = [&mut out0, &mut out1];
        for (block, out) in blocks.iter().zip(outs.into_iter()) {
            let group = &mut writes[block.first..block.first + block.count];
            unsafe {
                materialize_block_from_gaps(
                    block,
                    group,
                    &scratch,
                    &gap_scratch,
                    &mut gap_cursor,
                    &mut block_buf,
                    out.as_mut_ptr(),
                );
            }
        }
        assert_eq!(gap_cursor, gap_scratch.len());

        assert_eq!(&out0[0..16], &[0x11; 16]);
        assert_eq!(&out0[16..1040], &[0x33; 1024]);
        assert_eq!(&out0[1040..1056], &[0x22; 16]);

        assert_eq!(&out1[0..8], &[0x44; 8]);
        assert_eq!(&out1[8..16], &[0x77; 8]);
        assert_eq!(&out1[16..32], &[0x66; 16]);
        assert_eq!(&out1[32..48], &[0x55; 16]);
    }

    #[test]
    fn early_sent_blocks_late_gap_bridging_until_tail_clears_it() {
        let heap_start = 0xB000_0000usize;
        let cards_own = vec![(heap_start + 0x10_0000, heap_start + 0x10_0100)];
        // Early kick drained `[128, 144)` onto `copy_queue` and emptied `queued`.
        let early_sent: Vec<(u64, u64)> = vec![(128, 16)];
        let mut skip_buf = Vec::new();
        merge_skip_ranges(&cards_own, heap_start, early_sent.iter().copied(), &mut skip_buf);

        // Late writes `[112, 128)` and `[144, 160)` straddle early-sent `[128, 144)` -> MUST NOT bridge,
        // while disjoint writes `[8192, 8208)` and `[8280, 8296)` (gap 72 B <= 4096 B) DO bridge.
        let mut late = vec![
            SmallWrite { at: 112, scratch_off: 0, len: 16 },
            SmallWrite { at: 144, scratch_off: 16, len: 16 },
            SmallWrite { at: 8192, scratch_off: 32, len: 16 },
            SmallWrite { at: 8280, scratch_off: 48, len: 16 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(
            &mut late,
            heap_start,
            &skip_buf,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 3, "early_sent [128, 144) must prevent bridging [112, 128) + [144, 160)");
        assert_eq!((blocks[0].start, blocks[0].end), (112, 128));
        assert_eq!((blocks[1].start, blocks[1].end), (144, 160));
        assert_eq!((blocks[2].start, blocks[2].end), (8192, 8296));

        // Once the tail drain clears `early_sent`, the same writes coalesce normally.
        let mut after_tail = vec![
            SmallWrite { at: 112, scratch_off: 0, len: 16 },
            SmallWrite { at: 144, scratch_off: 16, len: 16 },
        ];
        coalesce_spans_into(
            &mut after_tail,
            heap_start,
            &cards_own,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].start, blocks[0].end), (112, 160));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_feeds_upload_memory_is_the_cards_only_under_wine() {
        let heap = feed().staging.heap();
        assert!(!heap.card_mapped(false), "on Windows title threads write the PC's memory");
        assert!(heap.card_mapped(true), "under Wine the arenas stay in the card's memory");
    }

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn queued_copies_go_early_from_the_threshold_on_and_not_before() {
        // Small batches wait for the next submission; a frame's 22-25 MB
        // goes in many early sends.
        assert!(!early_due(0));
        assert!(!early_due(EARLY_BYTES - 1));
        assert!(early_due(EARLY_BYTES));
        assert!(EARLY_BYTES >= 64 << 10 && EARLY_BYTES <= 4 << 20);
        assert!(25_000_000 / EARLY_BYTES >= 8);
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    fn unlocked_slab_and_inflight_concurrent_copies_preserve_sequence_and_wait_cleanly() {
        use std::sync::Barrier;

        // Exercises the exact `ScratchSlab` + `InFlight` + `coalesce_spans_into` +
        // `materialize_block_from_gaps` protocol with concurrent unlocked writers
        // and a drainer that swaps out the slab / in-flight group and waits unlocked.
        struct MockState {
            slab: Option<Arc<ScratchSlab>>,
            used: usize,
            pending: Vec<SmallWrite>,
            large_group: Option<Arc<InFlight>>,
            large_slots: Vec<(u64, Vec<u8>)>,
        }

        const WRITERS: usize = 4;
        const ITERS: usize = 64;
        const WRITE_LEN: usize = 64;
        const OVERLAP_AT: u64 = 0x400;

        let state = Arc::new(Mutex::new(MockState {
            slab: Some(ScratchSlab::new(SCRATCH_CAP)),
            used: 0,
            pending: Vec::new(),
            large_group: Some(Arc::new(InFlight::new())),
            large_slots: Vec::new(),
        }));
        let barrier = Arc::new(Barrier::new(WRITERS + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let last_seq_written = Arc::new(AtomicUsize::new(0));

        // 1) Concurrent unlocked small writes into a shared `ScratchSlab` +
        //    overlapping sequence-ordered writes + concurrent unlocked drainer.
        let mut handles = Vec::new();
        for tid in 0..WRITERS {
            let st = Arc::clone(&state);
            let bar = Arc::clone(&barrier);
            let last_seq = Arc::clone(&last_seq_written);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                for iter in 0..ITERS {
                    // Unique per-writer non-overlapping range + shared overlapping range.
                    let unique_at = ((tid * ITERS + iter) as u64) * (WRITE_LEN as u64) + 0x1000;
                    let payload = [((tid * 31 + iter * 7 + 1) & 0xFF) as u8; WRITE_LEN];
                    let (slab, off, seq_tag) = {
                        let mut g = st.lock().unwrap();
                        let slab = Arc::clone(g.slab.get_or_insert_with(|| ScratchSlab::new(SCRATCH_CAP)));
                        if g.used + WRITE_LEN * 2 > slab.cap {
                            drop(g);
                            std::thread::yield_now();
                            continue;
                        }
                        let off = g.used;
                        g.used += WRITE_LEN * 2;
                        g.pending.push(SmallWrite { at: unique_at, scratch_off: off as u32, len: WRITE_LEN as u32 });
                        let seq_tag = ((off / WRITE_LEN) as u8).wrapping_add(1);
                        g.pending.push(SmallWrite {
                            at: OVERLAP_AT,
                            scratch_off: (off + WRITE_LEN) as u32,
                            len: WRITE_LEN as u32,
                        });
                        last_seq.store(seq_tag as usize, Ordering::Release);
                        slab.in_flight.begin();
                        (slab, off, seq_tag)
                    };
                    // Unlocked copy into reserved disjoint slab slices.
                    let overlap_payload = [seq_tag; WRITE_LEN];
                    unsafe {
                        std::ptr::copy_nonoverlapping(payload.as_ptr(), slab.ptr.add(off), WRITE_LEN);
                        std::ptr::copy_nonoverlapping(overlap_payload.as_ptr(), slab.ptr.add(off + WRITE_LEN), WRITE_LEN);
                    }
                    slab.in_flight.end();

                    // Also exercise large-copy `InFlightGuard` generation swap.
                    let (guard, expected_byte) = {
                        let mut g = st.lock().unwrap();
                        let grp = Arc::clone(g.large_group.get_or_insert_with(|| Arc::new(InFlight::new())));
                        let guard = InFlightGuard::new(grp);
                        let b = ((tid * 13 + iter) & 0xFF) as u8;
                        g.large_slots.push((unique_at, vec![b; 128]));
                        (guard, b)
                    };
                    std::hint::black_box(expected_byte);
                    drop(guard);
                }
            }));
        }

        // Drainer thread repeatedly detaches slabs and large groups, waits
        // unlocked, and verifies materialized bytes are never torn/uninitialized.
        let drainer_st = Arc::clone(&state);
        let drainer_bar = Arc::clone(&barrier);
        let drainer_stop = Arc::clone(&stop);
        let drainer = std::thread::spawn(move || {
            drainer_bar.wait();
            let mut drained_blocks = 0usize;
            let mut drained_large = 0usize;
            let mut blocks = Vec::new();
            let mut gap_scratch = Vec::new();
            let mut block_buf = Vec::new();
            let mut recycled_slab: Option<Arc<ScratchSlab>> = Some(ScratchSlab::new(SCRATCH_CAP));
            loop {
                let (slab, used, mut writes, large_wait, large_count) = {
                    let mut g = drainer_st.lock().unwrap();
                    let writes = std::mem::take(&mut g.pending);
                    let (slab, used) = if !writes.is_empty() {
                        (
                            std::mem::replace(&mut g.slab, recycled_slab.take()),
                            std::mem::replace(&mut g.used, 0),
                        )
                    } else {
                        (None, 0)
                    };
                    let large = std::mem::take(&mut g.large_slots);
                    let large_wait = if g.large_group.as_ref().is_some_and(|grp| grp.active()) {
                        g.large_group.replace(Arc::new(InFlight::new()))
                    } else {
                        None
                    };
                    (slab, used, writes, large_wait, large.len())
                };
                if let Some(slab) = slab {
                    slab.in_flight.wait_zero();
                    let scratch_slice = unsafe { slab.as_slice(used) };
                    coalesce_spans_into(&mut writes, 0, &[], 0, MAX_SPAN_BYTES, 0, &mut blocks);
                    snapshot_blocks_gaps(&blocks, &writes, &mut gap_scratch, |_, dst| dst.fill(0));
                    let mut gap_cursor = 0;
                    for block in &blocks {
                        let len = (block.end - block.start) as usize;
                        let mut out = vec![0xAAu8; len];
                        let group = &mut writes[block.first..block.first + block.count];
                        // For overlapping writes on `OVERLAP_AT`, the chronologically
                        // latest `scratch_off` must win cleanly.
                        let expected_overlap = if block.start == OVERLAP_AT && block.end == OVERLAP_AT + WRITE_LEN as u64 {
                            let latest = group.iter().max_by_key(|w| w.scratch_off).unwrap();
                            Some(((latest.scratch_off as usize / WRITE_LEN - 1) as u8).wrapping_add(1))
                        } else {
                            None
                        };
                        unsafe {
                            materialize_block_from_gaps(
                                block,
                                group,
                                scratch_slice,
                                &gap_scratch,
                                &mut gap_cursor,
                                &mut block_buf,
                                out.as_mut_ptr(),
                            );
                        }
                        if let Some(exp) = expected_overlap {
                            assert!(out.iter().all(|&b| b == exp), "overlapping write did not pick latest sequence");
                        } else {
                            // Every 64-byte slice must be uniform (no partial/torn copy).
                            for chunk in out.chunks_exact(WRITE_LEN) {
                                assert!(chunk.iter().all(|&b| b == chunk[0]), "torn unlocked slab copy observed");
                            }
                        }
                        drained_blocks += 1;
                    }
                    recycled_slab = Some(slab);
                }
                if let Some(grp) = large_wait {
                    grp.wait_zero();
                    assert!(!grp.active());
                }
                drained_large += large_count;
                if drainer_stop.load(Ordering::Acquire) {
                    let g = drainer_st.lock().unwrap();
                    if g.pending.is_empty() && g.large_slots.is_empty() {
                        break;
                    }
                } else {
                    std::thread::yield_now();
                }
            }
            (drained_blocks, drained_large)
        });

        for h in handles {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        let (drained_blocks, drained_large) = drainer.join().unwrap();
        assert!(drained_blocks > 0);
        assert!(drained_large > 0);
    }

    #[test]
    fn written_batch_bounds_and_pending_copies_execute_all_ranges() {
        // 1. Lock-free range pre-check handles empty, zero-len, unknown range, and mixed bounds.
        assert!(!any_range_in_bounds(&[], 0x1000, 0x2000));
        assert!(!any_range_in_bounds(&[(0x1500, 0), (0x1800, 0)], 0x1000, 0x2000));
        assert!(any_range_in_bounds(&[(0x1500, 64)], 0, 0));
        assert!(!any_range_in_bounds(&[(0x0800, 0x800), (0x2000, 0x100)], 0x1000, 0x2000));
        assert!(any_range_in_bounds(&[(0x0800, 0x800), (0x1F00, 0x200)], 0x1000, 0x2000));
        assert!(try_written_batch(&[], Event::InstanceLists));

        // 2. Reserving more than OUTSIDE_INLINE copies in a single PendingCopies
        //    batch spills cleanly, holds only ONE SlabGuard / Arc ref per unique
        //    ScratchSlab (no per-range Arc/SeqCst RMWs), and executes every
        //    unlocked copy to completion before releasing slab.in_flight.
        let count = OUTSIDE_INLINE + 4;
        let src: Vec<u8> = (0..count * 32).map(|i| (i & 0xFF) as u8).collect();
        let slab = ScratchSlab::new(count * 32);
        let slab2 = ScratchSlab::new(64);
        let src2 = [0xABu8; 64];
        let mut copies = PendingCopies::new();
        for i in 0..count {
            let off = i * 32;
            // SAFETY: `off..off + 32` is within `slab.cap`.
            let dst = unsafe { slab.ptr.add(off) };
            copies.push_small(
                DeferredSmall { from: src.as_ptr() as usize + off, dst, len: 32 },
                &slab,
            );
        }
        assert_eq!(slab.in_flight.count.load(Ordering::Acquire), 1, "batched small writes must take in_flight once per slab");
        assert_eq!(Arc::strong_count(&slab), 2, "PendingCopies must hold one Arc<ScratchSlab> per unique slab");
        assert_eq!(copies.inline_small_len, OUTSIDE_INLINE);
        assert_eq!(copies.spilled_small.len(), 4);

        // A second distinct slab pushed into the same batch gets its own single deduplicated guard.
        for i in 0..2 {
            let off = i * 32;
            let dst = unsafe { slab2.ptr.add(off) };
            copies.push_small(
                DeferredSmall { from: src2.as_ptr() as usize + off, dst, len: 32 },
                &slab2,
            );
        }
        assert_eq!(slab2.in_flight.count.load(Ordering::Acquire), 1);
        assert_eq!(Arc::strong_count(&slab2), 2);
        assert_eq!(copies.extra_small_slabs.len(), 1);

        copies.execute_all();
        assert!(!slab.in_flight.active());
        assert!(!slab2.in_flight.active());
        assert_eq!(Arc::strong_count(&slab), 1);
        assert_eq!(Arc::strong_count(&slab2), 1);
        // SAFETY: all in-flight copies completed and we own both slabs exclusively.
        let copied = unsafe { slab.as_slice(count * 32) };
        assert_eq!(copied, src.as_slice());
        let copied2 = unsafe { slab2.as_slice(64) };
        assert_eq!(copied2, src2.as_slice());
    }

    #[test]
    fn deferred_flush_materializes_gaps_and_overlaps_unlocked() {
        let slab = ScratchSlab::new(256);
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 16 },
            SmallWrite { at: 8, scratch_off: 16, len: 16 },
            SmallWrite { at: 64, scratch_off: 32, len: 16 },
        ];
        // SAFETY: exclusive ownership of `slab` in test.
        unsafe {
            let s = slab.as_mut_slice(48);
            s[0..16].fill(0x11);
            s[16..32].fill(0x22);
            s[32..48].fill(0x33);
        }
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, 0, &[], COALESCE_GAP, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].start, blocks[0].end), (0, 80));

        let mut gap_scratch = Vec::new();
        snapshot_blocks_gaps(&blocks, &writes, &mut gap_scratch, |_at, dst| dst.fill(0x77));
        assert_eq!(gap_scratch.len(), 40); // [24..64)

        let mut out = vec![0u8; 80];
        let flush = DeferredFlush {
            writes,
            slab: Some(slab),
            scratch_used: 48,
            blocks,
            gap_scratch,
            dst_ptrs: vec![out.as_mut_ptr()],
            block_buf: Vec::new(),
            keep_buffers: Vec::new(),
        };
        flush.execute();

        assert_eq!(&out[0..8], &[0x11; 8]);
        assert_eq!(&out[8..24], &[0x22; 16]);
        assert_eq!(&out[24..64], &[0x77; 40]);
        assert_eq!(&out[64..80], &[0x33; 16]);

        // Undersized synthetic test slab must never be retained in `DRAIN_POOL`.
        let pool = DRAIN_POOL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(pool.iter().all(|s| s.slab.as_ref().is_none_or(|sl| sl.cap == SCRATCH_CAP)));
    }

    #[test]
    fn coalesced_block_has_gap_skips_gap_scans_and_matches_full_materialization() {
        let mut scratch = Vec::new();
        scratch.extend_from_slice(&[0x11; 32]);
        scratch.extend_from_slice(&[0x22; 32]);
        scratch.extend_from_slice(&[0x33; 16]);
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 32 },
            SmallWrite { at: 32, scratch_off: 32, len: 32 }, // touching -> no gap
            SmallWrite { at: 128, scratch_off: 64, len: 16 }, // 64 B gap -> bridged
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, 0, &[], 0, MAX_SPAN_BYTES, 0, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert!(!blocks[0].has_gap);
        assert!(!blocks[1].has_gap);
        // Zero-gap blocks must not invoke `read_gap` at all.
        let mut gap_scratch = Vec::new();
        snapshot_blocks_gaps(&blocks, &writes, &mut gap_scratch, |_, _| {
            panic!("zero-gap block must skip read_gap");
        });
        assert!(gap_scratch.is_empty());

        let mut out = vec![0u8; 64];
        let mut gap_cursor = 0usize;
        let mut block_buf = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        unsafe {
            materialize_block_from_gaps(
                &blocks[0],
                group,
                &scratch,
                &gap_scratch,
                &mut gap_cursor,
                &mut block_buf,
                out.as_mut_ptr(),
            );
        }
        assert_eq!(&out[0..32], &[0x11; 32]);
        assert_eq!(&out[32..64], &[0x22; 32]);

        // Now allow gap bridging -> single block with `has_gap == true`.
        let mut gapped = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 32 },
            SmallWrite { at: 128, scratch_off: 64, len: 16 },
        ];
        coalesce_spans_into(&mut gapped, 0, &[], COALESCE_GAP, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].has_gap);
        let mut gap_calls = 0usize;
        snapshot_blocks_gaps(&blocks, &gapped, &mut gap_scratch, |_at, dst| {
            gap_calls += 1;
            dst.fill(0x55);
        });
        assert_eq!(gap_calls, 1);
        assert_eq!(gap_scratch.len(), 96);
    }

    #[test]
    fn detached_send_is_send_and_cross_thread_materialize_waits_and_recycles() {
        fn assert_send<T: Send>() {}
        assert_send::<DetachedSend>();
        assert_eq!(size_of::<SmallWrite>(), 16);
        assert_eq!(size_of::<CoalescedBlock>(), 40);

        // Verify empty `detach_for_send` returns `None` cleanly without panicking.
        // (Does not mutate any live feed when uninitialized.)
        assert!(detach_for_send(1).is_none());

        // Stress cross-thread `DrainScratch` pool recycling + `DetachedSend::materialize`
        // waiting on `wait_large` and returning empty cleanly when no card_buffer is attached.
        let large_group = Arc::new(InFlight::new());
        let large_guard = InFlightGuard::new(Arc::clone(&large_group));
        let done = Arc::new(AtomicBool::new(false));
        let done_worker = Arc::clone(&done);
        let detached = DetachedSend {
            detached: None,
            detached_direct: Vec::new(),
            out_queued: Vec::new(),
            card_buffer: None,
            wait_large: Some(Arc::clone(&large_group)),
            block_buf: Vec::with_capacity(4096),
        };
        let worker = std::thread::spawn(move || {
            let res = detached.materialize();
            assert!(res.is_none());
            done_worker.store(true, Ordering::Release);
        });
        // Give worker time to block on `wait_large.wait_zero()`.
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert!(!done.load(Ordering::Acquire), "materialize must wait for wait_large before returning");
        drop(large_guard);
        worker.join().unwrap();
        assert!(done.load(Ordering::Acquire));

        // Verify `DRAIN_POOL` bounds capacity to `DRAIN_POOL_CAP`.
        for _ in 0..8 {
            return_drain_scratch(DrainScratch::default());
        }
        assert!(DRAIN_POOL.lock().unwrap().len() <= DRAIN_POOL_CAP);

        // Verify `return_drain_scratch` preserves a warm `SCRATCH_CAP` slab
        // when the pool is full of slab-less `DrainScratch` entries, and
        // `take_recycled_slab` retrieves it without reallocating.
        let warm = ScratchSlab::new(SCRATCH_CAP);
        let warm_ptr = Arc::as_ptr(&warm);
        return_drain_scratch(DrainScratch { slab: Some(warm), ..DrainScratch::default() });
        let popped = take_recycled_slab().expect("warm slab must be preserved in full DRAIN_POOL");
        assert_eq!(Arc::as_ptr(&popped), warm_ptr);
        return_recycled_slab(popped);
        assert!(take_recycled_slab().is_some());

        // Verify `PooledPendingCopies` pre-reserves spill capacity and recycles across scopes.
        {
            let mut pooled = PooledPendingCopies::take(OUTSIDE_INLINE + 64);
            assert!(pooled.get_mut().spilled_small.capacity() >= 64);
        }
        {
            let mut pooled = PooledPendingCopies::take(1);
            assert!(pooled.get_mut().spilled_small.capacity() >= 64);
        }
    }

    #[test]
    fn pending_transient_coalesces_respects_overlap_guard_and_retains_oom_tail() {
        // 1. Cheap in-place coalescing on push (adjacent, overlapping, reverse-adjacent)
        //    followed by global sort/merge collapsing out-of-order "begin before it" spikes.
        let mut pending = Vec::new();
        push_pending_transient(&mut pending, 0x20_0000, 0x21_0000);
        push_pending_transient(&mut pending, 0x21_0000, 0x22_0000); // adjacent right
        push_pending_transient(&mut pending, 0x1F_0000, 0x20_0000); // adjacent left
        push_pending_transient(&mut pending, 0x21_8000, 0x23_0000); // overlap right
        assert_eq!(pending, vec![(0x1F_0000, 0x23_0000)]);

        // Disjoint earlier spike + overlapping bridge + empty range ignored.
        push_pending_transient(&mut pending, 0x10_0000, 0x10_0000); // empty ignored
        push_pending_transient(&mut pending, 0x10_0000, 0x12_0000);
        push_pending_transient(&mut pending, 0x11_0000, 0x14_0000); // merges into [0x10, 0x14)
        push_pending_transient(&mut pending, 0x30_0000, 0x32_0000);
        push_pending_transient(&mut pending, 0x13_0000, 0x20_0000); // bridges [0x10, 0x14) and [0x1F, 0x23)!
        coalesce_transient_ranges(&mut pending, 0x10_0000); // max_chunk = 1 MiB (0x10_0000)
        assert_eq!(
            pending,
            vec![
                (0x10_0000, 0x20_0000),
                (0x20_0000, 0x23_0000),
                (0x30_0000, 0x32_0000),
            ]
        );

        // 2. O(1) non-transient overlap guard rail against `transient_pool`.
        let pool = Some((0x10_0000, 0x40_0000));
        assert!(!transient_overlaps_range(None, 0x10_0000, 0x20_0000));
        assert!(!transient_overlaps_range(pool, 0x08_0000, 0x10_0000)); // touching left edge: disjoint
        assert!(!transient_overlaps_range(pool, 0x40_0000, 0x50_0000)); // touching right edge: disjoint
        assert!(transient_overlaps_range(pool, 0x0F_FFFF, 0x10_0001)); // crosses left edge
        assert!(transient_overlaps_range(pool, 0x20_0000, 0x20_1000)); // strictly inside
        assert!(transient_overlaps_range(pool, 0x3F_FFFF, 0x41_0000)); // crosses right edge

        // 3. Staging OOM partial-tail retention: cut succeeds for first 2 chunks, fails on 3rd;
        //    the 3rd chunk stays in `pending` in exact order and drains cleanly on retry.
        let mut budget = 2usize;
        let mut cut_idx = 0usize;
        let (first_cut, err) = transient_drain_with(&mut pending, 0x10_0000, |s, e| {
            if budget == 0 {
                return Err("oom");
            }
            budget -= 1;
            cut_idx += 1;
            Ok((cut_idx, e - s))
        });
        assert_eq!(err, Some("oom"));
        assert_eq!(
            first_cut,
            vec![
                (0x10_0000, 0x20_0000, (1, 0x10_0000)),
                (0x20_0000, 0x23_0000, (2, 0x03_0000)),
            ]
        );
        assert_eq!(pending, vec![(0x30_0000, 0x32_0000)], "un-cut tail must be retained");

        // Retry after staging memory becomes available drains the remaining tail completely.
        let (retry_cut, retry_err) = transient_drain_with(&mut pending, 0x10_0000, |s, e| Ok::<_, ()>((99, e - s)));
        assert_eq!(retry_err, None);
        assert_eq!(retry_cut, vec![(0x30_0000, 0x32_0000, (99, 0x02_0000))]);
        assert!(pending.is_empty());

        // 4. Empty / invalid inputs to `written_transient_batch` are harmless no-ops returning true.
        assert!(written_transient_batch(&[], 0x10_0000, 0x20_0000));
        assert!(written_transient_batch(&[(0x10_0000, 0x11_0000)], 0x20_0000, 0x10_0000));

        // 5. OOM capture snapshots live bytes into host RAM so later source overwrites cannot corrupt retry.
        let mut fake_heap = vec![0xAAu8; 4096];
        fake_heap[512..1024].fill(0x5A);
        let heap_base = fake_heap.as_ptr() as usize;
        let mut f = Feed {
            heap: None,
            queued: Vec::new(),
            pending_small: Vec::new(),
            pending_min_at: u64::MAX,
            pending_max_end: 0,
            pending_transient: vec![(heap_base + 512, heap_base + 1024)],
            pending_transient_captured: Vec::new(),
            transient_pool: Some((heap_base, heap_base + 4096)),
            coalesced_blocks: Vec::new(),
            scratch_slab: None,
            scratch_used: 0,
            in_flight_large: None,
            block_buf: Vec::new(),
            staging: Staging::new("test", RingHeap::CardMappedOnWine, uploads_made),
            cards_own: Vec::new(),
            cards_own_min: usize::MAX,
            cards_own_max: 0,
            skip_buf: Vec::new(),
            early_sent: Vec::new(),
            forbid_gap_until_drained: false,
            #[cfg(feature = "diagnostics")]
            regions: Vec::new(),
            #[cfg(feature = "diagnostics")]
            model: None,
            #[cfg(feature = "diagnostics")]
            follow: Follow::new(),
        };
        f.capture_pending_transient(heap_base);
        assert!(f.pending_transient.is_empty());
        assert_eq!(f.pending_transient_captured.len(), 1);
        // Simulate title reusing/overwriting the transient page after submission fence completes.
        fake_heap[512..1024].fill(0xCC);
        assert_eq!(f.pending_transient_captured[0].at, 512);
        assert!(f.pending_transient_captured[0].bytes.iter().all(|&b| b == 0x5A));
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }
}
