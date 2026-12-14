//! The title's statements that a range of its graphics heap is written,
//! heard for the heap as a card buffer (`larp_gpu::heapfeed`):
//! each detour turns its function's
//! arguments into byte ranges of title memory and tells the feed. The table
//! for the build is `larp_game::hooks::HeapEvents`. What the feed does
//! with a range is its own.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use larp_game::hooks::{Function, HeapEvents, ViewItems};
use larp_hle::heapfeed::{self, Event};

/// The build's table and the image's base, set before the first detour is
/// placed.
static TABLE: OnceLock<(HeapEvents, usize)> = OnceLock::new();

/// The functions as they were, one per hook, by the indices below.
static ORIGINALS: [AtomicUsize; 20] = [const { AtomicUsize::new(0) }; 20];
const WRITEBACK: usize = 0;
const FLIP: usize = 1;
const ENQUEUE_LISTS: usize = 2;
const ENQUEUE_BATCH: usize = 3;
const KICK: usize = 4;
const KICK_ASYNC: usize = 5;
const END_PHASE_SUBMIT: usize = 6;
const MATERIAL_CREATE: usize = 7;
const MATERIAL_SET_PARAM: usize = 8;
const MATERIAL_SET_TEXTURE: usize = 9;
const MATERIAL_REBUILD_TEXTURES: usize = 10;
const MATERIAL_BIND: usize = 11;
const RECORD_REBUILD: usize = 12;
const DRAWPACKET_BUILD: usize = 13;
const DISCARD_BATCH: usize = 14;
const VIEW_FINISH: usize = 15;
const MATERIAL_COPY_PARAM: usize = 16;
const DRAWPACKET_CHUNK_A: usize = 17;
const DRAWPACKET_CHUNK_B: usize = 18;
#[cfg(feature = "diagnostics")]
const HIT_RECORD: usize = 19;

/// # Safety
/// Slot `row` of [`ORIGINALS`] holds the function as it was, of type `F`
/// (stored by the detour before the hook could be reached).
unsafe fn original<F: Copy>(row: usize) -> F {
    let at = ORIGINALS[row].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// A field of a title structure.
///
/// # Safety
/// `address` is readable for a `T`.
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_unaligned() }
}

/// A title global, which other threads may store meanwhile (a single
/// aligned load).
///
/// # Safety
/// `address` is a global of the title's image, aligned for a `T`.
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_volatile() }
}

/// What the detours saw that the reading of the title's code says does not
/// happen, since the start, by the indices below: a walk of a page chain longer than the
/// pool has pages (stopped there); a page or a kept cursor outside the
/// transient pool or its page (not marked); a page's mark below its
/// cursor, so of an earlier lifetime of the page (ignored); the bytes by
/// which a context's cursor at the nested enqueue of a kick and of an end
/// of phase stood below its cursor at the outer entry less the trim; the
/// transient bytes allocated inside an async kick. And how often a
/// material's bind ended while a setter of material instances ran on
/// another thread, and of those how often the setter was of the bound
/// material, so that the bind waited for it ([`setters_done`]).
static SEEN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const WALK_STOPPED: usize = 0;
const OUTSIDE: usize = 1;
const STALE_MARK: usize = 2;
const KICK_BELOW_TRIM: usize = 3;
const END_PHASE_BELOW_TRIM: usize = 4;
const ASYNC_KICK_ALLOCATED: usize = 5;
const BIND_WHILE_SETTING: usize = 6;
const BIND_WAITED: usize = 7;

fn seen(what: usize, n: u64) {
    SEEN[what].fetch_add(n, Ordering::Relaxed);
}

/// The flips between two lines of [`SEEN`].
const FLIPS_PER_LINE: u64 = 300;
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A walk's bound where the title gives none (the entries of a batch, and
/// the pages before the pool is known): a guard against a wrong offset on a
/// title thread, far above what a batch holds.
const WALK_GUARD: usize = 1 << 16;

/// The transient pool as `transient_pool_init` made it, and per page the
/// Sentinel low-32-bit offset indicating a page has no mark yet in its current
/// lifetime (so its full `[memory, memory + page)` range is still unsent).
const MARK_UNSET: u32 = u32::MAX;

#[inline]
fn pack_mark(epoch: u32, off: u32) -> u64 {
    (u64::from(epoch) << 32) | u64::from(off)
}

#[inline]
fn unpack_mark(raw: u64) -> (u32, u32) {
    ((raw >> 32) as u32, raw as u32)
}

/// The transient pool, and one atomic `(generation: u32, offset: u32)` word per
/// page: `offset == MARK_UNSET` means no mark yet in this lifetime, `0` means
/// fully uploaded (`mark == memory`), and `1..=page` is `cursor - memory`.
/// `generation` increments atomically on every release or discard so a stale
/// `LAST_KEPT` entry from a previous page lifetime can never ABA-match a later
/// lifetime of the same page.
struct Pool {
    base: usize,
    /// Exclusive upper bound (`base + pool_size`) of the title's `TRANSIENT_POOL`.
    end: usize,
    page: usize,
    /// `Some(page.trailing_zeros())` when `page` is a power of two (the common
    /// 64 KiB pool), replacing two 64-bit integer divisions in [`Pool::mark`]
    /// with a bitmask and shift.
    page_shift: Option<u32>,
    marks: Box<[AtomicU64]>,
}

impl Pool {
    #[cfg(test)]
    fn new(base: usize, page: usize, count: usize) -> Self {
        Self::with_size(base, page.saturating_mul(count), page, count)
    }

    fn with_size(base: usize, pool_size: usize, page: usize, count: usize) -> Self {
        let marks = (0..count).map(|_| AtomicU64::new(pack_mark(0, MARK_UNSET))).collect();
        let page_shift = page.is_power_of_two().then(|| page.trailing_zeros());
        let size = if pool_size != 0 { pool_size } else { page.saturating_mul(count) };
        let end = base.saturating_add(size);
        Self { base, end, page, page_shift, marks }
    }

    /// Exact `[pool_lo, pool_hi)` byte bounds of `TRANSIENT_POOL`.
    #[inline]
    fn bounds(&self) -> (usize, usize) {
        (self.base, self.end)
    }

    /// The packed `(generation, offset)` word of the page at `memory`, if it is
    /// a page of the pool.
    #[inline]
    fn mark(&self, memory: usize) -> Option<&AtomicU64> {
        let offset = memory.wrapping_sub(self.base);
        let idx = if let Some(shift) = self.page_shift {
            if offset & (self.page - 1) != 0 {
                return None;
            }
            offset >> shift
        } else {
            if offset % self.page != 0 {
                return None;
            }
            offset / self.page
        };
        self.marks.get(idx)
    }

    /// Sets the page's cursor offset to `off` within the current generation,
    /// returning `(generation, previous_offset)`. Avoids an atomic write when
    /// the stored offset already equals `off`.
    fn swap_offset(&self, memory: usize, off: u32) -> Option<(u32, u32)> {
        let slot = self.mark(memory)?;
        let cur = slot.load(Ordering::Acquire);
        let (epoch, prev_off) = unpack_mark(cur);
        if prev_off == off {
            return Some((epoch, prev_off));
        }
        let prev = slot
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |raw| {
                let (epoch, _) = unpack_mark(raw);
                Some(pack_mark(epoch, off))
            })
            .expect("update closure always returns Some");
        Some(unpack_mark(prev))
    }

    /// Resets the page's offset to `MARK_UNSET` and advances its lifetime
    /// generation atomically, returning the previous offset.
    fn release_reset(&self, memory: usize) -> Option<u32> {
        let slot = self.mark(memory)?;
        let prev = slot
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |raw| {
                let (epoch, _) = unpack_mark(raw);
                Some(pack_mark(epoch.wrapping_add(1), MARK_UNSET))
            })
            .expect("update closure always returns Some");
        Some(unpack_mark(prev).1)
    }
}

#[cfg(test)]
mod tests {
    use super::{MARK_UNSET, Ordering, Pool, unpack_mark};

    fn test_pool(base: usize, page: usize, count: usize) -> Pool {
        Pool::new(base, page, count)
    }

    #[test]
    fn mark_selects_only_aligned_pages_inside_the_pool() {
        let pool = test_pool(0x1000, 0x100, 2);

        pool.swap_offset(0x1000, 0x10).unwrap();
        pool.swap_offset(0x1100, 0x20).unwrap();
        assert_eq!(unpack_mark(pool.marks[0].load(Ordering::Relaxed)), (0, 0x10));
        assert_eq!(unpack_mark(pool.marks[1].load(Ordering::Relaxed)), (0, 0x20));

        for address in [0x0f00, 0x0fff, 0x1001, 0x11ff, 0x1200] {
            assert!(pool.mark(address).is_none(), "{address:#x}");
        }
    }

    #[test]
    fn coalesce_exact_adjacent_merges_overlaps_without_gap_bridging_or_exceeding_64k() {
        use super::coalesce_exact_adjacent;

        // Adjacent, overlapping, duplicate, zero-len, and 1-byte-gap ranges.
        let mut r = vec![
            (0x2000, 64),
            (0x1000, 128),
            (0x1080, 64),      // directly adjacent to 0x1000..0x1080
            (0x1040, 32),      // fully contained
            (0x10C1, 16),      // 1-byte gap after 0x10C0: must NOT merge
            (0x3000, 0),       // zero-len dropped
            (0x1FF0, 32),      // overlaps 0x2000..0x2040 -> 0x1FF0..0x2040 (80B)
        ];
        coalesce_exact_adjacent(&mut r);
        assert_eq!(r, vec![(0x1000, 192), (0x10C1, 16), (0x1FF0, 80)]);

        // Cap merged spans at 64 KiB while trimming overlapping prefixes.
        let mut big = vec![
            (0x10_0000, 60 * 1024),
            (0x10_0000 + 58 * 1024, 10 * 1024), // overlaps by 2 KiB, extends 8 KiB past 60 KiB (> 64 KiB)
        ];
        coalesce_exact_adjacent(&mut big);
        assert_eq!(big, vec![(0x10_0000, 60 * 1024), (0x10_0000 + 60 * 1024, 8 * 1024)]);
    }

    #[test]
    fn transient_retired_marks_page_so_release_skips_duplicate_upload() {
        use super::{Event, release_page_with, retire_left_page_with, retire_page_with};

        let pool = test_pool(0x10_0000, 0x1_0000, 2);
        let mut sent = Vec::new();

        // Page 0: whole page retired at enqueue -> sent once, mark lowered to offset 0.
        retire_page_with(Some(&pool), 0x10_0000, 0x1_0000, |a, l, e| {
            sent.push((a, l, e));
            true
        });
        assert_eq!(sent, vec![(0x10_0000, 0x1_0000, Event::TransientRetired)]);
        assert_eq!(unpack_mark(pool.mark(0x10_0000).unwrap().load(Ordering::Acquire)), (0, 0));

        // Second retire on the same page sends nothing.
        retire_page_with(Some(&pool), 0x10_0000, 0x1_0000, |a, l, e| {
            sent.push((a, l, e));
            true
        });
        assert_eq!(sent.len(), 1);

        // Subsequent release sees offset 0 -> skips duplicate upload and advances gen + resets UNSET.
        release_page_with(Some(&pool), 0x10_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(sent.len(), 1);
        assert_eq!(unpack_mark(pool.mark(0x10_0000).unwrap().load(Ordering::Acquire)), (1, MARK_UNSET));

        // Next lifetime of page 0 uploads normally on release because mark was reset to UNSET.
        release_page_with(Some(&pool), 0x10_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(
            sent,
            vec![
                (0x10_0000, 0x1_0000, Event::TransientRetired),
                (0x10_0000, 0x1_0000, Event::TransientRelease),
            ]
        );

        // Page 1: previously kicked down to cursor 0x11_4000, then retired via `held.left`.
        sent.clear();
        let (epoch, _) = pool.swap_offset(0x11_0000, 0x4000).unwrap();
        retire_left_page_with(Some(&pool), 0x11_0000, 0x11_4000, epoch, |a, l, e| {
            sent.push((a, l, e));
            true
        });
        assert_eq!(sent, vec![(0x11_0000, 0x4000, Event::TransientRetired)]);
        assert_eq!(unpack_mark(pool.mark(0x11_0000).unwrap().load(Ordering::Acquire)), (epoch, 0));

        // Later release of page 1 skips re-sending [0x11_0000, 0x11_4000) and resets mark.
        release_page_with(Some(&pool), 0x11_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(sent.len(), 1);
        assert_eq!(unpack_mark(pool.mark(0x11_0000).unwrap().load(Ordering::Acquire)), (epoch + 1, MARK_UNSET));
    }

    #[test]
    fn transient_retired_prevents_cross_lifetime_aba_and_preserves_mark_on_failed_upload() {
        use super::{Event, release_page_with, retire_left_page_with, retire_page_with};

        // 1. Cross-lifetime ABA regression:
        // Context A keeps page 0 at cursor +0x4000 (gen 0), releases it (gen -> 1),
        // Context B reuses page 0 and kicks at the exact same cursor +0x4000 (gen 1),
        // then Context A's stale `held.left` (gen 0) attempts `retire_left_page_with`.
        let pool = test_pool(0x20_0000, 0x1_0000, 2);
        let (gen_a, _) = pool.swap_offset(0x20_0000, 0x4000).unwrap();
        let mut sent = Vec::new();
        release_page_with(Some(&pool), 0x20_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(sent, vec![(0x20_0000, 0x4000, Event::TransientRelease)]);
        let (gen_b, _) = pool.swap_offset(0x20_0000, 0x4000).unwrap();
        assert_ne!(gen_a, gen_b);

        sent.clear();
        // Stale gen_a must NOT match or zero Context B's mark!
        retire_left_page_with(Some(&pool), 0x20_0000, 0x20_4000, gen_a, |a, l, e| {
            sent.push((a, l, e));
            true
        });
        assert!(sent.is_empty(), "stale generation must not retire a reused page");
        assert_eq!(unpack_mark(pool.mark(0x20_0000).unwrap().load(Ordering::Acquire)), (gen_b, 0x4000));

        // Context B's release must still upload its [0x20_0000, 0x20_4000) bytes!
        release_page_with(Some(&pool), 0x20_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(sent, vec![(0x20_0000, 0x4000, Event::TransientRelease)]);

        // 2. Failed upload (staging OOM) must NOT lower mark so release retries full page.
        sent.clear();
        retire_page_with(Some(&pool), 0x21_0000, 0x1_0000, |a, l, e| {
            sent.push((a, l, e));
            false // simulate staging OOM rejection
        });
        assert_eq!(sent, vec![(0x21_0000, 0x1_0000, Event::TransientRetired)]);
        assert_eq!(unpack_mark(pool.mark(0x21_0000).unwrap().load(Ordering::Acquire)), (0, MARK_UNSET));

        // Release retries uploading the full page.
        release_page_with(Some(&pool), 0x21_0000, 0x1_0000, |a, l, e| sent.push((a, l, e)));
        assert_eq!(
            sent,
            vec![
                (0x21_0000, 0x1_0000, Event::TransientRetired),
                (0x21_0000, 0x1_0000, Event::TransientRelease),
            ]
        );
    }

    static SETTING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn seq_cst_setting_barrier_orders_stamp_and_setting_across_threads() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicU64, Ordering},
        };

        let _guard = SETTING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const ITERS: usize = 20_000;
        let stamp = Arc::new(AtomicU64::new(0));
        let start = Arc::new(Barrier::new(2));
        let end = Arc::new(Barrier::new(2));
        let binder_saw_zero = Arc::new(AtomicU64::new(0));
        let setter_saw_zero = Arc::new(AtomicU64::new(0));
        let both_zero = Arc::new(AtomicU64::new(0));

        let s_stamp = Arc::clone(&stamp);
        let s_start = Arc::clone(&start);
        let s_end = Arc::clone(&end);
        let s_setter_zero = Arc::clone(&setter_saw_zero);

        let setter = std::thread::spawn(move || {
            for i in 0..ITERS {
                s_start.wait();
                let _setting = super::Setting::new(0x1000 + i);
                let seen_stamp = s_stamp.load(Ordering::Relaxed);
                s_setter_zero.store(u64::from(seen_stamp == 0), Ordering::Relaxed);
                s_end.wait();
                drop(_setting);
            }
        });

        for _ in 0..ITERS {
            stamp.store(0, Ordering::SeqCst);
            start.wait();
            stamp.store(1, Ordering::Relaxed);
            let saw_setting = super::bind_sees_setting();
            binder_saw_zero.store(u64::from(!saw_setting), Ordering::Relaxed);
            end.wait();
            if binder_saw_zero.load(Ordering::Relaxed) != 0
                && setter_saw_zero.load(Ordering::Relaxed) != 0
            {
                both_zero.fetch_add(1, Ordering::Relaxed);
            }
        }
        setter.join().unwrap();
        assert_eq!(
            both_zero.load(Ordering::Relaxed),
            0,
            "SeqCst Dekker barrier must forbid binder seeing SETTING==0 while setter sees stamp==0"
        );
        assert_eq!(super::SETTING.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn setters_done_waits_only_for_matching_material() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        };

        let _guard = SETTING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MAT_A: usize = 0xDEAD_BEE0;
        const MAT_B: usize = 0xDEAD_BEE8;

        let setting = super::Setting::new(MAT_A);
        assert!(super::bind_sees_setting());
        // Non-matching material returns immediately without entering the wait path.
        super::setters_done_with(MAT_B, || {
            panic!("setters_done(MAT_B) must not enter the wait path while only MAT_A is in flight");
        });

        let announced = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (waiting_tx, waiting_rx) = mpsc::channel();
        let b_announced = Arc::clone(&announced);
        let b_done = Arc::clone(&done);

        let binder = std::thread::spawn(move || {
            super::setters_done_with(MAT_A, move || {
                waiting_tx.send(()).unwrap();
            });
            let saw = b_announced.load(Ordering::Acquire);
            b_done.store(true, Ordering::Release);
            saw
        });

        // Wait until `binder` has matched `MAT_A` under `SETTERS.materials` and entered the wait path.
        waiting_rx
            .recv()
            .expect("setters_done(MAT_A) must enter the wait path while Setting(MAT_A) is active");
        assert!(
            !done.load(Ordering::Acquire),
            "setters_done(MAT_A) must stay blocked until Setting(MAT_A) drops"
        );
        announced.store(true, Ordering::Release);
        drop(setting);

        assert!(
            binder.join().unwrap(),
            "setters_done(MAT_A) must not return before Setting(MAT_A) finishes and drops"
        );
        assert!(done.load(Ordering::Acquire));
        assert!(!super::bind_sees_setting());
    }

    #[test]
    fn map_holds_in_matches_scalar_swiss_table_probe() {
        const GROUPS: u32 = 4;
        const STRIDE: usize = 16 + 16 * 8;
        let mut buf = vec![0u8; GROUPS as usize * STRIDE];
        for g in 0..GROUPS as usize {
            buf[g * STRIDE..g * STRIDE + 16].fill(0x80);
        }

        let hash = |key: u32| -> (u8, u32) {
            let mut h = key ^ key >> 16;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
            h = h.wrapping_mul(0xC2B2_AE35);
            h ^= h >> 16;
            ((h & 0x7F) as u8, (h >> 7) & (GROUPS - 1))
        };

        // Insert keys across multiple lanes and force a group-overflow spill into the next group.
        let mut inserted = Vec::new();
        // Fill group 0 completely so overflow keys must spill into group 1.
        let mut candidate = 1u32;
        let mut g0_filled = 0usize;
        while g0_filled < 18 {
            let (tag, g) = hash(candidate);
            if g == 0 {
                let target_group = if g0_filled < 16 { 0 } else { 1 };
                let slot = if g0_filled < 16 { g0_filled } else { g0_filled - 16 };
                let at = target_group * STRIDE;
                buf[at + slot] = tag;
                buf[at + 16 + 8 * slot..at + 16 + 8 * slot + 4].copy_from_slice(&candidate.to_le_bytes());
                inserted.push(candidate);
                g0_filled += 1;
            }
            candidate += 1;
        }
        // Also place a key in lane 15 of group 3 with an empty byte in lane 0 (tests match-after-empty).
        let mut k_g3 = 10_000u32;
        loop {
            let (tag, g) = hash(k_g3);
            if g == 3 {
                let at = 3 * STRIDE;
                buf[at + 15] = tag;
                buf[at + 16 + 8 * 15..at + 16 + 8 * 15 + 4].copy_from_slice(&k_g3.to_le_bytes());
                inserted.push(k_g3);
                break;
            }
            k_g3 += 1;
        }

        let ptr = buf.as_ptr() as usize;
        for &k in &inserted {
            assert!(unsafe { super::map_holds_in(GROUPS, ptr, STRIDE, k) }, "expected key {k} to be found");
        }
        for absent in [0u32, 999_999, 0x1234_5678, 0xFFFF_FFFF] {
            if !inserted.contains(&absent) {
                assert!(
                    !unsafe { super::map_holds_in(GROUPS, ptr, STRIDE, absent) },
                    "unexpected hit for absent key {absent}"
                );
            }
        }
        // Invalid table dimensions return false cleanly.
        assert!(!unsafe { super::map_holds_in(0, ptr, STRIDE, inserted[0]) });
        assert!(!unsafe { super::map_holds_in(3, ptr, STRIDE, inserted[0]) });
        assert!(!unsafe { super::map_holds_in(GROUPS, 0, STRIDE, inserted[0]) });
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_overlapping_and_unsorted_spans() {
        let mut empty: Vec<(usize, usize)> = Vec::new();
        super::coalesce_ranges(&mut empty);
        assert!(empty.is_empty());

        let mut single = vec![(0x100, 0x200)];
        super::coalesce_ranges(&mut single);
        assert_eq!(single, vec![(0x100, 0x200)]);

        let mut spans = vec![
            (0x400, 0x500),
            (0x100, 0x180),
            (0x200, 0x300),
            (0x180, 0x220), // adjacent to [0x100, 0x180) and overlaps [0x200, 0x300)
            (0x120, 0x140), // strictly nested
            (0x500, 0x600), // adjacent to [0x400, 0x500)
        ];
        super::coalesce_ranges(&mut spans);
        assert_eq!(spans, vec![(0x100, 0x300), (0x400, 0x600)]);
    }

    #[test]
    fn cached_pool_fast_div_matches_exact_division() {
        for stride in [1u32, 2, 3, 4, 5, 7, 16, 24, 48, 64, 96, 128, 192, 255, 256, 312, 1000, 4096, u32::MAX] {
            let pool = super::CachedPool::from_parts(0x1000, stride, 0x2000);
            let s = stride as usize;
            let samples = [
                0usize,
                1,
                s.saturating_sub(1),
                s,
                s.saturating_add(1),
                s.saturating_mul(17).saturating_sub(1),
                s.saturating_mul(17),
                s.saturating_mul(17).saturating_add(1),
                0x00FF_FFFF,
                u32::MAX as usize - 1,
                u32::MAX as usize,
                (u32::MAX as usize).saturating_add(s),
            ];
            for diff in samples {
                assert_eq!(
                    pool.div_stride(diff),
                    diff / s,
                    "fast div mismatch for diff={diff:#x}, stride={stride}"
                );
            }
        }
    }

    #[test]
    fn freed_set_handles_inline_and_overflow_entries() {
        let mut set = super::FreedSet::new();
        for i in 1..=48usize {
            set.push(i * 0x1000);
        }
        set.finish_inserts();
        for i in 1..=48usize {
            assert!(set.contains(i * 0x1000));
        }
        assert!(!set.contains(0));
        assert!(!set.contains(49 * 0x1000));
    }

    #[test]
    fn setters_done_handles_overflow_beyond_32_slots_and_zero_material() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        };

        let _guard = SETTING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guards = Vec::new();
        // Fill all 32 lock-free slots plus 4 overflow entries + material 0.
        for i in 0..36usize {
            guards.push(super::Setting::new(0x1000_0000 + i * 0x10));
        }
        let zero_guard = super::Setting::new(0);
        assert!(super::OVERFLOW_COUNT.load(Ordering::Acquire) >= 5);

        // Unmatched material returns immediately without waiting even during overflow.
        super::setters_done_with(0x9999_0000, || {
            panic!("unmatched material must not wait during overflow");
        });

        // Overflow material waits until its guard drops.
        let overflow_mat = 0x1000_0000 + 35 * 0x10;
        let done = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let b_done = Arc::clone(&done);
        let binder = std::thread::spawn(move || {
            super::setters_done_with(overflow_mat, move || {
                tx.send(()).unwrap();
            });
            b_done.store(true, Ordering::Release);
        });

        rx.recv().expect("overflow material must enter wait path");
        assert!(!done.load(Ordering::Acquire));
        drop(guards.pop()); // drops `overflow_mat`
        binder.join().unwrap();
        assert!(done.load(Ordering::Acquire));

        drop(zero_guard);
        drop(guards);
        assert_eq!(super::SETTING.load(Ordering::SeqCst), 0);
        assert_eq!(super::OVERFLOW_COUNT.load(Ordering::SeqCst), 0);
        assert_eq!(super::WAITERS.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn pool_mark_handles_power_of_two_and_non_power_of_two_pages_and_idempotent_swap() {
        // Power-of-two 64 KiB page (fast shift/mask path).
        let pow2 = test_pool(0x100_0000, 0x1_0000, 4);
        assert_eq!(pow2.page_shift, Some(16));
        assert_eq!(pow2.swap_offset(0x102_0000, 0x2000), Some((0, MARK_UNSET)));
        // Repeating the same offset returns the existing `(epoch, off)` without mutating.
        assert_eq!(pow2.swap_offset(0x102_0000, 0x2000), Some((0, 0x2000)));
        assert!(pow2.mark(0x102_0001).is_none());
        assert!(pow2.mark(0x104_0000).is_none());

        // Non-power-of-two page size falls back cleanly to exact division/modulo.
        let non_pow2 = test_pool(0x200_0000, 300, 3);
        assert_eq!(non_pow2.page_shift, None);
        assert_eq!(non_pow2.swap_offset(0x200_0000 + 600, 120), Some((0, MARK_UNSET)));
        assert_eq!(non_pow2.swap_offset(0x200_0000 + 600, 120), Some((0, 120)));
        assert!(non_pow2.mark(0x200_0000 + 601).is_none());
        assert!(non_pow2.mark(0x200_0000 + 900).is_none());
    }

    #[test]
    fn batched_transient_release_and_retire_coalesce_adjacent_pages_and_respect_oom() {
        use super::{
            Event, collect_retire_left_page, collect_retire_page, commit_retire_batch,
            release_page_span, submit_coalesced_spans,
        };

        let pool = test_pool(0x300_0000, 0x1_0000, 6);

        // 1. Batched release coalesces adjacent whole pages [0, 1) and [1, 2) into one 128 KiB span,
        //    while keeping non-adjacent kicked page 4 ([0x304_0000..0x304_4000)) separate.
        pool.swap_offset(0x304_0000, 0x4000).unwrap();
        let mut rel = Vec::new();
        for addr in [0x301_0000, 0x304_0000, 0x300_0000] {
            if let Some(span) = release_page_span(Some(&pool), addr, 0x1_0000) {
                rel.push(span);
            }
        }
        let mut sent = Vec::new();
        assert!(submit_coalesced_spans(&mut rel, Event::TransientRelease, |batch, ev| {
            sent.push((ev, batch.to_vec()));
            true
        }));
        assert_eq!(
            sent,
            vec![(
                Event::TransientRelease,
                vec![(0x300_0000, 0x2_0000), (0x304_0000, 0x4000)],
            )]
        );
        assert!(rel.is_empty());

        // 2. Batched retire coalesces adjacent pages 2 & 3 (with page 3 via `held.left`),
        //    leaves marks untouched on OOM (`false`), then lowers both marks to 0 on success (`true`).
        let (gen3, _) = pool.swap_offset(0x303_0000, 0x8000).unwrap();
        let mut ret_ranges = Vec::new();
        let mut ret_marks = Vec::new();
        collect_retire_page(Some(&pool), 0x302_0000, 0x1_0000, &mut ret_ranges, &mut ret_marks);
        collect_retire_left_page(Some(&pool), 0x303_0000, 0x303_8000, gen3, &mut ret_ranges, &mut ret_marks);

        let mut ret_sent = Vec::new();
        commit_retire_batch(Some(&pool), &mut ret_ranges, &mut ret_marks, |batch, ev| {
            ret_sent.push((ev, batch.to_vec()));
            false // simulate staging OOM
        });
        assert_eq!(
            ret_sent,
            vec![(Event::TransientRetired, vec![(0x302_0000, 0x1_8000)])]
        );
        // Marks must remain unchanged after OOM so release/retry re-uploads them.
        assert_eq!(unpack_mark(pool.mark(0x302_0000).unwrap().load(Ordering::Acquire)), (0, MARK_UNSET));
        assert_eq!(unpack_mark(pool.mark(0x303_0000).unwrap().load(Ordering::Acquire)), (gen3, 0x8000));

        // Retry succeeds -> both marks drop to 0 so subsequent release skips duplicate upload.
        collect_retire_page(Some(&pool), 0x302_0000, 0x1_0000, &mut ret_ranges, &mut ret_marks);
        collect_retire_left_page(Some(&pool), 0x303_0000, 0x303_8000, gen3, &mut ret_ranges, &mut ret_marks);
        commit_retire_batch(Some(&pool), &mut ret_ranges, &mut ret_marks, |_, _| true);
        assert_eq!(unpack_mark(pool.mark(0x302_0000).unwrap().load(Ordering::Acquire)), (0, 0));
        assert_eq!(unpack_mark(pool.mark(0x303_0000).unwrap().load(Ordering::Acquire)), (gen3, 0));
        assert!(release_page_span(Some(&pool), 0x302_0000, 0x1_0000).is_none());
        assert!(release_page_span(Some(&pool), 0x303_0000, 0x1_0000).is_none());
    }

    #[test]
    fn drawpacket_tls_accumulator_batches_writebacks_and_handles_nesting() {
        use super::{drawpacket_enter, drawpacket_leave_with, drawpacket_try_accumulate};

        // Outside a drawpacket scope, accumulation returns false so caller submits immediately.
        assert!(!drawpacket_try_accumulate(0x1000, 64));

        let mut flushed = Vec::new();
        drawpacket_enter();
        assert!(drawpacket_try_accumulate(0x1000, 64));
        assert!(drawpacket_try_accumulate(0x2000, 128));
        // Nested scope does not flush prematurely; all ranges flush together at outer exit.
        drawpacket_enter();
        assert!(drawpacket_try_accumulate(0x3000, 92));
        drawpacket_leave_with(|batch| flushed.push(batch.to_vec()));
        assert!(flushed.is_empty());

        drawpacket_leave_with(|batch| flushed.push(batch.to_vec()));
        assert_eq!(flushed, vec![vec![(0x1000, 64), (0x2000, 128), (0x3000, 92)]]);

        // Back outside scope -> returns false again.
        assert!(!drawpacket_try_accumulate(0x4000, 32));
    }

    #[test]
    fn drawpacket_chunk_scope_coalesces_multiple_nested_draws_into_one_flush() {
        use super::{drawpacket_enter, drawpacket_leave_with, drawpacket_try_accumulate};

        let mut flushes: Vec<Vec<(usize, usize)>> = Vec::new();
        // Outer chunk scope (`drawpacket_chunk_{a,b}`).
        drawpacket_enter();
        for draw in 0..5usize {
            // Inner per-draw scope (`drawpacket_built`).
            drawpacket_enter();
            assert!(drawpacket_try_accumulate(0x10_0000 + draw * 0x100, 64));
            assert!(drawpacket_try_accumulate(0x20_0000 + draw * 0x100, 92));
            drawpacket_leave_with(|batch| flushes.push(batch.to_vec()));
            assert!(flushes.is_empty(), "inner draw exit must not flush outer chunk");
        }
        drawpacket_leave_with(|batch| flushes.push(batch.to_vec()));
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].len(), 10);
    }

    #[test]
    fn enqueue_transient_batch_defers_only_in_pool_spans_in_one_call_and_lowers_retired_marks() {
        use super::{
            Event, collect_retire_left_page, collect_retire_page, flush_enqueue_transient_spans,
            release_page_span,
        };

        let pool = test_pool(0x400_0000, 0x1_0000, 6);
        let (pool_lo, pool_hi) = pool.bounds();
        assert_eq!((pool_lo, pool_hi), (0x400_0000, 0x406_0000));

        // Simulate a single `enqueueing_lists` combining:
        // 1. kept_at_enqueue kick on page 0: [0x400_8000, 0x401_0000)
        // 2. Pass 1 release on adjacent page 1: [0x401_0000, 0x402_0000)
        // 3. Pass 2 retire on page 3 (whole) and page 4 (held.left up to +0x4000)
        // 4. An out-of-pool span [0x900_0000, 0x901_0000) that must stay immediate.
        let (gen4, _) = pool.swap_offset(0x404_0000, 0x4000).unwrap();
        let mut raw_spans = Vec::new();
        let mut immediate_spans = Vec::new();
        let mut retire_marks = Vec::new();

        raw_spans.push((0x400_8000, 0x401_0000)); // kept_at_enqueue kick
        if let Some(span) = release_page_span(Some(&pool), 0x401_0000, 0x1_0000) {
            raw_spans.push(span);
        }
        collect_retire_page(Some(&pool), 0x403_0000, 0x1_0000, &mut raw_spans, &mut retire_marks);
        collect_retire_left_page(Some(&pool), 0x404_0000, 0x404_4000, gen4, &mut raw_spans, &mut retire_marks);
        raw_spans.push((0x900_0000, 0x901_0000)); // outside TRANSIENT_POOL

        let mut deferred_calls: Vec<(Vec<(usize, usize)>, usize, usize)> = Vec::new();
        let mut immediate_calls: Vec<(Vec<(usize, usize)>, Event)> = Vec::new();
        flush_enqueue_transient_spans(
            Some(&pool),
            &mut raw_spans,
            &mut immediate_spans,
            &mut retire_marks,
            None,
            |spans, lo, hi| {
                deferred_calls.push((spans.to_vec(), lo, hi));
                true
            },
            |spans, ev| {
                immediate_calls.push((spans.to_vec(), ev));
                true
            },
        );

        // Exactly ONE deferred call with coalesced half-open `[start, end)` spans strictly inside TRANSIENT_POOL:
        // [0x400_8000, 0x401_0000) + [0x401_0000, 0x402_0000) merged -> (0x400_8000, 0x402_0000)
        // [0x403_0000, 0x404_0000) + [0x404_0000, 0x404_4000) merged -> (0x403_0000, 0x404_4000)
        assert_eq!(deferred_calls.len(), 1);
        assert_eq!(
            deferred_calls[0],
            (
                vec![(0x400_8000, 0x402_0000), (0x403_0000, 0x404_4000)],
                pool_lo,
                pool_hi,
            )
        );
        // Out-of-pool span was NEVER deferred; routed to immediate path.
        assert_eq!(
            immediate_calls,
            vec![(vec![(0x900_0000, 0x1_0000)], Event::TransientRelease)]
        );
        // Retired page marks were lowered to 0 after the deferred batch was submitted.
        assert_eq!(unpack_mark(pool.mark(0x403_0000).unwrap().load(Ordering::Acquire)), (0, 0));
        assert_eq!(unpack_mark(pool.mark(0x404_0000).unwrap().load(Ordering::Acquire)), (gen4, 0));
        assert!(raw_spans.is_empty());
        assert!(immediate_spans.is_empty());
        assert!(retire_marks.is_empty());

        // Staging OOM on deferred path MUST NOT lower in-pool retirement marks,
        // and MUST restore any kept-page mark AND LAST_KEPT cursor advanced ahead of submission.
        let (gen5, prev5) = pool.swap_offset(0x405_0000, 0x8000).unwrap();
        let (gen2_old, _) = pool.swap_offset(0x402_0000, 0x8000).unwrap();
        let (gen2, prev2) = pool.swap_offset(0x402_0000, 0x6000).unwrap();
        assert_eq!(gen2, gen2_old);
        assert_eq!(prev2, 0x8000);
        let test_cmdbuf = 0xDEAD_BEEF_1234usize;
        let prev_saved = (0x402_0000usize, 0x402_8000usize, gen2);
        let new_saved = (0x402_0000usize, 0x402_6000usize, gen2);
        {
            let mut last = super::LAST_KEPT[super::last_kept_shard(test_cmdbuf)].lock().unwrap();
            last.push((test_cmdbuf, new_saved));
        }
        let kept_rb = Some(super::KeptRollback {
            memory: 0x402_0000,
            expected_new: super::pack_mark(gen2, 0x6000),
            restore_old: super::pack_mark(gen2, prev2),
            cmdbuf: test_cmdbuf,
            saved_value: new_saved,
        });
        let _ = prev5;
        collect_retire_page(Some(&pool), 0x405_0000, 0x1_0000, &mut raw_spans, &mut retire_marks);
        raw_spans.push((0x402_6000, 0x403_0000));
        flush_enqueue_transient_spans(
            Some(&pool),
            &mut raw_spans,
            &mut immediate_spans,
            &mut retire_marks,
            kept_rb,
            |_spans, _lo, _hi| false,
            |_spans, _ev| true,
        );
        assert_eq!(unpack_mark(pool.mark(0x405_0000).unwrap().load(Ordering::Acquire)), (gen5, 0x8000));
        assert_eq!(unpack_mark(pool.mark(0x402_0000).unwrap().load(Ordering::Acquire)), (gen2, prev2));
        {
            let mut last = super::LAST_KEPT[super::last_kept_shard(test_cmdbuf)].lock().unwrap();
            let pos = last.iter().position(|&(k, _)| k == test_cmdbuf).expect("LAST_KEPT must be restored");
            assert_eq!(last[pos].1, prev_saved);
            last.swap_remove(pos);
        }
    }

    #[test]
    fn ensure_drawpacket_worker_placed_runs_once_and_respects_render_thread_guard() {
        use super::{DRAWPACKET_WORKER_PLACED, ensure_drawpacket_worker_placed};

        std::thread::spawn(|| {
            larp_core::topology::mark_render_thread();
            assert!(!DRAWPACKET_WORKER_PLACED.get());
            ensure_drawpacket_worker_placed();
            assert!(DRAWPACKET_WORKER_PLACED.get());
            // Subsequent calls are a fast-path TLS check.
            ensure_drawpacket_worker_placed();
            assert!(larp_core::topology::is_render_or_main_thread());
        })
        .join()
        .expect("drawpacket placement guard worker");
    }
}

/// The detours' own state: how far each frame heap's write-back job went
/// (per heap of `FrameHeapGlobals::written_back`, the base it wrote back
/// from and the end of its range; (0, 0) none since the last flip), and the
/// transient pages' marks. The job writes on its thread and the flip reads
/// on the update thread; a page's mark is set by its context's thread at a
/// kick and taken by the enqueuing or discarding thread at its release,
/// which follows the page's retirement. The enqueues and the discard are
/// the only releases of a page to the free list.
struct Marks {
    heaps: Mutex<[(usize, usize); 3]>,
    pool: OnceLock<Pool>,
}

static MARKS: Marks = Marks { heaps: Mutex::new([(0, 0); 3]), pool: OnceLock::new() };

impl Marks {
    /// The write-back job wrote heap `i` back from its base to `end`.
    fn job_wrote(&self, i: usize, base: usize, end: usize) {
        self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i] = (base, end);
    }

    /// Where the job's range of heap `i` ended, if it was of the buffer at
    /// `base`; forgotten either way (the flip moves the heap on).
    fn job_end(&self, i: usize, base: usize) -> Option<usize> {
        let (of, end) = std::mem::take(&mut self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i]);
        (of == base && base != 0).then_some(end)
    }

    /// The transient pool, once the title has made it.
    fn pool(&self, t: &HeapEvents, image: usize) -> Option<&Pool> {
        if let Some(pool) = self.pool.get() {
            return Some(pool);
        }
        let tp = &t.transient;
        // SAFETY: the title's globals, aligned, in its mapped image; written
        // once by `transient_pool_init` before any page is handed out.
        let (base, size, page, count) = unsafe {
            (
                global::<usize>(image + tp.pool_base),
                global::<u64>(image + tp.pool_size) as usize,
                global::<u32>(image + tp.page_size) as usize,
                global::<u32>(image + tp.page_count) as usize,
            )
        };
        if base == 0 || page == 0 || count == 0 {
            return None;
        }
        let _ = self.pool.set(Pool::with_size(base, size, page, count));
        self.pool.get()
    }
}

/// Maximum retained capacity in each thread's `DrawPacketBatch::ranges`
/// buffer across chunks (4096 entries = 64 KiB, comfortably covers a full
/// ~200-draw chunk without reallocating every chunk).
const DRAWPACKET_MAX_RETAINED_CAPACITY: usize = 4096;

/// Per-thread accumulator active during [`drawpacket_chunk_a`] /
/// [`drawpacket_chunk_b`] (or standalone [`drawpacket_built`]): collects every
/// `written_back` range plus each draw's 92-byte draw record and flushes them
/// in one `heapfeed::written_batch` call at outer exit, eliminating 5-way
/// DrawPacket `FEED` mutex contention.
struct DrawPacketBatch {
    depth: u32,
    ranges: Vec<(usize, usize)>,
}

thread_local! {
    static DRAWPACKET_BATCH: RefCell<DrawPacketBatch> = const {
        RefCell::new(DrawPacketBatch { depth: 0, ranges: Vec::new() })
    };
    /// One-time guard so each DrawPacket worker thread verifies its unified
    /// dual-CCD placement onto `masks().background` at most once.
    static DRAWPACKET_WORKER_PLACED: Cell<bool> = const { Cell::new(false) };
}

/// Ensures a DrawPacket worker thread is placed onto the unified full
/// secondary CCD (`masks().background`, `0xFFFF_0000` on 7950X3D,
/// `THREAD_PRIORITY_NORMAL`, physical-core ideal CPU `[16..=30]`) alongside
/// Pool 0 (Sim). Preserves existing 1:1 physical-core placement from
/// `placement.rs::SetThreadPriority`, and is a no-op on single-CCD hosts and
/// on protected CCD0 render/main threads (`is_render_or_main_thread()`).
#[inline]
fn ensure_drawpacket_worker_placed() {
    if !DRAWPACKET_WORKER_PLACED.get() {
        DRAWPACKET_WORKER_PLACED.set(true);
        let _ = larp_core::topology::bind_secondary_worker_normal();
    }
}

#[inline]
fn drawpacket_enter() {
    DRAWPACKET_BATCH.with_borrow_mut(|b| {
        b.depth += 1;
    });
}

/// If this thread is inside a [`DrawPacketScope`], appends `(address, len)` to
/// the per-thread batch and returns `true`; otherwise returns `false`.
#[inline]
fn drawpacket_try_accumulate(address: usize, len: usize) -> bool {
    DRAWPACKET_BATCH.with_borrow_mut(|b| {
        if b.depth == 0 {
            return false;
        }
        b.ranges.push((address, len));
        true
    })
}

/// Coalesces overlapping and directly-adjacent `(address, len)` ranges in
/// place (zero gap bridging) up to `MAX_MERGED_LEN` (matching `heapfeed`'s
/// `SMALL_MAX = 64 KiB` so small writes stay on the fast scratch-slab path).
/// Runs lock-free on the calling worker's thread-local batch before taking the
/// shared `FEED` mutex, cutting lock-hold time and contention across parallel
/// `DrawPacket` workers.
fn coalesce_exact_adjacent(ranges: &mut Vec<(usize, usize)>) {
    const MAX_MERGED_LEN: usize = 64 * 1024;
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut write = 0usize;
    for read in 0..ranges.len() {
        let (addr, len) = ranges[read];
        if len == 0 {
            continue;
        }
        let end = addr.saturating_add(len);
        if write > 0 {
            let (prev_addr, prev_len) = ranges[write - 1];
            let prev_end = prev_addr.saturating_add(prev_len);
            if addr <= prev_end {
                let merged_end = prev_end.max(end);
                let merged_len = merged_end - prev_addr;
                if merged_len <= MAX_MERGED_LEN || merged_end == prev_end {
                    ranges[write - 1].1 = merged_len;
                    continue;
                }
                // Trim the overlapping prefix so no bytes are announced twice.
                let tail_len = end - prev_end;
                ranges[write] = (prev_end, tail_len);
                write += 1;
                continue;
            }
        }
        ranges[write] = (addr, len);
        write += 1;
    }
    ranges.truncate(write);
}

#[inline]
fn drawpacket_leave_with(flush: impl FnOnce(&[(usize, usize)])) {
    DRAWPACKET_BATCH.with_borrow_mut(|b| {
        debug_assert!(b.depth > 0);
        b.depth -= 1;
        if b.depth == 0 && !b.ranges.is_empty() {
            if heapfeed::coalesce_on() {
                coalesce_exact_adjacent(&mut b.ranges);
            }
            if !b.ranges.is_empty() {
                flush(&b.ranges);
            }
            b.ranges.clear();
            if b.ranges.capacity() > DRAWPACKET_MAX_RETAINED_CAPACITY {
                b.ranges.shrink_to(DRAWPACKET_MAX_RETAINED_CAPACITY);
            }
        }
    });
}

struct DrawPacketScope;

impl DrawPacketScope {
    #[inline]
    fn enter() -> Self {
        drawpacket_enter();
        Self
    }
}

impl Drop for DrawPacketScope {
    #[inline]
    fn drop(&mut self) {
        drawpacket_leave_with(|ranges| heapfeed::written_batch(ranges, Event::WriteBack));
    }
}

/// In place of `xmem_cache_writeback_range(address, len)` (`0x4E4_B670`):
/// the title's function only runs a 64-byte `clwb` writeback loop and returns
/// `address + len - 1` (console cache maintenance, unnecessary on coherent PC
/// memory). Announce the range to `heapfeed` (or defer into the active
/// `drawpacket_built` TLS batch), update frame-heap writeback marks, and
/// return `address.wrapping_add(len).wrapping_sub(1)` without calling `original`.
extern "system" fn written_back(address: usize, len: usize) -> u64 {
    let ret = address.wrapping_add(len).wrapping_sub(1) as u64;
    if !heapfeed::on() {
        return ret;
    }
    if let Some((t, image)) = TABLE.get() {
        if len > 0 && !drawpacket_try_accumulate(address, len) {
            heapfeed::written(address, len, Event::WriteBack);
        }
        let f = &t.frame_heaps;
        for (i, &heap) in f.written_back.iter().enumerate() {
            // SAFETY: the title's global, eight bytes per heap.
            let base: usize = unsafe { global(image + f.base + size_of::<u64>() * heap) };
            if base != 0 && base == address {
                MARKS.job_wrote(i, base, address + len);
            }
        }
    }
    ret
}

/// In place of `frameheap_flip()`: before the function, the bottom-up
/// ranges of heaps 1 to 3 that the job did not write back (from its mark,
/// or from the base without one, to the bottom cursor), the buffers of
/// heaps 4 and 5 as the card's own, the transient pool, and the flip.
extern "system" fn flipping() -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn() -> u64 = unsafe { original(FLIP) };
    // The tick's frame is built: its number goes to the render thread.
    larp_hle::reflex::frame_built();
    if !heapfeed::on() {
        return original();
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the table's globals of this image; the flip runs on the
        // update thread with the render thread idle, so each heap's base and
        // cursors are those of the ending frame.
        unsafe { flip_ranges(t, *image) };
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        if flips % FLIPS_PER_LINE == 0 {
            print_seen();
        }
    }
    original()
}

/// The names of the frame heaps' buffers, by heap and buffer slot, for the
/// check's report.
const FRAME_HEAP_BUFFERS: [[&str; 3]; 6] = [
    ["frame heap 0, buffer 0", "frame heap 0, buffer 1", "frame heap 0, buffer 2"],
    ["frame heap 1, buffer 0", "frame heap 1, buffer 1", "frame heap 1, buffer 2"],
    ["frame heap 2, buffer 0", "frame heap 2, buffer 1", "frame heap 2, buffer 2"],
    ["frame heap 3, buffer 0", "frame heap 3, buffer 1", "frame heap 3, buffer 2"],
    ["frame heap 4, buffer 0", "frame heap 4, buffer 1", "frame heap 4, buffer 2"],
    ["frame heap 5, buffer 0", "frame heap 5, buffer 1", "frame heap 5, buffer 2"],
];

/// # Safety
/// `t` is the table of the image at `image`, whose frame heaps and pool are
/// laid out.
unsafe fn flip_ranges(t: &HeapEvents, image: usize) {
    let f = &t.frame_heaps;
    let mut flip_batch = [(0usize, 0usize); 3];
    let mut flip_len = 0usize;
    for (i, &heap) in f.written_back.iter().enumerate() {
        // SAFETY: by the contract, eight bytes per heap each; the state's
        // low dword is the bottom cursor.
        let (base, state) = unsafe {
            (
                global::<usize>(image + f.base + size_of::<u64>() * heap),
                global::<u64>(image + f.state + size_of::<u64>() * heap),
            )
        };
        let start = MARKS.job_end(i, base).unwrap_or(base);
        let end = base + (state as u32) as usize;
        if base != 0 && end > start {
            flip_batch[flip_len] = (start, end - start);
            flip_len += 1;
        }
    }
    if flip_len != 0 {
        heapfeed::written_batch(&flip_batch[..flip_len], Event::Flip);
    }
    let mut cards = Vec::with_capacity(f.cards.len() * f.buffer_slots);
    for &heap in &f.cards {
        // SAFETY: by the contract, a u32 per heap each and the heap's
        // buffer slots.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for slot in 0..count {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    cards.push((buffer, buffer + size));
                }
            }
        }
    }
    heapfeed::cards_own(&cards);
    // The heap's parts by name, for the check's report: every buffer of
    // frame heaps 1 to 5 and the gpupool region.
    let mut parts = Vec::with_capacity(FRAME_HEAP_BUFFERS.len() * f.buffer_slots + 1);
    for (heap, names) in FRAME_HEAP_BUFFERS.iter().enumerate().skip(1) {
        // SAFETY: by the contract, as above.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for (slot, &name) in names.iter().enumerate().take(count) {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    parts.push(heapfeed::Region { name, from: buffer, to: buffer + size });
                }
            }
        }
    }
    // SAFETY: by the contract: the gpupool region's address and size.
    let (pool, bytes) = unsafe { (global::<usize>(image + f.gpupool), global::<u64>(image + f.gpupool_size) as usize) };
    if pool != 0 && bytes != 0 {
        parts.push(heapfeed::Region { name: "the gpupool region", from: pool, to: pool + bytes });
    }
    heapfeed::regions(&parts);
    let tp = &t.transient;
    // SAFETY: by the contract.
    let (pool, bytes) = unsafe { (global::<usize>(image + tp.pool_base), global::<u64>(image + tp.pool_size) as usize) };
    heapfeed::transient_pool((pool, pool + bytes));
    heapfeed::flipped();
}

/// The line of what the detours saw ([`SEEN`]).
fn print_seen() {
    let n = |i: usize| SEEN[i].load(Ordering::Relaxed);
    tracing::debug!(
        "heap events: since the start: page walks stopped at the pool's length {}, pages or cursors outside the \
         pool {}, marks of a page's earlier lifetime {}; bytes below the trimmed cursor at the nested enqueue: \
         kicks {}, ends of phase {}; transient bytes allocated inside an async kick {}; material binds ended while a \
         material setter ran {}, waiting for a setter of the bound material {}",
        n(WALK_STOPPED),
        n(OUTSIDE),
        n(STALE_MARK),
        n(KICK_BELOW_TRIM),
        n(END_PHASE_BELOW_TRIM),
        n(ASYNC_KICK_ALLOCATED),
        n(BIND_WHILE_SETTING),
        n(BIND_WAITED),
    );
}

/// Each page on the freed chains of a batch's entries, the pages the title
/// releases with the batch: `each(pool, memory, page size)`.
///
/// # Safety
/// `batch` is a submit batch the title passed to an enqueue or a discard,
/// alive for the call, laid out as the table says; `t` is the table of the
/// image at `image`.
unsafe fn walk_freed(t: &HeapEvents, image: usize, batch: usize, each: impl FnMut(Option<&Pool>, usize, usize)) {
    let tp = &t.transient;
    // SAFETY: by the contract.
    unsafe { walk_pages(t, image, batch, tp.entry_freed_at, tp.page_next_at, each) };
}

/// Each page on one chain of a batch's entries: the chain whose head is at
/// `head_at` of an entry and whose link is at `next_at` of a page record.
///
/// # Safety
/// As [`walk_freed`]; the two offsets are those of one of an entry's page
/// chains.
unsafe fn walk_pages(
    t: &HeapEvents,
    image: usize,
    batch: usize,
    head_at: usize,
    next_at: usize,
    mut each: impl FnMut(Option<&Pool>, usize, usize),
) {
    let tp = &t.transient;
    let pool = MARKS.pool(t, image);
    // SAFETY: by the contract, the title's global.
    let page = pool.map_or_else(|| unsafe { global::<u32>(image + tp.page_size) } as usize, |p| p.page);
    if batch == 0 || page == 0 {
        return;
    }
    // A page is on one chain at a time.
    let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
    let (mut entries, mut pages) = (0, 0);
    // SAFETY: by the contract: the batch's entries and their freed page
    // chains, each ending at 0, every link read only when not 0.
    unsafe {
        let mut entry: usize = load(batch + tp.batch_entries_at);
        while entry != 0 {
            entries += 1;
            if entries > WALK_GUARD {
                seen(WALK_STOPPED, 1);
                return;
            }
            let mut record: usize = load(entry + head_at);
            while record != 0 {
                pages += 1;
                if pages > most {
                    seen(WALK_STOPPED, 1);
                    return;
                }
                each(pool, load(record + tp.page_memory_at), page);
                record = load(record + next_at);
            }
            entry = load(entry + tp.entry_next_at);
        }
    }
}

thread_local! {
    /// Reusable per-thread scratch buffers for coalescing transient page
    /// releases and retirements before submitting in one `heapfeed` batch.
    static RELEASE_RANGES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static ENQUEUE_DEFERRED: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static ENQUEUE_IMMEDIATE: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static RETIRE_MARKS: RefCell<Vec<(usize, u64, u32)>> = const { RefCell::new(Vec::new()) };
}

/// Coalesces `[start, end)` spans in `ranges` into contiguous `(start, len)`
/// ranges and submits them in a single `send` call.
fn submit_coalesced_spans(
    ranges: &mut Vec<(usize, usize)>,
    event: Event,
    send: impl FnOnce(&[(usize, usize)], Event) -> bool,
) -> bool {
    if ranges.is_empty() {
        return true;
    }
    coalesce_ranges(ranges);
    for r in ranges.iter_mut() {
        r.1 -= r.0;
    }
    let ok = send(ranges.as_slice(), event);
    ranges.clear();
    ok
}

/// The pages on the freed chains of a batch's entries are final: each goes
/// up whole, or below its mark if it was kicked (the bytes above went up
/// at the kicks), and its mark is forgotten. Adjacent freed pages are
/// coalesced into one `heapfeed::try_written_batch` call.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn release_freed(t: &HeapEvents, image: usize, batch: usize) {
    RELEASE_RANGES.with_borrow_mut(|ranges| {
        ranges.clear();
        // SAFETY: by the contract.
        unsafe {
            walk_freed(t, image, batch, |pool, memory, page| {
                if let Some((start, end)) = release_page_span(pool, memory, page) {
                    ranges.push((start, end));
                }
            });
        }
        submit_coalesced_spans(ranges, Event::TransientRelease, heapfeed::try_written_batch);
    });
}

/// What a keep-enqueue's context holds at its nested enqueue: its kept
/// page's memory (0: none), and the page it kept at its keep-enqueue
/// before with the cursor it had there, if it has left that page since.
#[derive(Clone, Copy, Default)]
struct Held {
    kept: usize,
    left: Option<(usize, usize, u32)>,
}

/// Sharded per-context table (by context page-state address): the page it kept
/// at its last keep-enqueue of the graphics queue, its cursor there, and the
/// page's lifetime generation at that kick.
const LAST_KEPT_SHARDS: usize = 16;
static LAST_KEPT: [Mutex<Vec<(usize, (usize, usize, u32))>>; LAST_KEPT_SHARDS] =
    [const { Mutex::new(Vec::new()) }; LAST_KEPT_SHARDS];

#[inline]
fn last_kept_shard(cmdbuf: usize) -> usize {
    ((cmdbuf >> 6) ^ (cmdbuf >> 12)) & (LAST_KEPT_SHARDS - 1)
}

/// Stack-backed set of freed page addresses for [`enqueue_pages`]: avoids heap
/// allocation for the common `<= 32` freed pages per batch, and switches to
/// binary search on sorted overflow for larger batches.
struct FreedSet {
    inline: [usize; 32],
    len: usize,
    overflow: Vec<usize>,
}

impl FreedSet {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [0; 32],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, memory: usize) {
        if self.len < self.inline.len() {
            self.inline[self.len] = memory;
            self.len += 1;
        } else {
            self.overflow.push(memory);
        }
    }

    #[inline]
    fn finish_inserts(&mut self) {
        if !self.overflow.is_empty() {
            self.overflow.sort_unstable();
        }
    }

    #[inline]
    fn contains(&self, memory: usize) -> bool {
        self.inline[..self.len].contains(&memory)
            || (!self.overflow.is_empty() && self.overflow.binary_search(&memory).is_ok())
    }
}

/// Collects all graphics-queue `enqueueing_lists` transient spans from `batch`
/// (Pass 1 freed pages + Pass 2 non-zero taken chains + `held.left`) into
/// `spans` (`[start, end)`) and retired CAS targets into `retire_marks`.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn collect_enqueue_pages(
    t: &HeapEvents,
    image: usize,
    batch: usize,
    held: Held,
    spans: &mut Vec<(usize, usize)>,
    retire_marks: &mut Vec<(usize, u64, u32)>,
) {
    let tp = &t.transient;
    let pool = MARKS.pool(t, image);
    // SAFETY: by the contract, the title's global.
    let page = pool.map_or_else(|| unsafe { global::<u32>(image + tp.page_size) } as usize, |p| p.page);
    if batch != 0 && page != 0 {
        let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
        let mut freed = FreedSet::new();
        let mut taken_inline = [0usize; 32];
        let mut taken_inline_len = 0usize;
        let mut taken_overflow: Vec<usize> = Vec::new();
        let mut stopped = false;

        // Pass 1: walk entries ONCE, collecting freed pages and recording
        // non-zero `entry_taken_at` heads so Pass 2 skips empty taken chains.
        let (mut entries, mut pages) = (0usize, 0usize);
        // SAFETY: by the contract: the batch's entries and their freed page
        // chains, each ending at 0, every link read only when not 0.
        unsafe {
            let mut entry: usize = load(batch + tp.batch_entries_at);
            while entry != 0 {
                entries += 1;
                if entries > WALK_GUARD {
                    seen(WALK_STOPPED, 1);
                    break;
                }
                let mut record: usize = load(entry + tp.entry_freed_at);
                while record != 0 {
                    pages += 1;
                    if pages > most {
                        seen(WALK_STOPPED, 1);
                        stopped = true;
                        break;
                    }
                    let memory: usize = load(record + tp.page_memory_at);
                    freed.push(memory);
                    if let Some((start, end)) = release_page_span(pool, memory, page) {
                        spans.push((start, end));
                    }
                    record = load(record + tp.page_next_at);
                }
                if stopped {
                    break;
                }
                let taken_head: usize = load(entry + tp.entry_taken_at);
                if taken_head != 0 {
                    if taken_inline_len < taken_inline.len() {
                        taken_inline[taken_inline_len] = taken_head;
                        taken_inline_len += 1;
                    } else {
                        taken_overflow.push(taken_head);
                    }
                }
                entry = load(entry + tp.entry_next_at);
            }
        }

        // Pass 2: walk only non-zero taken chains (plus `held.left`),
        // collecting retired pages and their mark-lowering CAS targets.
        if taken_inline_len != 0 || !taken_overflow.is_empty() || held.left.is_some() {
            freed.finish_inserts();
            let mut pages = 0usize;
            let mut walk_taken = |mut record: usize| -> bool {
                while record != 0 {
                    pages += 1;
                    if pages > most {
                        seen(WALK_STOPPED, 1);
                        return false;
                    }
                    // SAFETY: by the contract: `record` is a page record on the taken chain.
                    let memory: usize = unsafe { load(record + tp.page_memory_at) };
                    if memory != 0 && memory != held.kept && !freed.contains(memory) {
                        collect_retire_page(pool, memory, page, spans, retire_marks);
                    }
                    // SAFETY: by the contract: `page_next_taken_at` link.
                    record = unsafe { load(record + tp.page_next_taken_at) };
                }
                true
            };
            let mut ok = true;
            for &head in &taken_inline[..taken_inline_len] {
                if !walk_taken(head) {
                    ok = false;
                    break;
                }
            }
            if ok {
                for &head in &taken_overflow {
                    if !walk_taken(head) {
                        break;
                    }
                }
            }
            // The page kept at the keep-enqueue before, left since and not
            // released with this batch (its generation and cursor still match).
            if let Some((memory, cursor, epoch)) = held.left {
                collect_retire_left_page(pool, memory, cursor, epoch, spans, retire_marks);
            }
        }
        return;
    }
    // Even if `batch == 0`, handle `held.left` if present.
    if let Some((memory, cursor, epoch)) = held.left {
        collect_retire_left_page(pool, memory, cursor, epoch, spans, retire_marks);
    }
}

/// State needed to roll back a kept-page mark AND its matching `LAST_KEPT`
/// cursor if deferred staging fails on upload-memory OOM.
#[derive(Clone, Copy)]
struct KeptRollback {
    memory: usize,
    expected_new: u64,
    restore_old: u64,
    cmdbuf: usize,
    saved_value: (usize, usize, u32),
}

/// Partitions graphics-queue `enqueueing_lists` `[start, end)` spans so every
/// span strictly inside `TRANSIENT_POOL` `[pool_lo, pool_hi)` is coalesced and
/// submitted in ONE call to `submit_deferred` (`written_transient_batch`),
/// while any span outside `TRANSIENT_POOL` is submitted immediately (never
/// deferred). Lowers recorded `retire_marks` to offset `0` after submission,
/// and rolls back `kept_rollback` (both mark and `LAST_KEPT`) on failure.
fn flush_enqueue_transient_spans(
    pool: Option<&Pool>,
    raw_spans: &mut Vec<(usize, usize)>,
    immediate_spans: &mut Vec<(usize, usize)>,
    retire_marks: &mut Vec<(usize, u64, u32)>,
    kept_rollback: Option<KeptRollback>,
    submit_deferred: impl FnOnce(&[(usize, usize)], usize, usize) -> bool,
    submit_immediate: impl FnOnce(&[(usize, usize)], Event) -> bool,
) {
    immediate_spans.clear();
    let (pool_lo, pool_hi) = pool.map_or((0, 0), Pool::bounds);
    let has_pool = pool_lo < pool_hi;
    let mut write = 0usize;
    for read in 0..raw_spans.len() {
        let (start, end) = raw_spans[read];
        if end <= start {
            continue;
        }
        if has_pool && start >= pool_lo && end <= pool_hi {
            raw_spans[write] = (start, end);
            write += 1;
        } else {
            immediate_spans.push((start, end));
        }
    }
    raw_spans.truncate(write);

    let deferred_ok = if !raw_spans.is_empty() {
        coalesce_ranges(raw_spans);
        // `heapfeed::written_transient_batch` expects half-open `[start, end)` spans.
        let ok = submit_deferred(raw_spans.as_slice(), pool_lo, pool_hi);
        raw_spans.clear();
        ok
    } else {
        true
    };

    let imm_ok = if !immediate_spans.is_empty() {
        submit_coalesced_spans(immediate_spans, Event::TransientRelease, submit_immediate)
    } else {
        true
    };

    if let Some(pool) = pool {
        if let Some(rb) = kept_rollback {
            let in_pool = has_pool && rb.memory >= pool_lo && rb.memory.saturating_add(pool.page) <= pool_hi;
            let ok = if in_pool { deferred_ok } else { imm_ok };
            if !ok {
                if let Some(slot) = pool.mark(rb.memory) {
                    let _ = slot.compare_exchange(rb.expected_new, rb.restore_old, Ordering::AcqRel, Ordering::Acquire);
                }
                let mut last = LAST_KEPT[last_kept_shard(rb.cmdbuf)]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if let Some(pos) = last.iter().position(|&(k, v)| k == rb.cmdbuf && v == rb.saved_value) {
                    let (epoch, prev_off) = unpack_mark(rb.restore_old);
                    let restored_cursor = if prev_off == MARK_UNSET {
                        rb.memory.saturating_add(pool.page)
                    } else {
                        rb.memory.saturating_add((prev_off as usize).min(pool.page))
                    };
                    // Keep `rb.memory` tracked at its restored cursor so a subsequent
                    // page switch still retires the failed span via `held.left`.
                    last[pos].1 = (rb.memory, restored_cursor, epoch);
                }
            }
        }
        for &(memory, expected, epoch) in retire_marks.iter() {
            let in_pool = has_pool && memory >= pool_lo && memory.saturating_add(pool.page) <= pool_hi;
            let ok = if in_pool { deferred_ok } else { imm_ok };
            if ok && let Some(slot) = pool.mark(memory) {
                let _ = slot.compare_exchange(expected, pack_mark(epoch, 0), Ordering::AcqRel, Ordering::Acquire);
            }
        }
    }
    retire_marks.clear();
}

/// Computes the unsent `[memory, top)` span of a retired page and records its
/// `(memory, observed_raw, epoch)` CAS target in `marks` for lowering after
/// the batched upload succeeds.
fn collect_retire_page(
    pool: Option<&Pool>,
    memory: usize,
    page: usize,
    ranges: &mut Vec<(usize, usize)>,
    marks: &mut Vec<(usize, u64, u32)>,
) {
    if memory == 0 {
        return;
    }
    let end = memory + page;
    let slot = pool.and_then(|p| p.mark(memory));
    let observed = slot.map(|s| s.load(Ordering::Acquire));
    let top = match observed.map(unpack_mark) {
        None | Some((_, MARK_UNSET)) => end,
        Some((_, off)) if (off as usize) <= page => memory + off as usize,
        Some(_) => {
            seen(STALE_MARK, 1);
            end
        }
    };
    if top > memory {
        ranges.push((memory, top));
        if let Some(raw) = observed {
            let (epoch, _) = unpack_mark(raw);
            marks.push((memory, raw, epoch));
        }
    }
}

/// Computes the unsent `[memory, cursor)` span of a left kept page whose
/// `(saved_gen, cursor - memory)` still matches its pool slot.
fn collect_retire_left_page(
    pool: Option<&Pool>,
    memory: usize,
    cursor: usize,
    saved_gen: u32,
    ranges: &mut Vec<(usize, usize)>,
    marks: &mut Vec<(usize, u64, u32)>,
) {
    if cursor <= memory {
        return;
    }
    let Ok(off) = u32::try_from(cursor - memory) else {
        return;
    };
    let expected = pack_mark(saved_gen, off);
    let Some(slot) = pool.and_then(|p| p.mark(memory)) else {
        return;
    };
    if slot.load(Ordering::Acquire) == expected {
        ranges.push((memory, cursor));
        marks.push((memory, expected, saved_gen));
    }
}

/// Coalesces and submits `ranges` via `send`; lowers each recorded page mark
/// to offset `0` ONLY when `send` succeeds (preserving OOM retry semantics).
#[cfg(test)]
fn commit_retire_batch(
    pool: Option<&Pool>,
    ranges: &mut Vec<(usize, usize)>,
    marks: &mut Vec<(usize, u64, u32)>,
    send: impl FnOnce(&[(usize, usize)], Event) -> bool,
) {
    if submit_coalesced_spans(ranges, Event::TransientRetired, send)
        && let Some(pool) = pool
    {
        for &(memory, expected, epoch) in marks.iter() {
            if let Some(slot) = pool.mark(memory) {
                let _ = slot.compare_exchange(expected, pack_mark(epoch, 0), Ordering::AcqRel, Ordering::Acquire);
            }
        }
    }
    marks.clear();
}

/// One retired page at `memory`, `page` bytes: sends `[memory, top)` once and
/// lowers its mark offset to `0` (only when `send` succeeds) so [`release_page_span`]
/// skips re-uploading the same retired page when its slot refs later drop.
#[cfg(test)]
fn retire_page_with(pool: Option<&Pool>, memory: usize, page: usize, send: impl FnOnce(usize, usize, Event) -> bool) {
    let mut ranges = Vec::new();
    let mut marks = Vec::new();
    collect_retire_page(pool, memory, page, &mut ranges, &mut marks);
    commit_retire_batch(pool, &mut ranges, &mut marks, |batch, event| {
        debug_assert_eq!(batch.len(), 1);
        send(batch[0].0, batch[0].1, event)
    });
}

/// A page kept at the previous keep-enqueue (`(gen, cursor - memory)`), since
/// retired and not yet released: sends `[memory, cursor)` once and lowers its
/// mark offset to `0` (only when `send` succeeds) without ABA across lifetimes.
#[cfg(test)]
fn retire_left_page_with(
    pool: Option<&Pool>,
    memory: usize,
    cursor: usize,
    saved_gen: u32,
    send: impl FnOnce(usize, usize, Event) -> bool,
) {
    let mut ranges = Vec::new();
    let mut marks = Vec::new();
    collect_retire_left_page(pool, memory, cursor, saved_gen, &mut ranges, &mut marks);
    commit_retire_batch(pool, &mut ranges, &mut marks, |batch, event| {
        debug_assert_eq!(batch.len(), 1);
        send(batch[0].0, batch[0].1, event)
    });
}

/// Resets the released page's mark and returns its remaining unsent
/// `[memory, top)` span, or `None` if already fully uploaded.
fn release_page_span(pool: Option<&Pool>, memory: usize, page: usize) -> Option<(usize, usize)> {
    if memory == 0 {
        seen(OUTSIDE, 1);
        return None;
    }
    let end = memory + page;
    let prev_off = match pool.and_then(|p| p.release_reset(memory)) {
        Some(off) => off,
        None => {
            seen(OUTSIDE, 1);
            MARK_UNSET
        }
    };
    let top = match prev_off {
        MARK_UNSET => end,
        off if (off as usize) <= page => memory + off as usize,
        _ => {
            seen(STALE_MARK, 1);
            end
        }
    };
    (top > memory).then_some((memory, top))
}

#[cfg(test)]
fn release_page_with(pool: Option<&Pool>, memory: usize, page: usize, send: impl FnOnce(usize, usize, Event)) {
    if let Some((start, end)) = release_page_span(pool, memory, page) {
        send(start, end - start, Event::TransientRelease);
    }
}

/// A context's page state as it stands.
#[derive(Clone, Copy)]
struct PageState {
    /// The page record (0: no page), the page's memory and the cursor.
    record: usize,
    memory: usize,
    cursor: usize,
    /// The bytes left below the cursor.
    left: usize,
}

/// # Safety
/// `cmdbuf` is a context's page state, laid out as `t` says.
unsafe fn page_state(t: &HeapEvents, cmdbuf: usize) -> PageState {
    let tp = &t.transient;
    // SAFETY: by the contract; the record's memory read only when there is
    // a record.
    unsafe {
        let record: usize = load(cmdbuf + tp.page_at);
        PageState {
            record,
            memory: if record == 0 { 0 } else { load(record + tp.page_memory_at) },
            cursor: load(cmdbuf + tp.cursor_at),
            left: load::<u32>(cmdbuf + tp.left_at) as usize,
        }
    }
}

/// Where a cursor stands after the trim before a keep-enqueue.
fn trimmed(t: &HeapEvents, state: PageState) -> usize {
    state.cursor - (state.cursor % t.transient.trim).min(state.left)
}

/// Computes the unsent `[cursor, top)` span of `cmdbuf`'s kept page and moves
/// the page's mark to `cursor`, returning `(state, epoch, span, rollback_mark)`
/// where `rollback_mark = Some((memory, expected_new_raw, restore_old_raw))`
/// restores the mark via generation-checked CAS if deferred staging fails on OOM.
///
/// # Safety
/// As [`page_state`]; `t` is the table of the image at `image`.
#[allow(clippy::type_complexity)]
unsafe fn kept_span(
    t: &HeapEvents,
    image: usize,
    cmdbuf: usize,
) -> Option<(PageState, Option<u32>, Option<(usize, usize)>, Option<(usize, u64, u64)>)> {
    // SAFETY: by the contract.
    let state = unsafe { page_state(t, cmdbuf) };
    if state.record == 0 {
        return None;
    }
    let pool = MARKS.pool(t, image)?;
    let end = state.memory + pool.page;
    if state.memory == 0 || !(state.memory..=end).contains(&state.cursor) {
        seen(OUTSIDE, 1);
        return None;
    }
    let cursor_off = (state.cursor - state.memory) as u32;
    // A page outside the pool has no mark: its kicks and its release each
    // tell it whole.
    let (epoch, previous_off) = match pool.swap_offset(state.memory, cursor_off) {
        Some((epoch, prev)) => (Some(epoch), prev),
        None => {
            seen(OUTSIDE, 1);
            (None, MARK_UNSET)
        }
    };
    let top = match previous_off {
        MARK_UNSET => end,
        off if off >= cursor_off && (off as usize) <= pool.page => state.memory + off as usize,
        _ => {
            seen(STALE_MARK, 1);
            end
        }
    };
    let span = (top > state.cursor).then_some((state.cursor, top));
    let rollback = match (epoch, span) {
        (Some(epoch), Some(_)) => Some((state.memory, pack_mark(epoch, cursor_off), pack_mark(epoch, previous_off))),
        _ => None,
    };
    Some((state, epoch, span, rollback))
}

/// Immediate announcement of `cmdbuf`'s kept page (used by [`kicking_async`],
/// which MUST remain immediate because async compute kicks can be discarded
/// before `ExecuteCommandLists`).
///
/// # Safety
/// As [`page_state`]; `t` is the table of the image at `image`.
unsafe fn kept(t: &HeapEvents, image: usize, cmdbuf: usize) -> Option<(PageState, Option<u32>)> {
    // SAFETY: by the contract.
    let (state, epoch, span, _rollback) = unsafe { kept_span(t, image, cmdbuf) }?;
    if let Some((start, end)) = span {
        heapfeed::written(start, end - start, Event::TransientKick);
    }
    Some((state, epoch))
}

/// A keep-enqueue of the graphics queue running on this thread: its
/// context's page state, that state at the outer function's entry, and the
/// count of [`SEEN`] for the cursor's fall beyond the trim.
#[derive(Clone, Copy)]
struct Keeping {
    cmdbuf: usize,
    entry: PageState,
    below_trim: usize,
}

thread_local! {
    /// The keep-enqueue this thread is in, until the nested enqueue takes
    /// it or the outer function returns.
    static KEEPING: Cell<Option<Keeping>> = const { Cell::new(None) };
}

/// The note of a keep-enqueue, cleared when the outer function returns.
struct KeepNote(Option<Keeping>);

impl KeepNote {
    fn new(keeping: Keeping) -> Self {
        KeepNote(KEEPING.replace(Some(keeping)))
    }
}

impl Drop for KeepNote {
    fn drop(&mut self) {
        KEEPING.set(self.0);
    }
}

/// The note for a keep-enqueue of `cmdbuf` at the outer function's entry.
///
/// # Safety
/// As [`page_state`].
unsafe fn keep_note(t: &HeapEvents, cmdbuf: usize, below_trim: usize) -> KeepNote {
    // SAFETY: by the contract.
    KeepNote::new(Keeping { cmdbuf, entry: unsafe { page_state(t, cmdbuf) }, below_trim })
}

/// At the nested enqueue of a keep-enqueue on this thread (after the list
/// close and the trim, before anything is posted): collects the kept page's
/// `[cursor, top)` span into `spans` for single-lock deferred submission in
/// [`enqueueing_lists`], tracks `LAST_KEPT`, and returns what the context holds
/// for [`collect_enqueue_pages`].
///
/// # Safety
/// As [`kept_span`]; the note's page state is the title's, alive while the
/// outer function runs.
unsafe fn kept_at_enqueue(
    t: &HeapEvents,
    image: usize,
    keeping: Keeping,
    spans: &mut Vec<(usize, usize)>,
) -> (Held, Option<KeptRollback>) {
    // SAFETY: by the contract.
    let now = unsafe { kept_span(t, image, keeping.cmdbuf) };
    let mut last = LAST_KEPT[last_kept_shard(keeping.cmdbuf)]
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let Some((now, epoch, span, rollback)) = now else {
        if let Some(i) = last.iter().position(|&(k, _)| k == keeping.cmdbuf) {
            last.swap_remove(i);
        }
        return (Held::default(), None);
    };
    if let Some(span) = span {
        spans.push(span);
    }
    let (before, saved_value) = match epoch {
        Some(epoch) => {
            let value = (now.memory, now.cursor, epoch);
            let prev = if let Some(entry) = last.iter_mut().find(|(k, _)| *k == keeping.cmdbuf) {
                Some(std::mem::replace(&mut entry.1, value))
            } else {
                last.push((keeping.cmdbuf, value));
                None
            };
            (prev, Some(value))
        }
        None => (
            last.iter()
                .position(|&(k, _)| k == keeping.cmdbuf)
                .map(|i| last.swap_remove(i).1),
            None,
        ),
    };
    drop(last);
    if now.record == keeping.entry.record {
        let expected = trimmed(t, keeping.entry);
        if now.cursor < expected {
            seen(keeping.below_trim, (expected - now.cursor) as u64);
        }
    }
    let kept_rb = match (rollback, saved_value) {
        (Some((memory, expected_new, restore_old)), Some(saved_value)) => Some(KeptRollback {
            memory,
            expected_new,
            restore_old,
            cmdbuf: keeping.cmdbuf,
            saved_value,
        }),
        _ => None,
    };
    (Held { kept: now.memory, left: before.filter(|b| b.0 != now.memory) }, kept_rb)
}

/// In place of `frame_gpuqueue_enqueue_lists(batch, ...)`: collects every
/// graphics-queue transient span (`kept_at_enqueue` + freed release pages +
/// retired taken pages) into one coalesced batch and submits all in-pool
/// `TRANSIENT_POOL` spans in a single `written_transient_batch` call; then
/// runs the original function.
extern "system" fn enqueueing_lists(batch: usize, b: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_LISTS) };
    if !heapfeed::on() {
        return original(batch, b, c);
    }
    if let Some((t, image)) = TABLE.get() {
        let keeping = KEEPING.take();
        ENQUEUE_DEFERRED.with_borrow_mut(|spans| {
            ENQUEUE_IMMEDIATE.with_borrow_mut(|immediate| {
                RETIRE_MARKS.with_borrow_mut(|retire_marks| {
                    spans.clear();
                    immediate.clear();
                    retire_marks.clear();
                    // SAFETY: the context of the keep-enqueue this call is nested in,
                    // on this thread.
                    let (held, kept_rollback) = keeping.map_or_else(
                        || (Held::default(), None),
                        |keeping| unsafe { kept_at_enqueue(t, *image, keeping, spans) },
                    );
                    // SAFETY: the batch the title passed, alive for this call.
                    unsafe { collect_enqueue_pages(t, *image, batch, held, spans, retire_marks) };
                    let pool = MARKS.pool(t, *image);
                    flush_enqueue_transient_spans(
                        pool,
                        spans,
                        immediate,
                        retire_marks,
                        kept_rollback,
                        larp_gpu::heapfeed::written_transient_batch,
                        heapfeed::try_written_batch,
                    );
                });
            });
        });
    }
    original(batch, b, c)
}

/// In place of `frame_gpuqueue_enqueue_batch(queue, batch, ...)`: the
/// batch's freed pages are final; then the function.
extern "system" fn enqueueing_batch(queue: usize, batch: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch, c);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe { release_freed(t, *image, batch) };
    }
    original(queue, batch, c)
}

/// In place of `frame_gpuqueue_discard_batch_items_q(queue, batch)`: the
/// pages on the batch's freed chains go back to the free list unexecuted;
/// nothing goes up (no list reads them), and their marks are forgotten so
/// that none outlives the release. Then the function.
extern "system" fn discarding(queue: usize, batch: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(DISCARD_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe {
            walk_freed(t, *image, batch, |pool, memory, _| {
                if let Some(pool) = pool {
                    let _ = pool.release_reset(memory);
                }
            })
        };
    }
    original(queue, batch)
}

/// In place of `gctx_kick_q(cmdbuf, &token, ctx)`: the kick is noted on
/// this thread for the nested `frame_gpuqueue_enqueue_lists`, which
/// reports the kept page after the close and the trim; then the function.
extern "system" fn kicking(cmdbuf: usize, token: usize, ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK) };
    if !heapfeed::on() {
        return original(cmdbuf, token, ctx);
    }
    // SAFETY: the context's page state the title passed, alive for this
    // call.
    let _note = TABLE.get().map(|(t, _)| unsafe { keep_note(t, cmdbuf, KICK_BELOW_TRIM) });
    original(cmdbuf, token, ctx)
}

/// In place of `gctx_end_phase_submit(ctx)`: when the context's flag says
/// it enqueues, as [`kicking`] for its page state; then the function.
extern "system" fn phase_submitting(ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(END_PHASE_SUBMIT) };
    if !heapfeed::on() {
        return original(ctx);
    }
    let _note = TABLE.get().and_then(|(t, _)| {
        let tp = &t.transient;
        // SAFETY: the context the title passed, alive for this call: its
        // flag byte and its page state.
        unsafe {
            (load::<u8>(ctx + tp.submit_flag_at) == tp.submit_flag)
                .then(|| keep_note(t, ctx + tp.context_cmdbuf_at, END_PHASE_BELOW_TRIM))
        }
    });
    original(ctx)
}

/// In place of `cctx_kick_async_q(cmdbuf, &token, cctx)`: the kept page
/// from its cursor at entry is final (the batch may be enqueued on another
/// thread before the function returns); then the function, and if the
/// cursor fell beyond the trim meanwhile on the same page, those bytes too,
/// counted, with the mark lowered to the cursor.
extern "system" fn kicking_async(cmdbuf: usize, token: usize, cctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK_ASYNC) };
    if !heapfeed::on() {
        return original(cmdbuf, token, cctx);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(cmdbuf, token, cctx);
    };
    // SAFETY: the context's page state the title passed, alive for this
    // call and after it (its context's).
    let entry = unsafe { kept(t, *image, cmdbuf) };
    let result = original(cmdbuf, token, cctx);
    if let Some((entry, _)) = entry {
        // SAFETY: as above.
        let now = unsafe { page_state(t, cmdbuf) };
        let expected = trimmed(t, entry);
        if now.record == entry.record && now.cursor < expected {
            heapfeed::written(now.cursor, entry.cursor - now.cursor, Event::TransientKick);
            if now.cursor >= entry.memory
                && let Some(pool) = MARKS.pool(t, *image)
                && let Ok(off) = u32::try_from(now.cursor - entry.memory)
            {
                let _ = pool.swap_offset(entry.memory, off);
            }
            seen(ASYNC_KICK_ALLOCATED, (expected - now.cursor) as u64);
        }
    }
    result
}

/// A material's instances as its structures hold them now.
struct Instances {
    /// S, the handles H (0: none), the blocks n and the table's slots t.
    shader: usize,
    handles: usize,
    blocks: usize,
    slots: usize,
}

/// # Safety
/// `material` is 0 or a material the title passed, alive for the call, laid
/// out as `t` says.
unsafe fn instances(t: &HeapEvents, material: usize) -> Option<Instances> {
    let m = &t.materials;
    if material == 0 {
        return None;
    }
    // SAFETY: by the contract: P at +0, S at P+0, each read only when not 0.
    unsafe {
        let p: usize = load(material);
        if p == 0 {
            return None;
        }
        let shader: usize = load(p);
        if shader == 0 {
            return None;
        }
        Some(Instances {
            shader,
            handles: load(material + m.handles_at),
            blocks: usize::from(load::<u8>(shader + m.block_count_at)),
            slots: usize::from(load::<u8>(p + m.table_slots_at)),
        })
    }
}

/// Handle `i` of the instances (its pointer at +0).
fn handle(t: &HeapEvents, of: &Instances, i: usize) -> usize {
    of.handles + t.materials.handle * i
}

/// # Safety
/// `of` was read by [`instances`] with handles; handle `i` exists.
unsafe fn stamp(t: &HeapEvents, of: &Instances, i: usize) -> u64 {
    // SAFETY: by the contract.
    unsafe { load(handle(t, of, i) + t.materials.stamp_at) }
}

/// Block `k`'s instance is final.
///
/// # Safety
/// `of` was read by [`instances`] with handles.
unsafe fn block_written(t: &HeapEvents, of: &Instances, k: usize) {
    if k >= of.blocks {
        return;
    }
    // SAFETY: by the contract: handle k of n, and the shader's sizes (u16
    // each), read only when not 0.
    unsafe {
        let sizes: usize = load(of.shader + t.materials.block_sizes_at);
        if sizes == 0 {
            return;
        }
        let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
        let ptr: usize = load(handle(t, of, k));
        if ptr != 0 && size != 0 {
            heapfeed::written(ptr, size, Event::Material);
        }
    }
}

/// The setters of a material's instances in flight, which can be inside
/// their function while another thread binds that material
/// (`gbuf_material_set_cb_param_q`, `gbuf_material_set_texture_index_q`,
/// `gbuf_material_rebuild_texture_indices_q`), by the material each was
/// passed, one entry per setter. A setter that replaces a stamped instance
/// stores the new handle before it fills the new instance
/// (set_texture_index: handle @0x144F66A7D, copy of the old table
/// @0x144F66A8E, the slot @0x144F66A2D; rebuild: handle @0x14249A909, the
/// table @0x14249A929; set_cb_param: handle @0x144F969E6, the block
/// @0x144F96A0A), and one that finds the instance unstamped writes it in
/// place; neither holds anything against a bind. A bind in between binds
/// and stamps the handle as it then stands, and the bytes the bind's detour
/// took are of an instance still being written. The card reads them when
/// the list that bound them executes, which can come before the setter's
/// own announcement at its return; on the console the card reads memory at
/// that moment, long after the setter is done. So a bind whose material has
/// a setter in flight ends only when that setter's announcement is queued
/// ([`setters_done`]): what was queued for the bind is then complete, the
/// setter's copy taken after the bind's and applied after it. The setters
/// take only the pool's free-list lock (`xmem_matcb_pool_free_deferred`,
/// held by it and the deferred-free tick for a few stores, never across a
/// wait) and the current thread's allocator, and their detours the feed's
/// lock (never held across a wait); none of them waits for a recording
/// thread, and none calls a bind, so a waiting bind cannot hold up what it
/// waits for. The other two writers of the pool are not among them: every
/// caller found of the instances' creation
/// (`gbuf_material_cb_instances_create_q`) and of the copy of a parameter
/// (`gbuf_material_copy_param_q`, which takes texture slot references
/// before it runs the texture-index setter, itself counted) passes a
/// material placed, cloned or made in the same call.
struct Setters {
    /// Overflow list used only when all [`ACTIVE_SLOTS`] lock-free slots are
    /// occupied (or `material == 0`), plus the mutex paired with `done`.
    materials: Mutex<Vec<usize>>,
    done: Condvar,
}

static SETTERS: Setters = Setters { materials: Mutex::new(Vec::new()), done: Condvar::new() };

/// Fixed lock-free table of materials currently in a [`Setting`] guard.
/// `0` denotes an empty slot; `material == 0` or >32 concurrent setters spill
/// into `SETTERS.materials`.
const ACTIVE_SLOTS: usize = 32;
static ACTIVE_MATERIALS: [AtomicUsize; ACTIVE_SLOTS] = [const { AtomicUsize::new(0) }; ACTIVE_SLOTS];
/// Number of active setters currently spilled into `SETTERS.materials`.
static OVERFLOW_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Number of binder threads currently waiting in [`setters_done_with`].
static WAITERS: AtomicUsize = AtomicUsize::new(0);

/// How many setters are currently in flight: read by every bind with no lock,
/// so that binds check [`ACTIVE_MATERIALS`] only while some setter is in flight.
static SETTING: AtomicUsize = AtomicUsize::new(0);

/// A setter of the material's instances in flight on this thread, from
/// before its function to after its announcement.
struct Setting {
    material: usize,
    slot: Option<usize>,
}

/// Reader half of the local `SeqCst` Dekker barrier in [`material_binding`]:
/// orders the title's stamp stores before loading [`SETTING`] without
/// triggering process-wide kernel IPIs.
#[inline]
fn bind_sees_setting() -> bool {
    fence(Ordering::SeqCst);
    SETTING.load(Ordering::Acquire) != 0
}

impl Setting {
    /// Entered before the title's function: publishes `material` into the
    /// lock-free table (or overflow mutex if full), then increments [`SETTING`]
    /// with `SeqCst` (`LOCK XADD`, already a full barrier on x86-64) so the
    /// setter is visible before any store or load of the function, pairing with
    /// [`bind_sees_setting`] as a symmetric `SeqCst` Dekker barrier.
    fn new(material: usize) -> Self {
        let mut claimed = None;
        if material != 0 {
            let start = (material >> 4) & (ACTIVE_SLOTS - 1);
            for offset in 0..ACTIVE_SLOTS {
                let idx = (start + offset) & (ACTIVE_SLOTS - 1);
                if ACTIVE_MATERIALS[idx]
                    .compare_exchange(0, material, Ordering::Release, Ordering::Relaxed)
                    .is_ok()
                {
                    claimed = Some(idx);
                    break;
                }
            }
        }
        if claimed.is_none() {
            let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
            materials.push(material);
            OVERFLOW_COUNT.fetch_add(1, Ordering::Release);
        }
        SETTING.fetch_add(1, Ordering::SeqCst);
        Setting { material, slot: claimed }
    }
}

impl Drop for Setting {
    /// Left after the setter's announcement is queued.
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            // `SeqCst` store paired with the waiter's `WAITERS` RMW + `SeqCst`
            // fence (store-buffer pattern): either this load of `WAITERS`
            // sees the waiter, or the waiter's re-check sees the slot cleared.
            ACTIVE_MATERIALS[idx].store(0, Ordering::SeqCst);
            SETTING.fetch_sub(1, Ordering::SeqCst);
            if WAITERS.load(Ordering::SeqCst) != 0 {
                // Acquire and release `SETTERS.materials` before notifying so
                // a waiter that observed `ACTIVE_MATERIALS[idx] == material`
                // under the lock has entered `Condvar::wait` (no lost wakeup).
                let guard = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
                drop(guard);
                SETTERS.done.notify_all();
            }
        } else {
            let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(i) = materials.iter().position(|&m| m == self.material) {
                materials.swap_remove(i);
            }
            OVERFLOW_COUNT.fetch_sub(1, Ordering::Release);
            SETTING.fetch_sub(1, Ordering::SeqCst);
            let notify = WAITERS.load(Ordering::SeqCst) != 0;
            drop(materials);
            if notify {
                SETTERS.done.notify_all();
            }
        }
    }
}

#[inline]
fn active_has_lockfree(material: usize) -> bool {
    if material != 0 {
        for slot in &ACTIVE_MATERIALS {
            if slot.load(Ordering::Acquire) == material {
                return true;
            }
        }
    }
    OVERFLOW_COUNT.load(Ordering::Acquire) != 0
}

#[inline]
fn active_has_locked(material: usize, overflow: &[usize]) -> bool {
    (material != 0 && ACTIVE_MATERIALS.iter().any(|s| s.load(Ordering::Acquire) == material))
        || overflow.contains(&material)
}

struct WaiterGuard;

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        WAITERS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// At the end of a bind of `material`, with a setter in flight somewhere:
/// waits until no setter of `material` is (its announcement is queued).
fn setters_done(material: usize) {
    setters_done_with(material, || {});
}

#[inline]
fn setters_done_with(material: usize, on_wait: impl FnOnce()) {
    seen(BIND_WHILE_SETTING, 1);
    if !active_has_lockfree(material) {
        return;
    }
    let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
    if !active_has_locked(material, &materials) {
        return;
    }
    seen(BIND_WAITED, 1);
    WAITERS.fetch_add(1, Ordering::SeqCst);
    fence(Ordering::SeqCst);
    let _waiter = WaiterGuard;
    // Re-check after publishing `WAITERS` (Dekker with `Setting::drop`).
    if !active_has_locked(material, &materials) {
        return;
    }
    on_wait();
    while active_has_locked(material, &materials) {
        materials = SETTERS.done.wait(materials).unwrap_or_else(PoisonError::into_inner);
    }
}

/// Stack-backed batch collector for material instance ranges (`<= 16` ranges
/// stay on the stack with zero heap allocation).
struct MaterialBatch {
    inline: [(usize, usize); 16],
    len: usize,
    spilled: Vec<(usize, usize)>,
}

impl MaterialBatch {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); 16], len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, ptr: usize, size: usize) {
        if ptr == 0 || size == 0 {
            return;
        }
        if self.spilled.is_empty() && self.len < self.inline.len() {
            self.inline[self.len] = (ptr, size);
            self.len += 1;
        } else {
            if self.spilled.is_empty() {
                self.spilled.extend_from_slice(&self.inline[..self.len]);
                self.len = 0;
            }
            self.spilled.push((ptr, size));
        }
    }

    #[inline]
    fn flush(&self) {
        let slice = if self.spilled.is_empty() { &self.inline[..self.len] } else { self.spilled.as_slice() };
        if !slice.is_empty() {
            heapfeed::written_batch(slice, Event::Material);
        }
    }
}

/// The instances of the material at `material`, as its writer left them.
fn material_written(material: usize, blocks: bool, table: bool) {
    let Some((t, _)) = TABLE.get() else {
        return;
    };
    // SAFETY: the material the title passed to the writer, alive at its
    // return; the handles read only when not 0.
    unsafe {
        let Some(of) = instances(t, material).filter(|of| of.handles != 0) else {
            return;
        };
        let mut batch = MaterialBatch::new();
        if blocks && of.blocks != 0 {
            let sizes: usize = load(of.shader + t.materials.block_sizes_at);
            if sizes != 0 {
                for k in 0..of.blocks {
                    let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
                    let ptr: usize = load(handle(t, &of, k));
                    batch.push(ptr, size);
                }
            }
        }
        if table && of.slots != 0 {
            let ptr: usize = load(handle(t, &of, of.blocks));
            batch.push(ptr, t.materials.table_slot * of.slots);
        }
        batch.flush();
    }
}

/// In place of `gbuf_material_cb_instances_create_q(material)`: the
/// function, then every block and the table.
extern "system" fn material_created(material: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(MATERIAL_CREATE) };
    if !heapfeed::on() {
        return original(material);
    }
    let result = original(material);
    material_written(material, true, true);
    result
}

/// In place of `gbuf_material_set_cb_param_q(material, param, source,
/// size)`: the function, then the parameter's block (its handle read after
/// the function, which may have replaced it); parameter 0 writes nothing.
/// A setter in flight ([`Setting`]) from before the function to after the
/// block.
extern "system" fn material_param_set(material: usize, param: usize, source: usize, size: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_SET_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, size);
    }
    let _setting = Setting::new(material);
    let result = original(material, param, source, size);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0) and the block it
        // names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let k = load::<u16>(params + m.param_stride * (param - 1) + m.param_block_at);
                    block_written(t, &of, usize::from(k));
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_copy_param_q(material, param, source, source
/// param)`: the function, then, for a constant parameter, its block, which
/// the function wrote whole in place whatever the instance's stamp.
extern "system" fn material_param_copied(material: usize, param: usize, source: usize, source_param: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_COPY_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, source_param);
    }
    let result = original(material, param, source, source_param);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0), the parameter's
        // kind and the block it names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let record = params + m.param_stride * (param - 1);
                    if load::<u8>(record + m.param_kind_at) == m.param_constant {
                        block_written(t, &of, usize::from(load::<u16>(record + m.param_block_at)));
                    }
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_set_texture_index_q(material, slot)`: the
/// function, then the table; its value passed back. A setter in flight
/// ([`Setting`]) from before the function to after the table.
extern "system" fn material_texture_set(material: usize, slot: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(MATERIAL_SET_TEXTURE) };
    if !heapfeed::on() {
        return original(material, slot);
    }
    let setting = Setting::new(material);
    let result = original(material, slot);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_rebuild_texture_indices_q(material)`: the
/// function, then the table. A setter in flight ([`Setting`]) from before
/// the function to after the table.
extern "system" fn material_textures_rebuilt(material: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(MATERIAL_REBUILD_TEXTURES) };
    if !heapfeed::on() {
        return original(material);
    }
    let setting = Setting::new(material);
    let result = original(material);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_bind_instances_q(material, ctx, descriptor)`:
/// each handle the descriptor names whose stamp is 0 (bound for the first
/// time since it was written; a later writer of a stamped handle replaces
/// it) is final; then the function, which reads the handles again, binds
/// and stamps them all; then, while a setter of the material is in flight,
/// the wait for its announcement ([`setters_done`]). The function's stamps
/// and the load of [`SETTING`] are kept in order by a full `SeqCst` fence
/// ([`bind_sees_setting`], paired with [`Setting::new`]): a setter that the
/// load does not see had not entered when the stamps were stored, so its
/// stamp test finds them and it writes a new instance this bind did not
/// name; one that published a handle this bind read had entered before
/// (the title's stores and loads keep their order on x86-64, and the entry
/// is a locked instruction plus `SeqCst` fence). Once per draw: a load per
/// named handle when there is nothing to copy, the local fence, and a load
/// of the count.
extern "system" fn material_binding(material: usize, ctx: usize, descriptor: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(MATERIAL_BIND) };
    if !heapfeed::on() || descriptor == 0 {
        return original(material, ctx, descriptor);
    }
    if let Some((t, _)) = TABLE.get() {
        let m = &t.materials;
        // SAFETY: the material and the descriptor the title passed, alive
        // for this call: the descriptor's bytes as the table lays them out,
        // the handles it names (which the function stamps).
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let mut batch = MaterialBatch::new();
                let root: u8 = load(descriptor + m.bind_root_at);
                let view: u8 = load(descriptor + m.bind_view_at);
                if (root != m.no_root_constant || view != 0) && of.slots != 0 {
                    #[cfg(feature = "diagnostics")]
                    table_looked(larp_hle::tableslots::BIND, material, &of);
                    if stamp(t, &of, of.blocks) == 0 {
                        let ptr: usize = load(handle(t, &of, of.blocks));
                        batch.push(ptr, m.table_slot * of.slots);
                    }
                }
                let textures = usize::from(load::<u8>(descriptor + m.bind_textures_at));
                let blocks_at = descriptor + m.bind_textures_at + 1 + textures;
                let named = usize::from(load::<u8>(blocks_at));
                let mut sizes_cache: Option<usize> = None;
                for j in 0..named {
                    let k = usize::from(load::<u8>(blocks_at + 1 + j));
                    if k < of.blocks && stamp(t, &of, k) == 0 {
                        let sizes = *sizes_cache.get_or_insert_with(|| load(of.shader + m.block_sizes_at));
                        if sizes != 0 {
                            let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
                            let ptr: usize = load(handle(t, &of, k));
                            batch.push(ptr, size);
                        }
                    }
                }
                batch.flush();
            }
        }
    }
    let result = original(material, ctx, descriptor);
    if bind_sees_setting() {
        setters_done(material);
    }
    result
}

/// Diagnostics: the title names the texture-index table of `material` for
/// the card at `place`; its slots as they stand are counted by what each
/// names (`larp_gpu` `tableslots`).
///
/// # Safety
/// `of` was read by [`instances`] of `material` with handles.
#[cfg(feature = "diagnostics")]
unsafe fn table_looked(place: usize, material: usize, of: &Instances) {
    let Some((t, image)) = TABLE.get() else {
        return;
    };
    if of.slots == 0 {
        return;
    }
    // SAFETY: by the contract: with slots the table's handle is H[n], and
    // its instance holds that many slots; the title's global.
    unsafe {
        let ptr: usize = load(handle(t, of, of.blocks));
        if ptr == 0 {
            return;
        }
        let base: u64 = global(image + t.materials.view_index_base);
        let mut slots = [0u32; 256];
        for (i, slot) in slots[..of.slots].iter_mut().enumerate() {
            *slot = load(ptr + t.materials.table_slot * i);
        }
        larp_hle::tableslots::table(place, material, ptr, base, &slots[..of.slots]);
    }
}

/// Diagnostics, in place of the hit records' builder `sub_144EE0570`: the
/// function, then the material's table when the record names it.
#[cfg(feature = "diagnostics")]
extern "system" fn hit_record_built(geometry: usize, record: usize, a3: usize, a4: usize, a5: usize, a6: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize, usize, usize) -> u64 = unsafe { original(HIT_RECORD) };
    let result = original(geometry, record, a3, a4, a5, a6);
    if let Some((t, _)) = TABLE.get()
        && geometry != 0
        && record != 0
    {
        // SAFETY: the geometry and the record the title passed, alive for
        // this call; the material at the geometry's +0, as the function
        // read it.
        unsafe {
            if load::<u32>(record + t.hit_table_at) != 0 {
                let material: usize = load(geometry);
                if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                    table_looked(larp_hle::tableslots::HIT, material, &of);
                }
            }
        }
    }
    result
}

/// In place of `gpupool_record48_rebuild_q(set)`: whether it writes a
/// record is read at entry; then the function, and the record it wrote, by
/// the index it returns (passed back).
extern "system" fn record_rebuilt(set: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(RECORD_REBUILD) };
    if !heapfeed::on() {
        return original(set);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(set);
    };
    let r = &t.record_pool;
    // SAFETY: the set the title passed, alive for this call.
    let writes = set != 0 && unsafe { load::<i64>(set + r.rebuild_at) } < 0;
    let result = original(set);
    if writes {
        // SAFETY: the title's global, the pool's descriptor (read only when
        // not 0): its records' base and stride.
        unsafe {
            let pool: usize = global(image + r.pool);
            if pool != 0 {
                let records: usize = load(pool + r.records_at);
                let stride = load::<u32>(pool + r.stride_at) as usize;
                let index = (result & r.index_mask) as usize;
                if records != 0 {
                    heapfeed::written(records + index * stride, r.record, Event::RecordPool);
                }
            }
        }
    }
    result
}

/// In place of `drawpacket_build(item, model, a, b, e)` (the fifth on the
/// stack, passed on there): ensures unified CCD1 placement (`masks().background`),
/// accumulates every `written_back` range announced during the call plus the
/// item's 92-byte draw record into the active per-thread batch (nesting inside
/// [`drawpacket_chunk_a`] / [`drawpacket_chunk_b`] or flushing directly on
/// standalone calls).
extern "system" fn drawpacket_built(item: usize, model: usize, a: u64, b: u64, e: u64) -> u64 {
    ensure_drawpacket_worker_placed();
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, u64, u64, u64) -> u64 = unsafe { original(DRAWPACKET_BUILD) };
    if !heapfeed::on() {
        return original(item, model, a, b, e);
    }
    let _batch = DrawPacketScope::enter();
    let result = original(item, model, a, b, e);
    if item != 0
        && let Some((t, _)) = TABLE.get()
    {
        // SAFETY: the item the title passed; its caller uses it after the
        // call, so it is alive at the return.
        let record: usize = unsafe { load(item + t.draw_record_at) };
        if record != 0 && !drawpacket_try_accumulate(record, t.draw_record) {
            heapfeed::written(record, t.draw_record, Event::WriteBack);
        }
    }
    result
}

/// In place of the first parallel DrawPacket chunk builder
/// (`0x4EB_1340(ctx, start_idx, end_idx)`): offloads the DrawPacket worker
/// once onto CCD1 and hoists [`DrawPacketScope`] around the entire chunk so
/// `heapfeed::written_batch` flushes per chunk (~40/frame) instead of per draw
/// (~8,000/frame).
extern "system" fn drawpacket_chunk_a(ctx: usize, start_idx: u32, end_idx: u32) -> u64 {
    ensure_drawpacket_worker_placed();
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, u32, u32) -> u64 = unsafe { original(DRAWPACKET_CHUNK_A) };
    if !heapfeed::on() {
        return original(ctx, start_idx, end_idx);
    }
    let _batch = DrawPacketScope::enter();
    original(ctx, start_idx, end_idx)
}

/// In place of the second parallel DrawPacket chunk builder
/// (`0x556_3920(ctx, start_idx, end_idx)`): same one-time CCD1 worker offload
/// and chunk-level [`DrawPacketScope`] hoist as [`drawpacket_chunk_a`].
extern "system" fn drawpacket_chunk_b(ctx: usize, start_idx: u32, end_idx: u32) -> u64 {
    ensure_drawpacket_worker_placed();
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, u32, u32) -> u64 = unsafe { original(DRAWPACKET_CHUNK_B) };
    if !heapfeed::on() {
        return original(ctx, start_idx, end_idx);
    }
    let _batch = DrawPacketScope::enter();
    original(ctx, start_idx, end_idx)
}

/// The drawpacket item of `entity` for `view` with sub-item 0, as the
/// title's `pass_entity_view_item_find(entity, view, 0)` finds it; 0 if it
/// has none.
///
/// # Safety
/// `entity` is an entity the title's list for the view names, alive while
/// the view's finish job runs, laid out as `t` says.
unsafe fn view_item(t: &HeapEvents, entity: usize, view: u32) -> usize {
    let v = &t.view_items;
    // SAFETY: by the contract: the entity's count of items and their
    // addresses, each item's key read only when the address is not 0.
    unsafe {
        let count = (load::<u32>(entity + v.item_count_at) as usize).min(v.items_most);
        for i in 0..count {
            let item: usize = load(entity + v.items_at + size_of::<u64>() * i);
            if item == 0 {
                continue;
            }
            let key: u32 = load(item + v.item_key_at);
            if key >> v.view_shift == view && (key >> v.sub_shift) & v.sub_mask == 0 {
                return item;
            }
        }
    }
    0
}

/// The key of `object` in the frame's instance map as the finish job forms
/// it, with the pool index `pool` (the object's own, or another for the
/// test below); `None` when the pool has no descriptor (the job would fault
/// there, it does not turn).
///
/// # Safety
/// `object` is 0 or an object the view's list names, laid out as `v` says,
/// in an image at `image`.
unsafe fn instance_key(v: &ViewItems, image: usize, object: usize, pool: usize) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    // SAFETY: by the contract: the pools' table is the title's, each
    // descriptor's fields read only when it is not 0.
    unsafe {
        let descriptor: usize = global(image + v.pools + size_of::<u64>() * (pool & 0x1F));
        if descriptor == 0 {
            return None;
        }
        let base: usize = load(descriptor);
        let stride = load::<u32>(descriptor + v.pool_stride_at) as usize;
        let generations: usize = load(descriptor + v.pool_generations_at);
        if stride == 0 || generations == 0 || object < base {
            return None;
        }
        let index = ((object - base) / stride) as u32 & 0x1FFFF;
        let generation: u32 = load(generations + size_of::<u32>() * index as usize);
        Some(index | (pool as u32 & 0x1F) << 17 | (generation << 5) & 0xFFC0_0000)
    }
}

/// Probes a SwissTable group array `(groups_n, groups)` with stride `map_group`
/// for `key` (a group with an empty control byte `0x80` ends the search).
///
/// # Safety
/// When `groups_n` is a non-zero power of two and `groups != 0`, `groups`
/// points to `groups_n` readable groups of `map_group` bytes each, with 16
/// control bytes followed by 16 8-byte slots per group.
unsafe fn map_holds_in(groups_n: u32, groups: usize, map_group: usize, key: u32) -> bool {
    if groups_n == 0 || groups == 0 || !groups_n.is_power_of_two() {
        return false;
    }
    let mut h = key ^ key >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    let tag = (h & 0x7F) as u8;
    let mut group = (h >> 7) & (groups_n - 1);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: baseline SSE2 on x86-64; each group starts with 16 readable control bytes.
    unsafe {
        use std::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
        let v_tag = _mm_set1_epi8(tag as i8);
        let v_empty = _mm_set1_epi8(0x80u8 as i8);
        for _ in 0..groups_n {
            let at = groups + map_group * group as usize;
            let ctrl = _mm_loadu_si128(at as *const __m128i);
            let mut matches = _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, v_tag)) as u32;
            while matches != 0 {
                let i = matches.trailing_zeros() as usize;
                if load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                matches &= matches - 1;
            }
            if _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, v_empty)) != 0 {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: by the contract, each group read inside `groups_n`.
    unsafe {
        for _ in 0..groups_n {
            let at = groups + map_group * group as usize;
            let mut empty = false;
            for i in 0..16 {
                let control: u8 = load(at + i);
                if control == tag && load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                empty |= control == 0x80;
            }
            if empty {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
}

/// Whether the frame's instance map holds `key`, probed as its inserter
/// probes it (a group with an empty control byte ends the search).
///
/// # Safety
/// The map's globals are the title's, as `v` says, in an image at `image`.
unsafe fn map_holds(v: &ViewItems, image: usize, key: u32) -> bool {
    // SAFETY: by the contract: the map's count and groups, each group read
    // only inside the count.
    unsafe {
        let groups_n = global::<u32>(image + v.map);
        let groups: usize = global(image + v.map + size_of::<u64>());
        map_holds_in(groups_n, groups, v.map_group, key)
    }
}

/// Cached pool descriptor for [`without_unheld`]: avoids repeated volatile
/// global reads and 64-bit integer divisions per entity.
#[derive(Clone, Copy)]
struct CachedPool {
    /// `0` = uncached, `1` = invalid/missing, `2` = power-of-two stride, `3` = reciprocal mulhi.
    state: u8,
    shift: u8,
    base: usize,
    stride: usize,
    generations: usize,
    /// `ceil(2^64 / stride)` for exact `((diff as u128 * inv as u128) >> 64)` when `diff <= u32::MAX`.
    inv: u64,
}

impl CachedPool {
    const UNCACHED: Self = Self {
        state: 0,
        shift: 0,
        base: 0,
        stride: 0,
        generations: 0,
        inv: 0,
    };

    #[inline]
    fn from_parts(base: usize, stride: u32, generations: usize) -> Self {
        if stride == 0 || generations == 0 {
            return Self {
                state: 1,
                ..Self::UNCACHED
            };
        }
        if stride.is_power_of_two() {
            Self {
                state: 2,
                shift: stride.trailing_zeros() as u8,
                base,
                stride: stride as usize,
                generations,
                inv: 0,
            }
        } else {
            // Non-power-of-two `stride >= 3`: `ceil(2^64 / stride) = u64::MAX / stride + 1`.
            // For every `diff <= u32::MAX`: `diff * (stride - 1) <= (2^32 - 1)^2 < 2^64`,
            // so `((diff as u128 * inv as u128) >> 64)` equals `diff / stride` exactly.
            let inv = (u64::MAX / u64::from(stride)) + 1;
            Self {
                state: 3,
                shift: 0,
                base,
                stride: stride as usize,
                generations,
                inv,
            }
        }
    }

    #[inline]
    fn div_stride(&self, diff: usize) -> usize {
        if self.state == 2 {
            diff >> self.shift
        } else if diff <= u32::MAX as usize {
            (((diff as u128) * (self.inv as u128)) >> 64) as usize
        } else {
            diff / self.stride
        }
    }
}

/// Computes `instance_key` using a lazily populated local cache of the 32 pool
/// descriptors so each pool's globals and reciprocal are computed at most once
/// per [`without_unheld`] call.
///
/// # Safety
/// Same contract as [`instance_key`].
#[inline]
unsafe fn instance_key_cached(
    v: &ViewItems,
    image: usize,
    pools: &mut [CachedPool; 32],
    object: usize,
    pool: usize,
) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    let idx = pool & 0x1F;
    let cached = &mut pools[idx];
    if cached.state == 0 {
        // SAFETY: by contract, reads the title's pool descriptor once per view.
        unsafe {
            let descriptor: usize = global(image + v.pools + size_of::<u64>() * idx);
            *cached = if descriptor == 0 {
                CachedPool {
                    state: 1,
                    ..CachedPool::UNCACHED
                }
            } else {
                let base: usize = load(descriptor);
                let stride = load::<u32>(descriptor + v.pool_stride_at);
                let generations: usize = load(descriptor + v.pool_generations_at);
                CachedPool::from_parts(base, stride, generations)
            };
        }
    }
    if cached.state == 1 || object < cached.base {
        return None;
    }
    let index = cached.div_stride(object - cached.base) as u32 & 0x1FFFF;
    // SAFETY: `generations` is the pool's generation table and `index` is in range.
    let generation: u32 = unsafe { load(cached.generations + size_of::<u32>() * index as usize) };
    Some(index | (idx as u32) << 17 | (generation << 5) & 0xFFC0_0000)
}

/// Sorts and merges overlapping or adjacent `[start, end)` byte ranges in place.
fn coalesce_ranges(ranges: &mut Vec<(usize, usize)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|&(start, _)| start);
    let mut write = 0;
    for read in 1..ranges.len() {
        let (start, end) = ranges[read];
        if start <= ranges[write].1 {
            if end > ranges[write].1 {
                ranges[write].1 = end;
            }
        } else {
            write += 1;
            ranges[write] = (start, end);
        }
    }
    ranges.truncate(write + 1);
}

thread_local! {
    /// Reusable per-thread scratch buffer for coalescing [`view_finished`] LOD
    /// instance-list spans before submitting them to `heapfeed`.
    static VIEW_RANGES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

/// How often the finish job was spared an object its map does not hold.
static UNHELD: AtomicU64 = AtomicU64::new(0);

/// Calls the finish job `original` for `vis`, but first asks the frame's
/// instance map for every object of the view's list as the job will: the
/// job's own probe has no end, so one object the map does not hold keeps it
/// turning and the frame never begins (the stall reporter's "no frame
/// begun", then the title's watchdog). Such entries are left out of the
/// list the job reads (a list of our own, the title's put back at the
/// return), so their objects are not drawn in this view this frame, and
/// each case is told with what the map and the object say. Costs a hash
/// probe per entry; the list is untouched when every object is held.
///
/// # Safety
/// `vis` is the view the title passed to its finish job, at the job's entry.
unsafe fn without_unheld(vis: usize, original: extern "system" fn(usize) -> u64) -> u64 {
    let Some(&(ref t, image)) = TABLE.get() else {
        return original(vis);
    };
    let v = &t.view_items;
    if vis == 0 || v.map == 0 {
        return original(vis);
    }
    // SAFETY: the view the title passed and its list, which only its job
    // reads while it runs; each entry, object and entity as the job reads
    // them; the list's globals written back before the return.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return original(vis);
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 || count == 0 || count > WALK_GUARD {
            return original(vis);
        }
        let groups_n = global::<u32>(image + v.map);
        let groups: usize = global(image + v.map + size_of::<u64>());
        let mut pools = [CachedPool::UNCACHED; 32];
        let mut unheld = |i: usize| -> Option<(usize, u32, usize)> {
            let entry = entries + v.entry * i;
            let entity: usize = load(entry + v.entry_entity_at);
            if entity != 0 && load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                return None;
            }
            let object: usize = load(entry + v.entry_object_at);
            let pool = if object == 0 { 0 } else { load::<u8>(object + v.pool_at) as usize };
            let key = instance_key_cached(v, image, &mut pools, object, pool)?;
            (!map_holds_in(groups_n, groups, v.map_group, key)).then_some((object, key, pool))
        };
        let Some(first) = (0..count).find(|&i| unheld(i).is_some()) else {
            return original(vis);
        };
        // Eight-byte words, as aligned as the title's entries.
        let words = v.entry / size_of::<u64>();
        let mut kept: Vec<u64> = Vec::with_capacity(count * words);
        let mut left = 0;
        for i in 0..count {
            let entry = entries + v.entry * i;
            if i >= first
                && let Some((object, key, pool)) = unheld(i)
            {
                left += 1;
                let n = UNHELD.fetch_add(1, Ordering::Relaxed);
                if n < 32 || n.is_power_of_two() {
                    let entity: usize = load(entry + v.entry_entity_at);
                    // The test of the bulk inserter, which takes the pool's
                    // index from a 4-bit field: does the map hold the object
                    // under the index's low four bits?
                    let low = instance_key(v, image, object, pool & 0xF).is_some_and(|k| map_holds(v, image, k));
                    tracing::warn!(
                        "view finish: the frame's instance map does not hold the object of entry {i} of view \
                         {view}'s {count} (object {object:#x}, pool {pool}, key {key:#010x}, entity \
                         {entity:#x}, has an item: {}); held under pool {}: {low}; map {} groups, {} entries; \
                         left out so the finish job does not turn for ever (case {})",
                        view_item(t, entity, view as u32) != 0,
                        pool & 0xF,
                        global::<u32>(image + v.map),
                        global::<u32>(image + v.map + 4),
                        n + 1,
                    );
                }
                continue;
            }
            kept.extend_from_slice(std::slice::from_raw_parts(entry as *const u64, words));
        }
        let entries_at = (list + v.entries_at) as *mut usize;
        let count_at = (list + v.count_at) as *mut u32;
        entries_at.write_volatile(kept.as_ptr() as usize);
        count_at.write_volatile((count - left) as u32);
        let result = original(vis);
        entries_at.write_volatile(entries);
        count_at.write_volatile(count as u32);
        result
    }
}

/// In place of `frameheap_view_finish_fill_items(vis)`: the function, then
/// the per-LOD instance lists of the items it filled, final now: the items
/// of the view's CPU-path entities, each list whole (as many entries as the
/// item's draw record says; the function fills a part).
extern "system" fn view_finished(vis: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(VIEW_FINISH) };
    // SAFETY: the view the title passed, at the entry of its finish job.
    let result = unsafe { without_unheld(vis, original) };
    if !heapfeed::on() {
        return result;
    }
    let Some((t, image)) = TABLE.get() else {
        return result;
    };
    if vis == 0 {
        return result;
    }
    let v = &t.view_items;
    // SAFETY: the view the title passed, alive at the return (its finish
    // job goes on with it); the view's list of CPU-path instances, which the
    // function has just walked and no other thread changes while the view's
    // job runs; each entity and item as the function read them.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return result;
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 {
            return result;
        }
        // Collect all LOD instance-list spans into a reusable TLS buffer, sort
        // and coalesce adjacent/overlapping ranges, then submit once per span.
        VIEW_RANGES.with_borrow_mut(|ranges| {
            ranges.clear();
            // Consecutive entries of one entity are the rule: its item is told
            // once.
            let (mut last, mut told) = (0, 0);
            for i in 0..count.min(WALK_GUARD) {
                let entity: usize = load(entries + v.entry * i + v.entry_entity_at);
                if entity == 0 || entity == last || load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                    continue;
                }
                last = entity;
                let item = view_item(t, entity, view as u32);
                if item == 0 || item == told {
                    continue;
                }
                told = item;
                let record: usize = load(item + t.draw_record_at);
                if record == 0 {
                    continue;
                }
                let bytes = load::<u32>(record + v.record_count_at) as usize * v.list_entry;
                if bytes == 0 {
                    continue;
                }
                for lod in 0..v.lods {
                    let lod_list: usize = load(item + v.lod_lists_at + size_of::<u64>() * lod);
                    if lod_list != 0 {
                        let end = lod_list.saturating_add(bytes);
                        if end > lod_list {
                            ranges.push((lod_list, end));
                        }
                    }
                }
            }
            coalesce_ranges(ranges);
            for r in ranges.iter_mut() {
                r.1 -= r.0;
            }
            heapfeed::written_batch(ranges, Event::InstanceLists);
        });
        if count > WALK_GUARD {
            seen(WALK_STOPPED, 1);
        }
    }
    result
}

/// Detours the title's statements that a range of its graphics heap is
/// written, in the image at `base`, if it is a build we have them for, and
/// tells the feed when all are in (`larp_gpu::heapfeed::hooked`):
/// without all of them the heap is not fed (its buffers have host copies
/// of their own). Call before the title runs.
pub fn heap_events(blake3_hex: &str, base: usize) {
    let Some(events) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.heap_events) else {
        tracing::warn!("hook: none for this build (heap events); the graphics heap is not fed");
        return;
    };
    let _ = TABLE.set((events, base));
    let e = &events;
    // The enqueues and the discard first, which take what the kicks note
    // and mark; the flip before the write-back, whose marks it takes. Until
    // the feed is told the hooks are in, each placed hook only calls the
    // function.
    let detours: [(&str, &Function, usize, usize); 17] = [
        ("frame_gpuqueue_enqueue_lists", &e.enqueue_lists, enqueueing_lists as *const () as usize, ENQUEUE_LISTS),
        ("frame_gpuqueue_enqueue_batch", &e.enqueue_batch, enqueueing_batch as *const () as usize, ENQUEUE_BATCH),
        (
            "frame_gpuqueue_discard_batch_items_q",
            &e.discard_batch,
            discarding as *const () as usize,
            DISCARD_BATCH,
        ),
        ("gctx_kick_q", &e.kick, kicking as *const () as usize, KICK),
        ("gctx_end_phase_submit", &e.end_phase_submit, phase_submitting as *const () as usize, END_PHASE_SUBMIT),
        ("cctx_kick_async_q", &e.kick_async, kicking_async as *const () as usize, KICK_ASYNC),
        ("frameheap_flip", &e.flip, flipping as *const () as usize, FLIP),
        ("xmem_cache_writeback_range", &e.writeback, written_back as *const () as usize, WRITEBACK),
        ("gbuf_material_cb_instances_create_q", &e.material_create, material_created as *const () as usize, MATERIAL_CREATE),
        ("gbuf_material_set_cb_param_q", &e.material_set_param, material_param_set as *const () as usize, MATERIAL_SET_PARAM),
        (
            "gbuf_material_copy_param_q",
            &e.material_copy_param,
            material_param_copied as *const () as usize,
            MATERIAL_COPY_PARAM,
        ),
        (
            "gbuf_material_set_texture_index_q",
            &e.material_set_texture,
            material_texture_set as *const () as usize,
            MATERIAL_SET_TEXTURE,
        ),
        (
            "gbuf_material_rebuild_texture_indices_q",
            &e.material_rebuild_textures,
            material_textures_rebuilt as *const () as usize,
            MATERIAL_REBUILD_TEXTURES,
        ),
        ("gbuf_material_bind_instances_q", &e.material_bind, material_binding as *const () as usize, MATERIAL_BIND),
        ("gpupool_record48_rebuild_q", &e.record_rebuild, record_rebuilt as *const () as usize, RECORD_REBUILD),
        ("drawpacket_build", &e.drawpacket_build, drawpacket_built as *const () as usize, DRAWPACKET_BUILD),
        ("frameheap_view_finish_fill_items", &e.view_finish, view_finished as *const () as usize, VIEW_FINISH),
    ];
    for (name, f, hook, row) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &ORIGINALS[row]) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (heap events)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; the hooks after it are not placed and the \
                     graphics heap is not fed (heap events)",
                    f.rva
                );
                return;
            }
        }
    }
    // Optional chunk-level batching hoist around the two parallel DrawPacket
    // chunk builders: falls back cleanly to `drawpacket_built`'s per-draw scope
    // if either detour cannot be placed.
    let chunk_detours: [(&str, &Function, usize, usize); 2] = [
        (
            "drawpacket_chunk_a",
            &e.drawpacket_chunks[0],
            drawpacket_chunk_a as *const () as usize,
            DRAWPACKET_CHUNK_A,
        ),
        (
            "drawpacket_chunk_b",
            &e.drawpacket_chunks[1],
            drawpacket_chunk_b as *const () as usize,
            DRAWPACKET_CHUNK_B,
        ),
    ];
    for (name, f, hook, row) in chunk_detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &ORIGINALS[row]) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (drawpacket chunk batch)", f.rva),
            Err(e) => tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {e}; drawpacket batching falls back to per-draw scope",
                f.rva
            ),
        }
    }
    // Diagnostics: the hit records' builder, for the slots their material
    // tables name (`larp_gpu` `tableslots`). Nothing rests on it.
    #[cfg(feature = "diagnostics")]
    {
        let f = &e.hit_record;
        // SAFETY: as above.
        match unsafe {
            larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hit_record_built as *const () as usize, &ORIGINALS[HIT_RECORD])
        } {
            Ok(()) => tracing::debug!("hook: the hit records' builder at title+{:#x} (material tables' slots)", f.rva),
            Err(e) => tracing::debug!("hook: the hit records' builder at title+{:#x} not placed: {e}", f.rva),
        }
    }
    heapfeed::hooked();
    tracing::debug!("hook: heap events: all 17 hooks in; the title's statements that a range of the graphics heap is written are heard");
}
