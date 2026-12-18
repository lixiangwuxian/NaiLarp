//! Textures the GPU writes and the title's CPU reads.
//!
//! **Readback buffers** ([`buffers`]): one per texture the card writes and
//! the title's CPU reads, a readback buffer of the layer's that the title's
//! readers read directly, filled by a copy behind each submission that
//! wrote the texture ([`behind`]; an item's block, by its copy in the
//! title's list). The host keeps what it writes into a texture on the
//! host, so the texture's title memory holds what it held before; nothing
//! is landed there. The title reaches a buffer two ways:
//! - by address: the water's targets and the readback items over a texture
//!   the card writes, where the title took the texture's own memory (the
//!   front end replaces those functions);
//! - by a read Map ([`mapped`]): the textures the title Maps with a read
//!   lock (the exposure value targets, the trail map's byte grids, the 1k
//!   block), whose Map is answered with the buffer's address in place of
//!   the texture's memory.
//!
//! A read never waits for a copy. The title reads the Mapped targets a
//! frame after recording their write, with no fence (the exposure targets
//! and the byte grids alternate between two targets, so what it reads on
//! the console is the previous write of the same target), and a wait at
//! the Map would hold the recording thread until the card finished the
//! frame before.
//!
//! In diagnostics builds the title's read points
//! judge the buffer they read: a read Map, the water's samplers and the
//! query step, whether a copy into it had run, or one two frames old or
//! more is still in the air ([`check`], `buffers::judge_read`).
//!
//! **Readback objects** ([`Readback`]):
//! the buffers the title creates with the readback mark and a
//! GPU-write bind, in either heap (the readback rings of
//! `gbuf_readback_create`). Each is taken as the GPU's at its creation
//! (`crate::wcheap::registering`): one card buffer, never refreshed, asked
//! about, snapshotted or compared. The ranges a list declares written in
//! it (shader writes, copies into it: `crate::shadow::Shadow::gpu_writes`)
//! are copied behind the submission, in the same list as the textures', and
//! land at the title's address once it has run. The title's read lock
//! (`gbuf_readback_try_lock`, 2 to 3 frames after the mark, no fence) waits
//! for nothing: it finds the newest copy landed. A lock's close compares
//! title memory with what the layer last left there: a CPU write (the vfx
//! triangle collection's seed) goes up whole to the card.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, HostList};
use crate::resource::HostTexture;

pub mod buffers;
pub(crate) mod readbacks;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Whether host state `state` writes the texture: render target,
/// unordered access, depth write, copy or resolve destination.
pub(crate) fn writes(state: u32) -> bool {
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    state & WRITE_STATES != 0
}

/// A copy into a texture's readback buffer. Both ends live until [`ran`].
/// The frame is set by `buffers::sent` after recording succeeds.
pub(crate) struct Back(Arc<buffers::Kept>, Arc<HostTexture>, u64);

// Placeholder only: frame zero is valid too. buffers::sent overwrites it before deferral.
const UNSENT: u64 = 0;

/// Maximum deferred graphics submissions before forcing an early flush even
/// without Present (bounds latency during long no-Present loading loops).
const MAX_DEFERRED_SUBMISSIONS: u32 = 16;

#[derive(Default)]
struct Pending {
    kept: Vec<Back>,
    buffer_copies: Vec<readbacks::Copy>,
    /// `(Arc<Readback> ptr, guest_start, guest_end)` keys for every entry in
    /// `buffer_copies`, used to hazard-gate CPU->GPU `owned_readback` uploads
    /// without flushing unrelated deferred copybacks.
    readback_keys: Vec<(usize, usize, usize)>,
    submissions: u32,
}

static PENDING: Mutex<Pending> = Mutex::new(Pending {
    kept: Vec::new(),
    buffer_copies: Vec::new(),
    readback_keys: Vec::new(),
    submissions: 0,
});
static PENDING_ANY: AtomicBool = AtomicBool::new(false);
static PENDING_READBACKS: AtomicBool = AtomicBool::new(false);

/// Whether any deferred copyback work is waiting to be flushed.
#[inline]
pub(crate) fn has_pending() -> bool {
    PENDING_ANY.load(Acquire)
}

/// Whether any deferred readback-object buffer copy is waiting to be flushed
/// (used to guard against a subsequent CPU->GPU `owned_readback` upload
/// overwriting a pending GPU write before its copyback runs).
#[inline]
pub(crate) fn has_pending_readbacks() -> bool {
    PENDING_READBACKS.load(Acquire)
}

/// Whether two half-open guest address intervals `[a_start, a_end)` and
/// `[b_start, b_end)` overlap.
#[inline]
fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < b_end && b_start < a_end
}

/// Whether any pending readback key `(rb_ptr, start, end)` conflicts with any
/// incoming CPU->GPU readback upload key (same `Readback` object or overlapping
/// guest address span).
fn readback_keys_conflict(
    pending_keys: &[(usize, usize, usize)],
    upload_keys: &[(usize, usize, usize)],
) -> bool {
    pending_keys.iter().any(|&(p_ptr, p_start, p_end)| {
        upload_keys
            .iter()
            .any(|&(u_ptr, u_start, u_end)| p_ptr == u_ptr || ranges_overlap(p_start, p_end, u_start, u_end))
    })
}

/// Collects deduplicated `(rb_ptr, start, end)` keys for readback objects
/// written by `runs`.
fn collect_readback_keys(runs: &[&HostList]) -> Vec<(usize, usize, usize)> {
    let mut keys: Vec<(usize, usize, usize)> = Vec::new();
    for run in runs {
        for writes in run.readback_writes() {
            let Some(rb) = writes.shadow.readback() else {
                continue;
            };
            let has_in_bounds = writes.ranges.iter().any(|&(from, to)| {
                let s = from.saturating_sub(rb.start);
                let e = to.saturating_sub(rb.start).min(rb.len);
                s < e
            });
            if !has_in_bounds {
                continue;
            }
            let key = (Arc::as_ptr(rb) as usize, rb.start, rb.start.saturating_add(rb.len));
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// Merges `(kept, buffer_copies, readback_keys)` into `pending`, deduplicating
/// texture entries by `Arc<Kept>` pointer (keeping the latest `HostTexture`)
/// and coalescing readback-object ranges by `Arc<Readback>` pointer.
fn merge_pending(
    pending: &mut Pending,
    kept: Vec<Back>,
    buffer_copies: Vec<readbacks::Copy>,
    readback_keys: Vec<(usize, usize, usize)>,
) {
    for Back(k, copy, _) in kept {
        if let Some(slot) = pending.kept.iter_mut().find(|Back(existing, _, _)| Arc::ptr_eq(existing, &k)) {
            slot.1 = copy;
        } else {
            pending.kept.push(Back(k, copy, UNSENT));
        }
    }
    for c in buffer_copies {
        if let Some(existing) = pending.buffer_copies.iter_mut().find(|e| e.same_object(&c)) {
            existing.merge_from(c);
        } else {
            pending.buffer_copies.push(c);
        }
    }
    for key in readback_keys {
        if !pending.readback_keys.contains(&key) {
            pending.readback_keys.push(key);
        }
    }
    if !pending.kept.is_empty() || !pending.buffer_copies.is_empty() {
        pending.submissions = pending.submissions.saturating_add(1);
    }
}

/// Drains deferred readback-object buffer copies ONLY when `sends` contains an
/// upload whose `Readback` overlaps a pending deferred readback copy.
///
/// Leaves deferred texture readbacks (`pending.kept`) untouched so they stay
/// batched until Present, and avoids emitting any extra copyback work when the
/// incoming uploads touch unrelated buffers.
pub(crate) fn prepare_conflicting_readbacks(sends: &[crate::shadow::OwnedSend]) -> Option<Prepared> {
    if sends.is_empty() || !has_pending_readbacks() {
        return None;
    }
    let mut upload_keys: Vec<(usize, usize, usize)> = Vec::new();
    for send in sends {
        if let Some(rb) = send.copy.readback() {
            let key = (Arc::as_ptr(rb) as usize, rb.start, rb.start.saturating_add(rb.len));
            if !upload_keys.contains(&key) {
                upload_keys.push(key);
            }
        }
    }
    if upload_keys.is_empty() {
        return None;
    }
    let buffer_copies = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if pending.buffer_copies.is_empty() {
            return None;
        }
        if !pending.readback_keys.is_empty() && !readback_keys_conflict(&pending.readback_keys, &upload_keys) {
            return None;
        }
        let buffer_copies = std::mem::take(&mut pending.buffer_copies);
        pending.readback_keys.clear();
        if pending.kept.is_empty() {
            pending.submissions = 0;
        }
        update_pending_flags(&pending);
        buffer_copies
    };
    Some(Prepared {
        kept: Vec::new(),
        buffer_copies,
        to: Vec::new(),
        from: Vec::new(),
        moved: Vec::new(),
        sources: Vec::new(),
        frame: crate::frame::current(),
    })
}

fn update_pending_flags(pending: &Pending) {
    PENDING_READBACKS.store(!pending.buffer_copies.is_empty(), Release);
    PENDING_ANY.store(!pending.kept.is_empty() || !pending.buffer_copies.is_empty(), Release);
}

/// Deferred copyback work whose texture layout brackets have been computed on
/// the title thread against the current tracked host-texture layouts, ready to
/// record into a graphics command list (e.g. Present or an explicit flush).
pub(crate) struct Prepared {
    kept: Vec<Back>,
    buffer_copies: Vec<readbacks::Copy>,
    to: Vec<crate::barriers::Texture>,
    from: Vec<crate::barriers::Texture>,
    moved: Vec<usize>,
    pub(crate) sources: Vec<(usize, bool, bool)>,
    frame: u64,
}

// SAFETY: `Prepared` owns `Arc`s, `ID3D12Resource`s, and `barriers::Texture`
// entries whose raw `ID3D12Resource` pointers are kept alive by `self.kept`
// for the entire lifetime of `Prepared`.
unsafe impl Send for Prepared {}

/// Completion handles produced by [`Prepared::record`], to be landed once the
/// command list carrying the copies finishes on the GPU.
pub(crate) struct RecordedBacks {
    pub(crate) texture_backs: Vec<Back>,
    pub(crate) readback_backs: Vec<readbacks::Back>,
    pub(crate) moved: Vec<usize>,
}

impl RecordedBacks {
    /// Lands all backs immediately (for synchronous `Host::execute` completion).
    pub(crate) fn land_now(self) {
        if !self.texture_backs.is_empty() {
            ran(self.texture_backs);
        }
        if !self.readback_backs.is_empty() {
            readbacks::land(self.readback_backs);
        }
    }
}

fn build_brackets(
    kept: &[Back],
) -> (
    Vec<crate::barriers::Texture>,
    Vec<crate::barriers::Texture>,
    Vec<usize>,
    Vec<(usize, bool, bool)>,
) {
    let mut to = Vec::new();
    let mut from = Vec::new();
    let mut moved = Vec::new();
    let mut sources = Vec::new();
    for (i, Back(_, copy, _)) in kept.iter().enumerate() {
        if !first_pointer(kept, i, |Back(_, copy, _)| Arc::as_ptr(copy) as usize) {
            continue;
        }
        let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_COPY_SOURCE);
        if !there.is_empty() {
            moved.push(Arc::as_ptr(copy) as usize);
        }
        // A source already in a readable layout is accessed without a bracket.
        let before_none = there.iter().any(|b| b.sync[0] == crate::barriers::SYNC_NONE);
        let after_none = back.iter().any(|b| b.sync[1] == crate::barriers::SYNC_NONE);
        sources.push((Arc::as_ptr(copy) as usize, before_none, after_none));
        to.extend(there);
        from.extend(back);
    }
    (to, from, moved, sources)
}

/// Drains all deferred copyback work and computes its texture layout brackets
/// against the current tracked host-texture layouts. Must be called on the
/// title thread (under `Host::capture` or after `drain_emit()`).
pub(crate) fn prepare_pending() -> Option<Prepared> {
    if !has_pending() {
        return None;
    }
    let (kept, buffer_copies) = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let kept = std::mem::take(&mut pending.kept);
        let buffer_copies = std::mem::take(&mut pending.buffer_copies);
        pending.readback_keys.clear();
        pending.submissions = 0;
        update_pending_flags(&pending);
        (kept, buffer_copies)
    };
    if kept.is_empty() && buffer_copies.is_empty() {
        return None;
    }
    let (to, from, moved, sources) = build_brackets(&kept);
    Some(Prepared {
        kept,
        buffer_copies,
        to,
        from,
        moved,
        sources,
        frame: crate::frame::current(),
    })
}

impl Prepared {
    /// Records the prepared copyback barriers and copies onto an open graphics
    /// command list `list` without mutating global `in_air` or readback queues.
    /// Pair with [`Prepared::commit`] only once submission is guaranteed.
    pub(crate) fn record_commands(&self, list: &ID3D12GraphicsCommandList) {
        crate::barriers::record_textures(list, &self.to);
        buffers::record(list, &self.kept);
        crate::barriers::record_textures(list, &self.from);
        readbacks::record(list, &self.buffer_copies);
    }

    /// Commits global `in_air` and readback completion state after the command
    /// list recorded by [`Prepared::record_commands`] is certain to execute.
    pub(crate) fn commit(mut self) -> RecordedBacks {
        buffers::sent(&mut self.kept, self.frame);
        let readback_backs = readbacks::into_backs(self.buffer_copies, self.frame);
        RecordedBacks { texture_backs: self.kept, readback_backs, moved: self.moved }
    }

    /// Records the prepared copyback barriers and copies onto an open graphics
    /// command list `list`, returning completion handles to land when `list`
    /// finishes on the GPU.
    pub(crate) fn record(self, list: &ID3D12GraphicsCommandList) -> RecordedBacks {
        self.record_commands(list);
        self.commit()
    }

    /// Re-queues this prepared batch if the caller aborted before recording it
    /// (e.g. swap chain creation failure in `emit_present`).
    pub(crate) fn not_recorded(self) {
        buffers::not_recorded(&self.kept);
        readbacks::not_recorded(&self.buffer_copies);
    }
}

/// Pure decision helper: whether to defer pending copyback work instead of
/// recording a `behind` list immediately on this submission.
fn should_defer_copyback(defer_ok: bool, has_verify: bool, pending_submissions: u32) -> bool {
    defer_ok && !has_verify && pending_submissions < MAX_DEFERRED_SUBMISSIONS
}

/// Whether an `Arc` in `items[index]` is the first occurrence of that allocation.
fn first_pointer<T>(items: &[T], index: usize, pointer: impl Fn(&T) -> usize) -> bool {
    let current = pointer(&items[index]);
    !items[..index].iter().any(|item| pointer(item) == current)
}

// ----- Counts -----

/// Texture Maps seen ([`mapped`]): of a read lock of a texture the host
/// writes or wrote; of a read lock of one the title fills that the host
/// never wrote (left alone); of a lock that may write; whose out pointer is
/// not a lock of `tex_lock`'s for this resource (mode not known, left
/// alone).
const MAP_READ: usize = 0;
const MAP_READ_TITLE: usize = 1;
const MAP_WRITE: usize = 2;
const MAP_NO_LOCK: usize = 3;
/// Read Maps of a texture the host writes or wrote: answered with its
/// readback buffer; with title memory, as the buffer was refused, or as the
/// lock's offset of the subresource is not 0 (a premise).
const MAP_BUFFER: usize = 4;
const MAP_REFUSED: usize = 5;
const MAP_OFFSET: usize = 6;
/// The water samplers' calls the check saw (diagnostics), by set; of set
/// B's, those of a slot whose written flag is not set (the title reads
/// zeros by its own rule).
#[cfg(feature = "diagnostics")]
const WATER_READS: usize = 7; // + set
#[cfg(feature = "diagnostics")]
const WATER_UNWRITTEN: usize = 9;
const N: usize = 10;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- Read Maps -----

/// The mode of the title's lock this Map of texture `resource` serves, if
/// `out` is that lock. `tex_lock` 0x145121690 maps a texture with Map
/// (sub 0, the subresource's range, out = the lock itself: `r9 = rsi =
/// lock` at 0x145121863), so `out` is a `rage_tex_lock` whose +0x30 is the
/// title's texture, whose +0x20 is this resource, and whose +0x3C is the
/// mode the caller set (1 read, 2 write, 3 read-write, 4 discard, 5
/// no-overwrite) [V]. Anything else has no mode here (`None`).
fn lock_mode(resource: crate::object::This, out: *mut *mut u8) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out.is_null() || !crate::host::read_title(out.cast_const().cast(), &mut lock) {
        return None;
    }
    let object = usize::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if object == 0 {
        return None;
    }
    let mut d3d = [0u8; 8];
    if !crate::host::read_title(object.wrapping_add(0x20) as *const u8, &mut d3d)
        || usize::from_le_bytes(d3d) != resource as usize
    {
        return None;
    }
    Some(lock[0x3C])
}

/// A Map of texture `resource` with read range `read` and out pointer
/// `out` (`crate::resource` `map`): the address to hand the title in place
/// of the texture's memory, if any.
///
/// A read lock (mode 1) of a texture the host writes or wrote is the
/// title's statement that its CPU reads what the GPU wrote there: the
/// exposure value targets, the trail map's byte grids, the 1k block.
/// It is answered with the
/// texture's readback buffer (`buffers`, [`buffers::Case::ReadMap`]), made
/// at the first such Map and filled behind each submission that writes the
/// texture, once behind the next for a write sent before. `tex_lock` adds
/// the subresource's offset in its layout to the answer, the read range's
/// start (0 for these: one level, one slice); a buffer holds subresource 0
/// at its start, so a Map with another offset keeps title memory (counted,
/// said once). A texture `buffers` refuses keeps title memory too, with no
/// copies (counted, said once with the reason). Any other Map is answered
/// with the texture's memory.
pub(crate) fn mapped(
    resource: crate::object::This,
    read: *const std::ffi::c_void,
    out: *mut *mut u8,
) -> Option<*mut u8> {
    const READ: u8 = 1;
    match lock_mode(resource, out) {
        None => {
            add(MAP_NO_LOCK, 1);
            return None;
        }
        Some(READ) => {}
        Some(_) => {
            add(MAP_WRITE, 1);
            return None;
        }
    }
    if crate::resource::title_fills(resource) && !crate::resource::host_wrote(resource) {
        add(MAP_READ_TITLE, 1);
        return None;
    }
    add(MAP_READ, 1);
    // The read range's start (`D3D12_RANGE::Begin`): the offset the title
    // adds to the answer.
    let mut begin = [0u8; 8];
    let offset = if read.is_null() || !crate::host::read_title(read.cast(), &mut begin) {
        0
    } else {
        usize::from_le_bytes(begin)
    };
    if offset != 0 {
        add(MAP_OFFSET, 1);
        once!(
            resource = resource as usize,
            offset,
            "a read Map of a texture the card writes adds an offset to its answer: answered with title memory, \
             which holds no copy of the card's"
        );
        return None;
    }
    match buffers::texture_buffer(resource as usize, buffers::Case::ReadMap) {
        Ok(address) => {
            add(MAP_BUFFER, 1);
            #[cfg(feature = "diagnostics")]
            buffers::judge_read(address);
            Some(address as *mut u8)
        }
        Err(why) => {
            add(MAP_REFUSED, 1);
            once!(
                resource = resource as usize,
                why,
                "a read Map of a texture the card writes has no readback buffer: answered with title memory, which \
                 holds no copy of the card's"
            );
            None
        }
    }
}

// ----- The copies -----

/// A recorded copyback list and the host textures it reads, with the NONE
/// sides of the barriers around each read (neither if no bracket is needed).
pub(crate) struct Behind {
    pub(crate) list: ID3D12CommandList,
    pub(crate) sources: Vec<(usize, bool, bool)>,
}

/// The list behind submission `number` of `runs` that copies each texture
/// read through a readback buffer that their lists wrote (and each asked
/// for since the last submission) into its buffer (`buffers`), and the
/// readback objects' ranges they wrote (`readbacks`), leaving each texture
/// in the layouts it has. Called once the runs' layouts are applied
/// (`crate::host` `HostList::layouts_submitted`), so each host texture's
/// layouts are those the runs leave it in. The textures it takes to the
/// copy layout and back go into `moved` (by host copy), for the order
/// between the host queues.
///
/// When `defer_ok` is true (asynchronous graphics-queue submissions), work is
/// accumulated and coalesced across submissions of the frame and flushed once
/// at Present (or earlier on hazards/settle/`MAX_DEFERRED_SUBMISSIONS`),
/// eliminating redundant per-submission `behind` lists and `SYNC_ALL` barriers.
fn drain_pending_state(
    pending: &mut Pending,
    kept: Vec<Back>,
    buffer_copies: Vec<readbacks::Copy>,
    readback_keys: Vec<(usize, usize, usize)>,
) -> (Vec<Back>, Vec<readbacks::Copy>) {
    merge_pending(pending, kept, buffer_copies, readback_keys);
    let kept = std::mem::take(&mut pending.kept);
    let buffer_copies = std::mem::take(&mut pending.buffer_copies);
    pending.readback_keys.clear();
    pending.submissions = 0;
    (kept, buffer_copies)
}

fn drain_for_behind(
    kept: Vec<Back>,
    buffer_copies: Vec<readbacks::Copy>,
    readback_keys: Vec<(usize, usize, usize)>,
) -> (Vec<Back>, Vec<readbacks::Copy>) {
    if !has_pending() {
        return (kept, buffer_copies);
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let out = drain_pending_state(&mut pending, kept, buffer_copies, readback_keys);
    update_pending_flags(&pending);
    out
}

/// Phase A half of [`behind_or_defer`] for split async submissions (`defer_ok = false`):
/// captures texture and readback-object copyback work under `Host::capture`,
/// drains any `PENDING` batch immediately (zero cross-submission deferral),
/// computes exact post-submission texture layout brackets, appends moved
/// textures into `moved`, and returns [`Prepared`] WITHOUT opening or recording
/// a D3D12 command list. The caller records the returned batch on `larp-emit`
/// into the exact same submission and `Flight`.
pub(crate) fn prepare_behind(
    host: &Host,
    runs: &[&HostList],
    number: u64,
    moved: &mut Vec<usize>,
) -> Option<Prepared> {
    if runs.is_empty() {
        return None;
    }
    let kept = buffers::written(runs);
    let buffer_copies = readbacks::copies(host, runs, number);
    if kept.is_empty() && buffer_copies.is_empty() && !has_pending() {
        return None;
    }
    let readback_keys = if has_pending() && !buffer_copies.is_empty() {
        collect_readback_keys(runs)
    } else {
        Vec::new()
    };
    let (kept, buffer_copies) = drain_for_behind(kept, buffer_copies, readback_keys);
    if kept.is_empty() && buffer_copies.is_empty() {
        return None;
    }
    let frame = crate::frame::current();
    let (to, from, bracket_moved, sources) = build_brackets(&kept);
    moved.extend(bracket_moved.iter().copied());
    Some(Prepared {
        kept,
        buffer_copies,
        to,
        from,
        moved: bracket_moved,
        sources,
        frame,
    })
}

pub(crate) fn behind(
    host: &Host,
    runs: &[&HostList],
    number: u64,
    moved: &mut Vec<usize>,
) -> Option<Behind> {
    behind_or_defer(host, runs, number, moved, false)
}

pub(crate) fn behind_or_defer(
    host: &Host,
    runs: &[&HostList],
    number: u64,
    moved: &mut Vec<usize>,
    defer_ok: bool,
) -> Option<Behind> {
    let last = runs.last()?;
    // The textures read through a buffer that the runs' lists wrote.
    let kept = buffers::written(runs);
    // The readback objects the runs' lists wrote, and the check's compares.
    let buffer_copies = readbacks::copies(host, runs, number);
    if kept.is_empty() && buffer_copies.is_empty() && (!has_pending() || defer_ok) {
        return None;
    }
    let has_verify = buffer_copies.iter().any(readbacks::Copy::has_verify);
    let readback_keys = if buffer_copies.is_empty() { Vec::new() } else { collect_readback_keys(runs) };
    let (kept, buffer_copies) = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        merge_pending(&mut pending, kept, buffer_copies, readback_keys);
        if should_defer_copyback(defer_ok, has_verify, pending.submissions) {
            update_pending_flags(&pending);
            return None;
        }
        let kept = std::mem::take(&mut pending.kept);
        let buffer_copies = std::mem::take(&mut pending.buffer_copies);
        pending.readback_keys.clear();
        pending.submissions = 0;
        update_pending_flags(&pending);
        (kept, buffer_copies)
    };
    if kept.is_empty() && buffer_copies.is_empty() {
        return None;
    }
    let frame = crate::frame::current();
    let (to, from, bracket_moved, scope) = build_brackets(&kept);
    moved.extend(bracket_moved);
    let list = last.record_behind(|list| {
        // The textures are live (the runs and the work hold them).
        crate::barriers::record_textures(list, &to);
        buffers::record(list, &kept);
        crate::barriers::record_textures(list, &from);
        readbacks::record(list, &buffer_copies);
    });
    let Some(list) = list else {
        buffers::not_recorded(&kept);
        readbacks::not_recorded(&buffer_copies);
        return None;
    };
    readbacks::recorded(last, buffer_copies, frame);
    textures_recorded(last, kept, frame);
    Some(Behind { list, sources: scope })
}

fn textures_recorded(last: &HostList, mut kept: Vec<Back>, frame: u64) {
    if !kept.is_empty() {
        buffers::sent(&mut kept, frame);
        last.defer_texture_backs(kept);
    }
}

/// After the submission completes, count each copy and drop its references
/// to the source texture and readback buffer.
pub(crate) fn ran(backs: Vec<Back>) {
    for Back(k, _source, sent) in backs {
        buffers::ran(&k, sent);
    }
}

// ----- The check -----

#[cfg(feature = "diagnostics")]
pub mod check {
    use super::{WATER_READS, WATER_UNWRITTEN, add, buffers};

    /// The title reads the readback buffer at `address` (`buffers`): the
    /// water query step's read of its target.
    pub fn read_buffer(address: usize) {
        buffers::judge_read(address);
    }

    /// `tex_water_region_map_sample_q(query, ..)` begins: the views' count
    /// is at query+12, their addresses at +24 and +120, 32 bytes apart;
    /// each a region map's readback buffer (`buffers`).
    pub fn read_views(query: usize) {
        if query == 0 {
            return;
        }
        // SAFETY: the title's query object, which the sampler reads.
        unsafe {
            let count = (query as *const u8).add(12).cast::<u32>().read_unaligned().min(3) as usize;
            for k in 0..count {
                for at in [24 + 32 * k, 120 + 32 * k] {
                    buffers::judge_read((query as *const u8).add(at).cast::<usize>().read_unaligned());
                }
            }
        }
    }

    /// Which water set a sampler reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaterSet {
        /// The shallow-water composite (`tex_water_query_sample_set_a_q`).
        A = 0,
        /// The compressed height fields' ring (`tex_water_set_b_sample_cpu`).
        B = 1,
    }

    /// A water sampler of the title's CPU reads the targets at `cpus` (one
    /// slot's: set B's ring slot it reads, set A's current and previous
    /// slots), each a readback buffer (`buffers`); `written` is set B's slot
    /// flag (record+0x30 == 1; `None` for set A). Each call is counted;
    /// each target judged (`buffers::judge_read`), unless the title reads
    /// zeros by its own rule.
    pub fn read_water(set: WaterSet, cpus: &[usize], written: Option<bool>) {
        add(WATER_READS + set as usize, 1);
        if written == Some(false) {
            add(WATER_UNWRITTEN, 1);
            return;
        }
        for &cpu in cpus {
            buffers::judge_read(cpu);
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    tracing::debug!(
        "  texture Maps per frame: of a read lock of a texture the host writes or wrote {:.2}: answered with its \
         readback buffer {:.2}, with title memory as the buffer was refused {:.2}, as the lock's offset is not 0 \
         {:.2}; of a read lock of one the title fills and the host never wrote, left alone {:.2}; of a lock that may \
         write {:.2}; not through a lock of tex_lock's, mode not known {:.2}; since the start answered with the \
         buffer {}, refused {}, an offset {}; the Map waits for no copy (0 ms)",
        per(MAP_READ),
        per(MAP_BUFFER),
        per(MAP_REFUSED),
        per(MAP_OFFSET),
        per(MAP_READ_TITLE),
        per(MAP_WRITE),
        per(MAP_NO_LOCK),
        ever[MAP_BUFFER],
        ever[MAP_REFUSED],
        ever[MAP_OFFSET],
    );
    buffers::report(frames);
    readbacks::report(frames);
    tracing::debug!(
        "  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) {:.1}, \
         of them of a slot whose written flag is not set {:.2} (zeros by the title's rule); set A (the composite) \
         {:.1}; since the start {} / {}",
        per(WATER_READS + 1),
        per(WATER_UNWRITTEN),
        per(WATER_READS),
        ever[WATER_READS + 1],
        ever[WATER_READS],
    );
}


#[cfg(test)]
mod source_dedup_tests {
    use super::{
        MAX_DEFERRED_SUBMISSIONS, Pending, drain_pending_state, first_pointer, ranges_overlap,
        readback_keys_conflict, should_defer_copyback,
    };
    use std::sync::Arc;

    #[test]
    fn first_pointer_skips_only_prior_occurrences_of_the_same_allocation() {
        let shared = Arc::new(1u8);
        let items = vec![(0, shared.clone()), (1, Arc::new(2)), (2, shared.clone())];
        let pointer = |item: &(u8, Arc<u8>)| Arc::as_ptr(&item.1) as usize;

        assert!(first_pointer(&items, 0, pointer));
        assert!(first_pointer(&items, 1, pointer));
        assert!(!first_pointer(&items, 2, pointer));
    }

    #[test]
    fn should_defer_copyback_enforces_sync_verify_and_submission_cap() {
        assert!(should_defer_copyback(true, false, 1));
        assert!(should_defer_copyback(true, false, MAX_DEFERRED_SUBMISSIONS - 1));
        // Cap reached -> must flush even without Present.
        assert!(!should_defer_copyback(true, false, MAX_DEFERRED_SUBMISSIONS));
        // Synchronous / non-graphics submission -> must flush immediately.
        assert!(!should_defer_copyback(false, false, 1));
        // Diagnostics verify compare -> must flush immediately.
        assert!(!should_defer_copyback(true, true, 1));
    }

    #[test]
    fn defer_disabled_never_defers_for_any_submission_count_or_verify_flag() {
        for has_verify in [false, true] {
            for pending in [0, 1, MAX_DEFERRED_SUBMISSIONS - 1, MAX_DEFERRED_SUBMISSIONS, u32::MAX] {
                assert!(
                    !should_defer_copyback(false, has_verify, pending),
                    "defer_ok=false must never defer (has_verify={has_verify}, pending={pending})"
                );
            }
        }
    }

    #[test]
    fn hazard_gated_readback_conflict_detection() {
        assert!(!ranges_overlap(0x1000, 0x2000, 0x2000, 0x3000));
        assert!(!ranges_overlap(0x3000, 0x4000, 0x1000, 0x2000));
        assert!(ranges_overlap(0x1000, 0x2000, 0x1800, 0x2800));
        assert!(ranges_overlap(0x1000, 0x4000, 0x2000, 0x3000));

        let pending = [(0xAAusize, 0x10000usize, 0x12000usize), (0xBB, 0x30000, 0x31000)];
        // Disjoint uploads -> no conflict (skips unnecessary FlushCopyback).
        assert!(!readback_keys_conflict(&pending, &[(0xCC, 0x20000, 0x21000)]));
        assert!(!readback_keys_conflict(&pending, &[(0xDD, 0x12000, 0x14000)]));
        assert!(!readback_keys_conflict(&pending, &[]));
        assert!(!readback_keys_conflict(&[], &[(0xAA, 0x10000, 0x12000)]));
        // Same Readback pointer -> conflict.
        assert!(readback_keys_conflict(&pending, &[(0xBB, 0x90000, 0x91000)]));
        // Overlapping guest range -> conflict even with distinct object pointer.
        assert!(readback_keys_conflict(&pending, &[(0xEE, 0x11000, 0x13000)]));
    }

    #[test]
    fn drain_pending_state_flushes_all_pending_metadata_immediately() {
        let mut pending = Pending {
            kept: Vec::new(),
            buffer_copies: Vec::new(),
            readback_keys: vec![(0xAA, 0x1000, 0x2000)],
            submissions: 5,
        };
        let (kept, copies) = drain_pending_state(
            &mut pending,
            Vec::new(),
            Vec::new(),
            vec![(0xBB, 0x3000, 0x4000)],
        );
        assert!(kept.is_empty());
        assert!(copies.is_empty());
        assert!(pending.kept.is_empty());
        assert!(pending.buffer_copies.is_empty());
        assert!(pending.readback_keys.is_empty());
        assert_eq!(pending.submissions, 0);
    }
}
