//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`written`]): a table's count of writes is
//! what a list built from it stands under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{self, Relaxed},
};
use std::sync::{Mutex, OnceLock};

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`entries`] is its index in the table with
/// the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address and
    /// its layout (0: none).
    static NOTE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs. A transient layout with either
/// set would be read in the wrong words by the title's own fill: counted,
/// and the first said.
#[cold]
fn warn_odd_layout(layout: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            layout = format_args!("{layout:#x}"),
            "descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill does not read \
             (said once; counted)"
        )
    });
}

#[cold]
fn warn_entry_past_size(layout: u64, k: u32, count: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            layout = format_args!("{layout:#x}"),
            k,
            count,
            "descriptor tables: a layout names an entry past the table's size; left out (said once)"
        )
    });
}

pub fn filled(table: u64, layout: u64) {
    add(N::Fills, 1);
    if layout != 0 {
        // SAFETY: the layout the title's fill has just read, title data.
        let [a, b] = unsafe { [((layout + 10) as *const u8).read(), ((layout + 12) as *const u8).read()] };
        if a | b != 0 {
            add(N::OddLayouts, 1);
            warn_odd_layout(layout);
        }
    }
    NOTE.set((table, layout));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
pub(crate) fn noted(table: u64) -> Option<u64> {
    let (at, layout) = NOTE.get();
    (at == table && layout != 0).then(|| {
        NOTE.set((0, 0));
        layout
    })
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

/// Parses the `rage_desc_table_layout` at `layout` (non-zero) into `out` and
/// returns its slot count.
fn parse_layout_into(layout: u64, persistent: bool, out: &mut Vec<u32>) -> u32 {
    // SAFETY: a layout the title's fill or table object names, title data that
    // lives as long as the program or the object using it. Bytes +8..+16 hold
    // the slot count (u16 at +8) and run counts (+10..+15).
    let hdr = unsafe { ((layout + 8) as *const [u8; 8]).read_unaligned() };
    let count = u32::from(u16::from_ne_bytes([hdr[0], hdr[1]]));
    // The runs as the title's code that fills such a table reads them.
    let runs = if persistent {
        [
            (SRV << CLASS_SHIFT, u32::from(hdr[2]) + u32::from(hdr[3])),
            (UAV << CLASS_SHIFT, u32::from(hdr[4]) + u32::from(hdr[5])),
            (CBV << CLASS_SHIFT, u32::from(hdr[7])),
        ]
    } else {
        [
            (SRV << CLASS_SHIFT, u32::from(hdr[3])),
            (UAV << CLASS_SHIFT, u32::from(hdr[5])),
            (CBV << CLASS_SHIFT, u32::from(hdr[7])),
        ]
    };
    let total = (runs[0].1 + runs[1].1 + runs[2].1) as usize;
    if total == 0 {
        return count;
    }
    out.reserve(total);
    let base_len = out.len();
    let spare = out.spare_capacity_mut();
    let mut written = 0usize;
    let mut at = layout + 24;
    for (class_bits, n) in runs {
        for _ in 0..n {
            // SAFETY: as above, the layout's words.
            let word = unsafe { (at as *const u32).read_unaligned() };
            at += 4;
            let k = (word >> 16) & 0x3FF;
            if k >= count {
                warn_entry_past_size(layout, k, count);
                continue;
            }
            spare[written].write(k | class_bits);
            written += 1;
        }
    }
    // SAFETY: `written <= total <= spare.len()` and `spare[..written]` were
    // initialized above.
    unsafe { out.set_len(base_len + written) };
    count
}

/// Number of direct-mapped slots in the per-thread transient layout cache (power of two).
const TRANSIENT_CACHE_SLOTS: usize = 64;

const _: () = assert!(TRANSIENT_CACHE_SLOTS == 64);

#[inline]
fn transient_cache_slot(layout: u64) -> usize {
    (((layout >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize
}

/// One cached parsed transient `rage_desc_table_layout`.
///
/// Stores the exact 8-byte header (`layout + 8`) and raw entry words (`layout + 24`)
/// so every lookup validates memory equality before reusing `entries`, guaranteeing
/// zero stale hits even if dynamic title memory is freed and reused at the same address.
struct CachedTransientLayout {
    layout: u64,
    hdr: [u8; 8],
    count: u32,
    raw_words: Vec<u32>,
    entries: Vec<u32>,
}

impl CachedTransientLayout {
    const EMPTY: Self = Self {
        layout: 0,
        hdr: [0; 8],
        count: 0,
        raw_words: Vec::new(),
        entries: Vec::new(),
    };
}

struct TransientLayoutCache {
    slots: Box<[CachedTransientLayout; TRANSIENT_CACHE_SLOTS]>,
}

impl TransientLayoutCache {
    fn new() -> Self {
        Self {
            slots: Box::new([const { CachedTransientLayout::EMPTY }; TRANSIENT_CACHE_SLOTS]),
        }
    }

    fn entries(&mut self, layout: u64, out: &mut Vec<u32>) -> u32 {
        // SAFETY: `layout` is a non-zero `rage_desc_table_layout` named by the
        // title's fill; bytes `+8..+16` hold the slot count and run counts.
        let hdr = unsafe { ((layout + 8) as *const [u8; 8]).read_unaligned() };
        let slot = &mut self.slots[transient_cache_slot(layout)];
        // Short-circuit checks `slot.hdr == hdr` first, guaranteeing `layout + 24`
        // holds `slot.raw_words.len()` readable 32-bit words before comparing them.
        if slot.layout == layout && slot.hdr == hdr && unsafe { raw_words_match(layout, &slot.raw_words) } {
            out.extend_from_slice(&slot.entries);
            return slot.count;
        }
        slot.raw_words.clear();
        slot.entries.clear();
        let count = parse_transient_with_raw(layout, hdr, &mut slot.raw_words, &mut slot.entries);
        slot.layout = layout;
        slot.hdr = hdr;
        slot.count = count;
        out.extend_from_slice(&slot.entries);
        count
    }
}

/// Whether `expected.len()` 32-bit words at `layout + 24` match `expected` byte-for-byte.
///
/// # Safety
/// `layout + 24` must be readable for `expected.len() * 4` bytes (guaranteed when
/// `hdr` matches the header from which `expected` was captured).
#[inline]
unsafe fn raw_words_match(layout: u64, expected: &[u32]) -> bool {
    if expected.is_empty() {
        return true;
    }
    let byte_len = expected.len() * 4;
    // SAFETY: caller guarantees `layout + 24` covers `byte_len` readable bytes,
    // and `expected` is a valid slice of `expected.len()` `u32`s (`byte_len` bytes).
    unsafe {
        std::slice::from_raw_parts((layout + 24) as *const u8, byte_len)
            == std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), byte_len)
    }
}

/// Parses transient `rage_desc_table_layout` at `layout` using pre-read `hdr`,
/// recording both the raw words at `layout + 24` (into `raw_words`) and the
/// valid parsed `(slot | class)` entries (into `out`), returning the slot count.
fn parse_transient_with_raw(
    layout: u64,
    hdr: [u8; 8],
    raw_words: &mut Vec<u32>,
    out: &mut Vec<u32>,
) -> u32 {
    let count = u32::from(u16::from_ne_bytes([hdr[0], hdr[1]]));
    let runs = [
        (SRV << CLASS_SHIFT, u32::from(hdr[3])),
        (UAV << CLASS_SHIFT, u32::from(hdr[5])),
        (CBV << CLASS_SHIFT, u32::from(hdr[7])),
    ];
    let total = (runs[0].1 + runs[1].1 + runs[2].1) as usize;
    if total == 0 {
        return count;
    }
    raw_words.reserve(total);
    out.reserve(total);
    let raw_base = raw_words.len();
    let raw_spare = raw_words.spare_capacity_mut();
    let out_base = out.len();
    let out_spare = out.spare_capacity_mut();
    let mut raw_written = 0usize;
    let mut out_written = 0usize;
    let mut at = layout + 24;
    for (class_bits, n) in runs {
        for _ in 0..n {
            // SAFETY: as in `parse_layout_into`, the layout's entry words.
            let word = unsafe { (at as *const u32).read_unaligned() };
            at += 4;
            raw_spare[raw_written].write(word);
            raw_written += 1;
            let k = (word >> 16) & 0x3FF;
            if k >= count {
                warn_entry_past_size(layout, k, count);
                continue;
            }
            out_spare[out_written].write(k | class_bits);
            out_written += 1;
        }
    }
    // SAFETY: `raw_written == total <= raw_spare.len()` and `out_written <= total <= out_spare.len()`.
    unsafe {
        raw_words.set_len(raw_base + raw_written);
        out.set_len(out_base + out_written);
    }
    count
}

thread_local! {
    static TRANSIENT_CACHE: RefCell<Option<TransientLayoutCache>> = const { RefCell::new(None) };
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read from its layout now (using a validated per-thread
/// cache for transient layouts, or the immutable pre-parsed layout of a
/// persistent table). None for no description or no layout. An entry at or
/// past the table's size is left out (said once).
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    match described {
        Described::None | Described::Transient(0) => None,
        Described::Transient(layout) => Some(TRANSIENT_CACHE.with(|cache| {
            let mut guard = cache.borrow_mut();
            guard.get_or_insert_with(TransientLayoutCache::new).entries(layout, out)
        })),
        Described::Persistent(i) => {
            let p = persistent()?;
            if let Some(Some(cached)) = p.parsed.get(i as usize) {
                out.extend_from_slice(&cached.entries);
                return Some(cached.count);
            }
            let layout = *p.layouts.get(i as usize)?;
            if layout == 0 {
                return None;
            }
            Some(parse_layout_into(layout, true, out))
        }
    }
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// Pre-parsed layout of a persistent table (immutable from init to shutdown).
struct ParsedLayout {
    count: u32,
    entries: Box<[u32]>,
}

/// Cache-line padded per-table write counter so `copy_simple` writes to one
/// persistent table do not false-share with recording threads reading adjacent
/// tables' write counts.
#[repr(align(64))]
struct WriteCount(AtomicU64);

/// The persistent tables, by address, and by its index in the title's
/// array each one's layout (0: no table there), pre-parsed entries, and count
/// of writes.
struct Persistent {
    tables: Vec<Table>,
    layouts: Box<[u64]>,
    parsed: Box<[Option<ParsedLayout>]>,
    writes: Box<[WriteCount]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// Index the given persistent descriptor `tables` alongside per-index
    /// `layouts` and optional pre-parsed entries.
    fn from_tables_parsed(
        mut tables: Vec<Table>,
        layouts: Box<[u64]>,
        parsed: Box<[Option<ParsedLayout>]>,
    ) -> Self {
        tables.sort_by_key(|t| t.start);
        let (low, high) =
            (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
        let writes = (0..layouts.len()).map(|_| WriteCount(AtomicU64::new(0))).collect();
        Self { tables, layouts, parsed, writes, low, high }
    }

    /// Index the given persistent descriptor `tables` alongside per-index `layouts`.
    #[cfg(test)]
    fn from_tables(tables: Vec<Table>, layouts: Box<[u64]>) -> Self {
        let parsed = (0..layouts.len()).map(|_| None).collect();
        Self::from_tables_parsed(tables, layouts, parsed)
    }

    /// The index of the table that begins at `table`.
    fn at(&self, table: u64) -> Option<u32> {
        if self.tables.is_empty() || table < self.low || table > self.high {
            return None;
        }
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }

    /// The count of writes into persistent table `i` so far.
    fn writes(&self, i: u32) -> u64 {
        self.writes.get(i as usize).map_or(0, |w| w.0.load(Ordering::Acquire))
    }

    /// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
    /// persistent table it meets has its count of writes moved.
    fn written(&self, dst: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if end <= self.low || dst >= self.high {
            return;
        }
        // Tables are disjoint: from the last that begins at or before `dst`.
        let from = self.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
        for t in self.tables[from..].iter().take_while(|t| t.start < end) {
            if t.end > dst {
                // Release pairs with `Acquire` in `writes` so table readers
                // observe descriptor writes committed before the bump.
                self.writes[t.index as usize].0.fetch_add(1, Ordering::Release);
            }
        }
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut layouts = vec![0u64; count].into_boxed_slice();
    let mut parsed: Box<[Option<ParsedLayout>]> = (0..count).map(|_| None).collect();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        let mut entries = Vec::new();
        let slots = parse_layout_into(layout, true, &mut entries);
        layouts[i] = layout;
        parsed[i] = Some(ParsedLayout { count: slots, entries: entries.into_boxed_slice() });
        tables.push(Table {
            start,
            end: start.saturating_add(32u64.saturating_mul(u64::from(slots))),
            index: i as u32,
        });
    }
    let p = PERSISTENT.get_or_init(|| Persistent::from_tables_parsed(tables, layouts, parsed));
    tracing::debug!(
        tables = p.tables.len(),
        "descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x}",
        p.low,
        p.high
    );
    Some(p)
}

/// The count of writes into persistent table `i` so far.
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().map_or(0, |p| p.writes(i))
}

/// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
/// persistent table it meets has its count of writes moved.
pub(crate) fn written(dst: u64, len: u64) {
    if let Some(p) = PERSISTENT.get() {
        p.written(dst, len);
    }
}

/// What is counted of tables' lists, since the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Fills noted ([`filled`]).
    Fills,
    /// Lists built, of transient and of persistent tables, and the entries
    /// in them.
    BuiltTransient,
    BuiltPersistent,
    Entries,
    /// Of those entries, the ones named by their bytes' place in the heap
    /// view (`crate::draw`'s `bytes_word`); and the views made of such
    /// bytes at a bind, for a stage whose program takes the entry's word as
    /// a slot alone, and those of them for a program that takes every entry
    /// of the table so (a replacement shader, a table reached at a place
    /// the code computes).
    Bytes,
    ByteViews,
    ByteViewsEvery,
    /// Binds that found their table's list standing with nothing owed by
    /// the entries their stage reads, and of them those with no entry of
    /// the list owed (no entry read).
    Found,
    Skipped,
    /// Binds that made entries their stage reads readable, and those
    /// entries.
    Worked,
    WorkedEntries,
    /// Standing lists whose entries were taken again (a record's staged
    /// slot may have moved), whose entries' work became owed again (the
    /// host list's bits of buffer views or of texture views emptied), and
    /// whose entries of buffer objects' copies' work did (a write lock on
    /// an object opened).
    Retaken,
    Emptied,
    Opened,
    /// Lists copied forward into the scratch chunk a bind reads.
    Copied,
    /// Transient lists built from the list of the fill before at their
    /// root slot (`crate::draw`'s `State::stand`): those lists, the entries
    /// they carried from it, and the lists that kept its place (no word
    /// changed).
    Carries,
    Carried,
    CarriesInPlace,
    /// Diagnostics builds' check: carried entries
    /// whose word was found again as a build finds it, and those found
    /// another.
    #[cfg(feature = "diagnostics")]
    CarryCompared,
    #[cfg(feature = "diagnostics")]
    CarryDifferent,
    /// Of the carried words a build finds another for, not counted
    /// different: a slot of a set of views of per-frame memory that ended
    /// (the list's word shows the same view until the list ends).
    #[cfg(feature = "diagnostics")]
    CarrySetEnded,
    /// Root arguments at a bind (`crate::draw`'s `Sent`): tables, views and
    /// blocks of constants sent to the host list, and those not sent as the
    /// list had them.
    RootTables,
    RootTablesSame,
    RootViews,
    RootViewsSame,
    RootConstants,
    RootConstantsSame,
    /// Draws and dispatches dropped for a table nothing described.
    Dropped,
    /// Fills whose layout has +10 or +12 set.
    OddLayouts,
}

const COUNTS: usize = N::OddLayouts as usize + 1;

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet in [`TOTAL`], and how many were added since
/// they last went there.
struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 256;

/// Counts `by` of `n`. The recording threads count at every bind of every
/// table, so each counts for itself and adds to the total [`TOGETHER`] at a
/// time (a report is short of what its threads still hold: under that many
/// additions each); and only where a report is printed (a diagnostics
/// build, or with the card's time). What is rare and says a premise is
/// wrong is counted at once, always.
pub(crate) fn add(n: N, by: u64) {
    if matches!(n, N::Dropped | N::OddLayouts) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
        l.adds.set(l.adds.get() + 1);
        if l.adds.get() == TOGETHER {
            l.adds.set(0);
            for (total, mine) in TOTAL.iter().zip(&l.counts) {
                match mine.replace(0) {
                    0 => {}
                    v => {
                        total.fetch_add(v, Relaxed);
                    }
                }
            }
        }
    });
}

/// The counts since the last call with `seen`, per frame.
fn since(seen: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|i| {
        let now = TOTAL[i].load(Relaxed);
        let n = now.wrapping_sub(seen[i]);
        seen[i] = now;
        n as f64 / frames
    })
}

/// The counts as a report's text.
fn text(v: &[f64; COUNTS]) -> String {
    let at = |n: N| v[n as usize];
    format!(
        "{:.0} fills noted; lists built {:.0} of transient tables, {:.0} of persistent ones ({:.0} entries, {:.0} of \
         them views named by their bytes' place in the heap view; {:.1} views made of such bytes for a stage whose program \
         takes the entry as a slot alone, {:.1} of them for a program that takes every entry of the table so); binds of a standing list: {:.0} with nothing owed by the entries their stage reads ({:.0} of them with no entry of the \
         list owed: none read), {:.0} that made {:.0} entries readable; {:.0} standing lists taken again (a staged slot \
         may have moved), {:.0} with their entries' work owed again (bits emptied), {:.0} with their buffer objects' \
         entries' work owed again (a write lock on an object opened); {:.1} lists copied forward into a bind's scratch \
         chunk; {:.1} draws or dispatches dropped for a table nothing described; {:.1} fills whose layout has +10 or +12 \
         set; {:.0} transient lists built from the list of the fill before at their root slot, {:.0} entries carried \
         from it, {:.0} of those lists in its place (no word changed); root arguments at a bind, sent and not sent as \
         the host list had them: tables {:.0} and {:.0}, views {:.0} and {:.0}, blocks of constants {:.0} and {:.0}{}",
        at(N::Fills),
        at(N::BuiltTransient),
        at(N::BuiltPersistent),
        at(N::Entries),
        at(N::Bytes),
        at(N::ByteViews),
        at(N::ByteViewsEvery),
        at(N::Found),
        at(N::Skipped),
        at(N::Worked),
        at(N::WorkedEntries),
        at(N::Retaken),
        at(N::Emptied),
        at(N::Opened),
        at(N::Copied),
        at(N::Dropped),
        at(N::OddLayouts),
        at(N::Carries),
        at(N::Carried),
        at(N::CarriesInPlace),
        at(N::RootTables),
        at(N::RootTablesSame),
        at(N::RootViews),
        at(N::RootViewsSame),
        at(N::RootConstants),
        at(N::RootConstantsSame),
        carry_check_text(v),
    )
}

/// The check's counts, for [`text`].
fn carry_check_text(_v: &[f64; COUNTS]) -> String {
    #[cfg(feature = "diagnostics")]
    return format!(
        "; check: {:.0} carried words compared with the word a build finds, {:.3} different, {:.3} more a slot of \
         an ended set of views of per-frame memory",
        _v[N::CarryCompared as usize],
        _v[N::CarryDifferent as usize],
        _v[N::CarrySetEnded as usize],
    );
    #[cfg(not(feature = "diagnostics"))]
    String::new()
}

/// The diagnostics report's line (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::debug!("  descriptor tables from the title's fills per frame: {}", text(&since(&SEEN, frames)));
}

/// Behind the report of the card's time (`LARP_CARD_TIMES`): the counts
/// since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&since(&SEEN, frames))
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn sample_persistent() -> Persistent {
        Persistent::from_tables(
            vec![Table { start: 0x2000, end: 0x2200, index: 2 }, Table { start: 0x1000, end: 0x1200, index: 0 }],
            vec![0xdead_0001, 0, 0xdead_0002, 0].into_boxed_slice(),
        )
    }

    #[test]
    fn written_ignores_zero_length_copies_even_inside_table() {
        let p = sample_persistent();
        p.written(0x1000, 0);
        p.written(0x1080, 0);
        p.written(0x11ff, 0);
        p.written(0x1200, 0);
        p.written(0x2100, 0);

        assert_eq!(p.writes(0), 0);
        assert_eq!(p.writes(2), 0);
    }

    #[test]
    fn written_tracks_overlaps_and_respects_half_open_bounds() {
        let p = sample_persistent();

        assert_eq!(p.at(0x1000), Some(0));
        assert_eq!(p.at(0x2000), Some(2));
        assert_eq!(p.at(0x1100), None);
        assert_eq!(p.writes(99), 0);

        // Touching exact boundaries or lying strictly in the gap must not invalidate.
        p.written(0x0e00, 0x200);
        p.written(0x1200, 0x800);
        p.written(0x2200, 0x200);
        assert_eq!(p.writes(0), 0);
        assert_eq!(p.writes(2), 0);

        // Partial overlap at start of table 0.
        p.written(0x0f00, 0x101);
        assert_eq!(p.writes(0), 1);
        assert_eq!(p.writes(2), 0);

        // Span crossing end of table 0 and start of table 2.
        p.written(0x11f0, 0x0e20);
        assert_eq!(p.writes(0), 2);
        assert_eq!(p.writes(1), 0);
        assert_eq!(p.writes(2), 1);
    }

    #[test]
    fn written_saturates_near_u64_max_without_wrapping_or_panicking() {
        let empty = Persistent::from_tables(Vec::new(), Box::new([]));
        empty.written(0, u64::MAX);
        assert_eq!(empty.writes(0), 0);

        let p = Persistent::from_tables(
            vec![
                Table { start: 0x1000, end: 0x1100, index: 1 },
                Table { start: u64::MAX - 0x40, end: u64::MAX - 0x10, index: 0 },
            ],
            vec![0xdead_0001, 0xdead_0002].into_boxed_slice(),
        );

        p.written(u64::MAX - 0x20, 0x100);
        assert_eq!(p.writes(0), 1);
        assert_eq!(p.writes(1), 0);

        // Starting at or after `high` must not invalidate the top table.
        p.written(u64::MAX - 0x10, 0x100);
        assert_eq!(p.writes(0), 1);
    }

    #[test]
    fn written_and_writes_publish_descriptor_payload_with_release_acquire() {
        let p = Arc::new(Persistent::from_tables(
            vec![Table { start: 0x4000, end: 0x4200, index: 0 }],
            vec![0xdead_0001].into_boxed_slice(),
        ));
        let descriptor = Arc::new(AtomicU64::new(0));
        let p_writer = Arc::clone(&p);
        let descriptor_writer = Arc::clone(&descriptor);

        let writer = thread::spawn(move || {
            for seq in 1..=64u64 {
                descriptor_writer.store(seq, Relaxed);
                p_writer.written(0x4000, 32);
                thread::yield_now();
            }
        });

        let mut observed = 0u64;
        while observed < 64 {
            let writes = p.writes(0);
            if writes > observed {
                let value = descriptor.load(Relaxed);
                assert!(value >= writes, "observed stale descriptor {value} for write generation {writes}");
                observed = writes;
            } else {
                thread::yield_now();
            }
        }

        writer.join().expect("writer thread completed");
    }

    fn entries_in_layout(layout: u64, persistent: bool, out: &mut Vec<u32>) -> Option<u32> {
        if layout == 0 {
            return None;
        }
        Some(parse_layout_into(layout, persistent, out))
    }

    fn make_layout_bytes(count: u16, counts: [u8; 5], slots: &[u16]) -> Vec<u8> {
        let mut buf = vec![0u8; 24 + slots.len() * 4];
        buf[8..10].copy_from_slice(&count.to_ne_bytes());
        buf[10] = counts[0]; // persistent extra SRVs
        buf[11] = counts[1]; // SRVs
        buf[12] = counts[2]; // persistent extra UAVs
        buf[13] = counts[3]; // UAVs
        buf[15] = counts[4]; // CBVs
        for (idx, &slot) in slots.iter().enumerate() {
            let word = u32::from(slot) << 16;
            let off = 24 + idx * 4;
            buf[off..off + 4].copy_from_slice(&word.to_ne_bytes());
        }
        buf
    }

    #[test]
    fn parse_layout_into_handles_transient_persistent_oob_and_empty() {
        // Transient: counts at +11 (2 SRV), +13 (1 UAV), +15 (2 CBV); +10/+12 ignored.
        // Slot 5 is >= count (5) and must be skipped without breaking out.len().
        let transient = make_layout_bytes(5, [9, 2, 7, 1, 2], &[0, 5, 2, 4, 1]);
        let mut out = vec![0xDEAD_BEEF];
        let count = parse_layout_into(transient.as_ptr() as u64, false, &mut out);
        assert_eq!(count, 5);
        assert_eq!(
            out,
            vec![
                0xDEAD_BEEF,
                0 | SRV << CLASS_SHIFT,
                2 | UAV << CLASS_SHIFT,
                4 | CBV << CLASS_SHIFT,
                1 | CBV << CLASS_SHIFT,
            ]
        );

        // Persistent: +10 and +12 ARE included in the SRV and UAV runs.
        let persistent = make_layout_bytes(8, [1, 1, 1, 0, 1], &[1, 3, 6, 7]);
        out.clear();
        let count = parse_layout_into(persistent.as_ptr() as u64, true, &mut out);
        assert_eq!(count, 8);
        assert_eq!(
            out,
            vec![
                1 | SRV << CLASS_SHIFT,
                3 | SRV << CLASS_SHIFT,
                6 | UAV << CLASS_SHIFT,
                7 | CBV << CLASS_SHIFT,
            ]
        );

        // Empty runs must preserve `out` and still return `count`.
        let empty = make_layout_bytes(12, [0, 0, 0, 0, 0], &[]);
        out.clear();
        assert_eq!(parse_layout_into(empty.as_ptr() as u64, false, &mut out), 12);
        assert!(out.is_empty());
    }

    #[test]
    fn persistent_at_handles_empty_bounds_and_zero_slot_top_table() {
        let empty = Persistent::from_tables(Vec::new(), Box::new([]));
        assert_eq!(empty.at(0), None);
        assert_eq!(empty.at(0x1000), None);

        // Top table has 0 slots (`start == end == high`): `at(0x3000)` must still match.
        let p = Persistent::from_tables(
            vec![
                Table { start: 0x1000, end: 0x1100, index: 1 },
                Table { start: 0x3000, end: 0x3000, index: 0 },
            ],
            vec![0xdead_0001, 0xdead_0002].into_boxed_slice(),
        );
        assert_eq!(p.at(0x0fff), None);
        assert_eq!(p.at(0x1000), Some(1));
        assert_eq!(p.at(0x2000), None);
        assert_eq!(p.at(0x3000), Some(0));
        assert_eq!(p.at(0x3001), None);
        assert!(std::mem::align_of::<WriteCount>() >= 64);
    }

    #[test]
    fn transient_layout_cache_reuses_valid_entries_and_invalidates_on_in_place_mutation() {
        let mut cache = TransientLayoutCache::new();
        let mut buf = make_layout_bytes(5, [9, 2, 7, 1, 2], &[0, 5, 2, 4, 1]);
        let addr = buf.as_ptr() as u64;
        let expected = vec![
            0 | SRV << CLASS_SHIFT,
            2 | UAV << CLASS_SHIFT,
            4 | CBV << CLASS_SHIFT,
            1 | CBV << CLASS_SHIFT,
        ];

        // First call populates the cache (including OOB slot 5 skipped).
        let mut out = Vec::new();
        assert_eq!(cache.entries(addr, &mut out), 5);
        assert_eq!(out, expected);

        // Second call hits the validated cache and appends identical entries.
        out.clear();
        assert_eq!(cache.entries(addr, &mut out), 5);
        assert_eq!(out, expected);

        // Mutating a middle word in place at the exact same address MUST invalidate.
        let new_word = 3u32 << 16;
        buf[24 + 4..24 + 8].copy_from_slice(&new_word.to_ne_bytes());
        out.clear();
        assert_eq!(cache.entries(addr, &mut out), 5);
        assert_eq!(
            out,
            vec![
                0 | SRV << CLASS_SHIFT,
                3 | SRV << CLASS_SHIFT,
                2 | UAV << CLASS_SHIFT,
                4 | CBV << CLASS_SHIFT,
                1 | CBV << CLASS_SHIFT,
            ]
        );

        // Mutating header count at the same address MUST invalidate (even when shrinking runs to 0).
        buf[8..10].copy_from_slice(&9u16.to_ne_bytes());
        buf[11] = 0;
        buf[13] = 0;
        buf[15] = 0;
        out.clear();
        assert_eq!(cache.entries(addr, &mut out), 9);
        assert!(out.is_empty());

        // Stress > 64 distinct layouts to exercise direct-mapped eviction cleanly.
        let layouts: Vec<Vec<u8>> = (0..80u16)
            .map(|i| make_layout_bytes(16, [0, 1, 0, 0, 1], &[i % 16, (i + 3) % 16]))
            .collect();
        for (i, layout) in layouts.iter().enumerate() {
            out.clear();
            let count = cache.entries(layout.as_ptr() as u64, &mut out);
            assert_eq!(count, 16);
            assert_eq!(
                out,
                vec![
                    u32::from((i as u16) % 16) | SRV << CLASS_SHIFT,
                    u32::from(((i as u16) + 3) % 16) | CBV << CLASS_SHIFT,
                ]
            );
        }
    }

    fn layout(count: u16, fields: [u8; 6], words: &[u32]) -> Vec<u8> {
        let mut bytes = vec![0; 24 + words.len() * 4];
        bytes[8..10].copy_from_slice(&count.to_le_bytes());
        bytes[10..16].copy_from_slice(&fields);
        for (i, word) in words.iter().enumerate() {
            bytes[24 + i * 4..28 + i * 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    fn slot(index: u16) -> u32 {
        u32::from(index) << 16
    }

    #[test]
    fn entries_reads_transient_runs_and_filters_slots_past_count() {
        let bytes = layout(
            6,
            [0, 2, 0, 2, 0, 2],
            &[slot(1), slot(6), slot(2), slot(3), slot(5), slot(0)],
        );
        let mut out = Vec::new();

        assert_eq!(
            entries_in_layout(bytes.as_ptr() as u64, false, &mut out),
            Some(6)
        );
        assert_eq!(
            out,
            vec![
                1,
                (UAV << CLASS_SHIFT) | 2,
                (UAV << CLASS_SHIFT) | 3,
                (CBV << CLASS_SHIFT) | 5,
                CBV << CLASS_SHIFT,
            ]
        );
    }

    #[test]
    fn entries_reads_persistent_split_runs_and_filters_slots_past_count() {
        let bytes = layout(
            5,
            [1, 2, 1, 1, 0, 1],
            &[slot(0), slot(1), slot(2), slot(3), slot(4), slot(5)],
        );
        let mut out = Vec::new();

        assert_eq!(
            entries_in_layout(bytes.as_ptr() as u64, true, &mut out),
            Some(5)
        );
        assert_eq!(
            out,
            vec![0, 1, 2, (UAV << CLASS_SHIFT) | 3, (UAV << CLASS_SHIFT) | 4]
        );
    }

    #[test]
    fn entries_accepts_empty_runs_and_rejects_missing_layouts() {
        let bytes = layout(0, [0; 6], &[]);
        let mut out = Vec::new();

        assert_eq!(
            entries_in_layout(bytes.as_ptr() as u64, false, &mut out),
            Some(0)
        );
        assert!(out.is_empty());
        assert_eq!(entries_in_layout(0, false, &mut out), None);
        assert_eq!(entries(Described::None, &mut out), None);
    }
}
