//! More recording threads than the title's build has: eight, or what
//! `LARP_SUBRENDER_WORKERS` asks (6 to 8; 5 leaves the title as it is).
//!
//! The title records its parallel render phases on five threads, a count
//! compiled into it: its per-thread data are static arrays of five (by the
//! index byte in the thread's TLS block) or six (by index + flag, the
//! render thread first), addressed from some four thousand instructions,
//! and a setter called off those threads changes all six elements with
//! code written out six times. What is done about each, before the title
//! runs (the arrays first, the count last):
//!
//! 1. Every such array is moved to memory near the image with room behind
//!    it, and every instruction that addresses it is aimed there
//!    (`larp_loader::move_data`, which finds them itself and refuses on
//!    a count the build's table does not give). The first elements stay as
//!    they are laid out, so the title's code for its own five is unchanged.
//! 2. An added thread gets an index byte the build never used
//!    (`larp_game::subrender`, `added`), so its elements lie in that
//!    room, and the title's indexed code serves it as written.
//! 3. The setters that change "all six" are detoured to a thunk that runs
//!    each again for every added element (`larp_loader`, `replay`), from
//!    the first start of the recording threads on.
//! 4. What the title counts or encodes by thread: the count itself, the
//!    index byte a thread is given, the waiter's tag in a task's budget
//!    word (the thread's number, so it stays in four bits), the ranks that
//!    have a page reservation, and the mask of slots its contexts take in
//!    the textures' state records (a byte: eight threads at most). A record
//!    has two pointers for each of five such slots; an added thread's are
//!    kept here, by the record's address (`track_cell`).
//! 5. Arrays inside objects (the particle manager's, the async queue's
//!    events, the render-phase objects' viewports): the object is made
//!    longer and the added elements lie behind its end, or the array is
//!    used at its end. Where the title builds or rewrites an array element
//!    by element, with code written out for five, the added elements are
//!    done right after its last (`larp_loader::call_after`): the same
//!    call, or a copy of the last element where the title makes them alike.
//!
//! Async compute is turned off by the title's own switch: each recording
//! thread would have a second context for it, and the title has twelve
//! track slots for all its contexts (the render thread's and five threads'
//! two each are eleven).
//!
//! Once installation may have changed the image, a failure stops startup.
//! Even with five threads, constructors and sized frees use the patched sizes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::subrender::{Act, Built, By, Fill, Site, Subrender, Table};

mod schedule;

/// The build's recording threads, and the elements it has by slot.
const BUILT: usize = 5;
/// Win32 `THREAD_PRIORITY_ABOVE_NORMAL` (+1): keeps Main Render and Subrender
/// Workers strictly above RAGE job workers (capped to `NORMAL`, 0) without
/// ever using `THREAD_PRIORITY_TIME_CRITICAL` (15).
const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

struct Live {
    table: &'static Subrender,
    base: usize,
    /// Where each of the table's arrays is now.
    homes: Vec<usize>,
    /// The index bytes of the threads added.
    added: &'static [u8],
}

static LIVE: OnceLock<Live> = OnceLock::new();

/// The element of an added thread (its number among the added ones, its
/// index byte) in an array addressed by `by`.
fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

/// The elements the build has in an array, and the elements it gets.
fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

/// The bytes a moved array gets: every row where it is, and the last one
/// as long as the highest element needs.
fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

impl Live {
    /// Calls `each` with the address of every added thread's element in
    /// every row of array `i`, and of the build's last element in that row.
    fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
        let t = &self.table.tables[i];
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            let first = self.homes[i] + row;
            for (k, &index) in self.added.iter().enumerate() {
                each(first + element(t.by, k, index) * t.stride, first + (built - 1) * t.stride);
            }
        }
    }
}

/// Number of lock shards for the backing `TRACK` and `SHADOW_VIEWS` maps.
const SHARDS: usize = 64;

/// Size of the per-thread direct-mapped cache for `track_cell` (power of two).
const TRACK_TLS_SIZE: usize = 2048;
/// Size of the per-thread direct-mapped cache for `shadow_view` (power of two).
const SHADOW_TLS_SIZE: usize = 512;

#[inline(always)]
fn hash_usize(x: usize) -> usize {
    // Fibonacci / golden-ratio multiplicative mix folded from high bits so
    // power-of-two-spaced addresses (e.g. 1 KiB / 4 KiB apart) spread across
    // all shards and TLS slots instead of colliding in low bits.
    let h = (x >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15usize);
    h ^ (h >> 32) ^ (h >> 16)
}

#[inline(always)]
fn hash_shadow_key(row: usize, thread: usize, index: usize) -> usize {
    let h = (hash_usize(row) ^ thread.wrapping_mul(0x517C_C1B7_2722_0A95usize))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15usize)
        ^ index;
    h ^ (h >> 32) ^ (h >> 16)
}

/// The pointers a texture's state record would hold for the queue slots
/// behind the build's five (two for each: `first_use_rec`, `worker_xrec`),
/// by the record's address. A record's cells are never taken away: the
/// title clears a record it allocates, and so are they then.
///
/// Backed by 64 lock shards and fronted by a zero-lock, zero-atomic
/// `thread_local!` direct-mapped cache on each recording thread. Because the
/// leaked `&'static [AtomicU64; 6]` pointers are immortal and `track_made`
/// resets the atomics in place, cached pointers never become stale.
type TrackMap = std::collections::HashMap<usize, &'static [std::sync::atomic::AtomicU64; 6]>;
static TRACK: [std::sync::RwLock<Option<TrackMap>>; SHARDS] =
    [const { std::sync::RwLock::new(None) }; SHARDS];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TrackTlsEntry {
    entry: usize,
    cells: *const [std::sync::atomic::AtomicU64; 6],
}

const _: () = {
    assert!(std::mem::size_of::<TrackTlsEntry>() == 16);
    assert!(std::mem::offset_of!(TrackTlsEntry, entry) == 0);
    assert!(std::mem::offset_of!(TrackTlsEntry, cells) == 8);
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn TlsAlloc() -> u32;
    fn TlsSetValue(dw_tls_index: u32, lp_tls_value: *mut std::ffi::c_void) -> i32;
    fn TlsFree(dw_tls_index: u32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadPriority(h_thread: *mut std::ffi::c_void, n_priority: i32) -> i32;
    fn SetThreadAffinityMask(h_thread: *mut std::ffi::c_void, dw_thread_affinity_mask: usize) -> usize;
    fn SetThreadIdealProcessor(h_thread: *mut std::ffi::c_void, dw_ideal_processor: u32) -> u32;
}

/// Byte offset inside the Windows x64 TEB (`0x1480 + idx * 8`) for the
/// dedicated `TRACK_TLS` fast-path pointer when `TlsAlloc()` returned a slot
/// `< 64`, or `0` if uninitialized / overflowed (falls back to `track_cell`).
static TRACK_TLS_TEB_OFFSET: AtomicUsize = AtomicUsize::new(0);
static TRACK_TLS_SLOT: OnceLock<Option<u32>> = OnceLock::new();

fn track_tls_slot() -> Option<u32> {
    const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
    *TRACK_TLS_SLOT.get_or_init(|| {
        // SAFETY: standard Win32 TLS slot allocation, kept for process lifetime.
        let idx = unsafe { TlsAlloc() };
        if idx < 64 {
            TRACK_TLS_TEB_OFFSET.store(0x1480 + (idx as usize) * 8, Ordering::Release);
            Some(idx)
        } else {
            if idx != TLS_OUT_OF_INDEXES {
                // SAFETY: `idx` was just allocated by `TlsAlloc` and will not be used.
                unsafe { TlsFree(idx) };
            }
            None
        }
    })
}

struct TrackTlsTable {
    entries: std::cell::UnsafeCell<Box<[TrackTlsEntry; TRACK_TLS_SIZE]>>,
    slot: Option<u32>,
}

impl TrackTlsTable {
    fn new() -> Self {
        let mut entries: Box<[TrackTlsEntry; TRACK_TLS_SIZE]> = vec![
            TrackTlsEntry {
                entry: 0,
                cells: std::ptr::null(),
            };
            TRACK_TLS_SIZE
        ]
        .into_boxed_slice()
        .try_into()
        .unwrap();
        let slot = track_tls_slot();
        if let Some(idx) = slot {
            // SAFETY: `entries` is heap-allocated and remains at a stable address
            // until `Drop` clears this thread's TLS slot.
            unsafe {
                TlsSetValue(idx, entries.as_mut_ptr() as *mut std::ffi::c_void);
            }
        }
        Self {
            entries: std::cell::UnsafeCell::new(entries),
            slot,
        }
    }
}

impl Drop for TrackTlsTable {
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            // SAFETY: clears this thread's TEB TLS slot before freeing `entries`.
            unsafe {
                TlsSetValue(idx, std::ptr::null_mut());
            }
        }
    }
}

thread_local! {
    static TRACK_TLS: TrackTlsTable = TrackTlsTable::new();
    static SHADOW_TLS: std::cell::UnsafeCell<Box<[((usize, usize, usize), usize); SHADOW_TLS_SIZE]>> =
        std::cell::UnsafeCell::new(vec![((0, 0, 0), 0); SHADOW_TLS_SIZE].into_boxed_slice().try_into().unwrap());
}

#[cold]
fn track_cell_slow(entry: usize) -> &'static [std::sync::atomic::AtomicU64; 6] {
    let shard = &TRACK[hash_usize(entry) & (SHARDS - 1)];
    if let Some(cells) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&entry).copied())
    {
        return cells;
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    *map.get_or_insert_with(Default::default)
        .entry(entry)
        .or_insert_with(|| Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; 6])))
}

/// Where record `entry` keeps pointer `kind` (0, 1) of queue slot `slot`
/// (5 to 7).
extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const std::sync::atomic::AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(5);
    let idx = hash_usize(entry) & (TRACK_TLS_SIZE - 1);
    let cells = TRACK_TLS.with(|tls| {
        // SAFETY: thread-local, non-reentrant access within this function only.
        let table = unsafe { &mut *tls.entries.get() };
        let slot_ref = &mut table[idx];
        if slot_ref.entry == entry && !slot_ref.cells.is_null() {
            // SAFETY: `cells` is a leaked `&'static [AtomicU64; 6]`.
            return unsafe { &*slot_ref.cells };
        }
        let cells = track_cell_slow(entry);
        *slot_ref = TrackTlsEntry {
            entry,
            cells: cells as *const [std::sync::atomic::AtomicU64; 6],
        };
        cells
    });
    &cells[at]
}

/// After the title cleared a record it just allocated (`entry`).
fn track_made(entry: usize, _: usize) {
    let shard = &TRACK[hash_usize(entry) & (SHARDS - 1)];
    if let Some(cells) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&entry).copied())
    {
        for cell in cells.iter() {
            cell.store(0, Ordering::Relaxed);
        }
    }
}

/// A view as the title keeps it (`rage_tex_view`): the texture at +8, the
/// range of its last transition at +0x12, its descriptor at +0x18.
#[repr(C, align(16))]
struct View([u8; 32]);

/// An added thread's views of the shadow maps' depth targets, by the row,
/// the thread and the target.
type ShadowMap = std::collections::HashMap<(usize, usize, usize), usize>;
static SHADOW_VIEWS: [std::sync::RwLock<Option<ShadowMap>>; SHARDS] =
    [const { std::sync::RwLock::new(None) }; SHARDS];

#[cold]
fn shadow_view_slow(key: (usize, usize, usize), hash: usize) -> usize {
    let shard = &SHADOW_VIEWS[hash & (SHARDS - 1)];
    if let Some(known) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&key).copied())
    {
        return known;
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    *map.get_or_insert_with(Default::default)
        .entry(key)
        .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
}

/// The view of target `index` of the row at `row` for the thread whose
/// index byte is `scaled / 16`. The title's five views of a target differ
/// in nothing but the range each thread writes before it uses its own
/// (they have one descriptor), and a use begins and ends within one call
/// on one thread: an added thread's is a copy of the first thread's, taken
/// again at every use so that it follows the title's making the views anew.
extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
    let thread = scaled >> 4;
    let key = (row, thread, index);
    let hash = hash_shadow_key(row, thread, index);
    let idx = hash & (SHADOW_TLS_SIZE - 1);
    let view = SHADOW_TLS.with(|tls| {
        // SAFETY: thread-local, non-reentrant access within this function only.
        let table = unsafe { &mut *tls.get() };
        let slot_ref = &mut table[idx];
        if slot_ref.0 == key && slot_ref.1 != 0 {
            return slot_ref.1;
        }
        let view = shadow_view_slow(key, hash);
        *slot_ref = (key, view);
        view
    });
    unsafe {
        let first = *((*(row as *const usize) + index * 8) as *const usize);
        std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
    }
    view
}

unsafe extern "C" {
    fn larp_shadow_view_r12();
    fn larp_shadow_view_r15();
    fn larp_track_load_first();
    fn larp_track_store_first();
    fn larp_track_clear_second();
    fn larp_track_load_second();
    fn larp_track_store_second();
    fn larp_track_clear_first();
}

// One routine for each of the six instructions (`track_slots`), called in
// its place: the instruction itself for a slot below five, else the same
// on the cell `track_cell` gives. `larp_track_cell` takes the record,
// the slot and the kind on the stack, returns the cell in rax and keeps
// every other register and the flags; the two that clear keep the flags
// themselves, the others stand before a `test` or a `cmp`.
std::arch::global_asm!(
    "
    .globl larp_track_cell
larp_track_cell:
    pushfq
    push rcx
    push rdx
    mov rcx, [rip + {tls_off}]
    test rcx, rcx
    jz 1f
    mov rcx, gs:[rcx]
    test rcx, rcx
    jz 1f
    mov rdx, [rsp + 48]
    shr rdx, 4
    mov rax, 0x9E3779B97F4A7C15
    imul rdx, rax
    mov rax, rdx
    shr rax, 32
    xor rax, rdx
    shr rdx, 16
    xor rax, rdx
    and eax, 0x7FF
    shl rax, 4
    add rcx, rax
    mov rdx, [rsp + 48]
    cmp [rcx], rdx
    jne 1f
    mov rax, [rcx + 8]
    test rax, rax
    jz 1f
    mov edx, dword ptr [rsp + 40]
    sub rdx, 5
    jb 1f
    shl rdx, 1
    add rdx, [rsp + 32]
    cmp rdx, 5
    mov ecx, 5
    cmova rdx, rcx
    lea rax, [rax + rdx * 8]
    pop rdx
    pop rcx
    popfq
    ret
1:
    push rbp
    mov rbp, rsp
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 56]
    mov rdx, [rbp + 48]
    mov r8, [rbp + 40]
    call {cell}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 32]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rbp
    pop rdx
    pop rcx
    popfq
    ret

    .globl larp_shadow_view
larp_shadow_view:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {view}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view_r12
larp_shadow_view_r12:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r12, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r12, rax
    popfq
    ret

    .globl larp_shadow_view_r15
larp_shadow_view_r15:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r15, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r15, rax
    popfq
    ret

    .globl larp_track_load_first
larp_track_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov r12, [rax]
    pop rax
    ret

    .globl larp_track_store_first
larp_track_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], r12
    pop rax
    ret

    .globl larp_track_clear_second
larp_track_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    push r13
    push rdi
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl larp_track_load_second
larp_track_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov rbx, [rax]
    pop rax
    ret

    .globl larp_track_store_second
larp_track_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], rbx
    pop rax
    ret

    .globl larp_track_clear_first
larp_track_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    push r14
    push r12
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
    tls_off = sym TRACK_TLS_TEB_OFFSET,
);

/// `frame_run_render_phases` as it was.
static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);
/// `frame_subrender_worker_main` as it was.
static WORKER_MAIN: AtomicUsize = AtomicUsize::new(0);

/// Picks the physical-core-first ideal processor for subrender worker
/// `worker_index` from `order` (wrapping cleanly on hosts with fewer cores).
fn select_worker_ideal_processor(order: &[u32], worker_index: usize) -> Option<u32> {
    if order.is_empty() {
        None
    } else {
        Some(order[worker_index % order.len()])
    }
}

/// Picks the ideal processor for `MainRender`: on dual-CCD hosts, moves
/// `MainRender` off logical CPU `0` onto the first odd SMT sibling (`1` on
/// 7950X3D, SMT sibling of `Subrender[0]` — serialized against Subrender) so
/// Core 0 never suffers a triple collision between `Subrender[0]`,
/// `MainRender`, and `title-main`; on single-CCD hosts preserves slot `0`.
fn select_main_render_ideal_processor(
    primary_order: &[u32],
    primary_smt_order: &[u32],
    is_dual_ccd: bool,
) -> Option<u32> {
    if is_dual_ccd
        && let Some(&smt_first) = primary_smt_order.first()
    {
        return Some(smt_first);
    }
    select_worker_ideal_processor(primary_order, 0)
}

/// Raises the calling thread (Main Render or a Subrender Worker) to
/// `THREAD_PRIORITY_ABOVE_NORMAL` (+1, NEVER `TIME_CRITICAL`) so RAGE job
/// workers (capped to `NORMAL`, 0) never preempt command-list recording.
fn boost_render_thread_priority() {
    // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

/// Marks the calling thread as a protected CCD0 render thread and applies
/// `ABOVE_NORMAL` priority + primary-CCD affinity + the selected ideal CPU.
fn configure_render_thread_with_ideal(ideal: Option<u32>) {
    larp_core::topology::mark_render_thread();
    boost_render_thread_priority();
    if let Some(primary_mask) = larp_core::topology::masks().primary {
        // SAFETY: `primary_mask` is a validated subset of the process affinity mask.
        unsafe {
            let thread = GetCurrentThread();
            let _ = SetThreadAffinityMask(thread, primary_mask);
            if let Some(cpu) = ideal {
                let _ = SetThreadIdealProcessor(thread, cpu);
            }
        }
    }
}

/// Marks the calling Subrender Worker (`slot = 0..8`) as a protected CCD0
/// render thread and applies `ABOVE_NORMAL` priority + primary-CCD affinity +
/// physical-core ideal processor (`[0, 2, 4, 6, 8, 10, 12, 14]` on 7950X3D).
fn configure_render_thread(slot: usize) {
    let ideal = select_worker_ideal_processor(
        larp_core::topology::primary_ideal_processors(),
        slot,
    );
    configure_render_thread_with_ideal(ideal);
}

/// Marks `MainRender` as a protected CCD0 render thread and places its ideal
/// CPU on `1` (first CCD0 odd SMT sibling, serialized against `Subrender[0]`)
/// on dual-CCD hosts, avoiding Core-0 collision.
fn configure_main_render_thread() {
    let ideal = select_main_render_ideal_processor(
        larp_core::topology::primary_ideal_processors(),
        larp_core::topology::primary_smt_ideal_processors(),
        larp_core::topology::is_dual_ccd(),
    );
    configure_render_thread_with_ideal(ideal);
}

/// In place of `frame_subrender_worker_main(worker_index)`: configures this
/// worker thread's priority and CCD0 physical-core ideal processor before
/// entering the title's worker loop.
extern "system" fn worker_main(worker_index: usize, b: usize, c: usize, d: usize) -> u64 {
    configure_render_thread(worker_index);
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(WORKER_MAIN.load(Ordering::Acquire)) };
    original(worker_index, b, c, d)
}

/// In place of `frame_run_render_phases(list)`, whose first call makes the
/// recording threads: before that call, the added threads' elements of the
/// arrays marked so become copies of the build's last one (which no thread
/// has had for its own yet), their wait semaphores are made, and the
/// setters start to run for them too.
extern "system" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        configure_main_render_thread();
        let Some(live) = LIVE.get() else { return };
        let s = live.table;
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Copy {
                // SAFETY: elements of an array of ours, `stride` long each;
                // no thread has an added element's index yet.
                live.added_elements(i, |element, last| unsafe {
                    std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                    for &at in t.fix {
                        let pointer = (element + at) as *mut usize;
                        if let Some(inside) = pointer.read().checked_sub(last).filter(|&inside| inside < t.stride) {
                            pointer.write(element + inside);
                        }
                    }
                });
            }
        }
        // SAFETY: the title's own maker of these semaphores, on its render
        // thread; the table of handles is ours, 16 long.
        let create: extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(live.base + s.semaphore_create) };
        live.added_elements(s.wait_semaphores, |element, _| unsafe { (element as *mut usize).write(create(0)) });
        larp_loader::replay_for(live.added);
    });
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
    original(list, b, c, d)
}

/// The function of `reset` as it was.
static RESET: AtomicUsize = AtomicUsize::new(0);

/// In place of the function that sets every element of an array to -1: the
/// function, then the same for the added threads' elements.
extern "system" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    if let Some(live) = LIVE.get() {
        let i = live.table.reset.1;
        let stride = live.table.tables[i].stride;
        // SAFETY: elements of an array of ours.
        live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, stride) });
    }
    result
}

/// After call `k` of `built`, whose rcx was `first`: the same for each
/// added thread's element, which lies as far behind the build's last as
/// its index says.
fn built(first: usize, k: usize) {
    let Some(live) = LIVE.get() else { return };
    let built = &live.table.built[k];
    let (count, _) = elements(built.by, 0);
    let rel = i32::from_le_bytes([built.call.bytes[1], built.call.bytes[2], built.call.bytes[3], built.call.bytes[4]]);
    let callee = (live.base + built.call.rva + 5).wrapping_add_signed(rel as isize);
    for &row in built.rows {
        let last = first.wrapping_add_signed(row);
        for (k, &index) in live.added.iter().enumerate() {
            let added = match built.into {
                Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
            };
            // SAFETY: an element of an array of ours, or of an object the
            // title allocated as long as `grown` says; the function is the
            // one the title's call names, which takes the element only.
            unsafe {
                match built.act {
                    Act::Call => {
                        let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                        call(added);
                    }
                    Act::Copy => std::ptr::copy_nonoverlapping(last as *const u8, added as *mut u8, built.stride),
                }
            }
        }
    }
}

/// The functions that make and that refresh the slots' viewports, as they
/// were.
static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

/// The added threads' viewports of the table of seven: allocated if the
/// build's last is and they are not, and its bytes.
fn slot_viewports() {
    let Some(live) = LIVE.get() else { return };
    let v = &live.table.slot_viewports;
    let table = live.homes[v.table] as *mut usize;
    // SAFETY: the table of ours, as long as the highest index needs; the
    // title's allocator, on a thread of the title's.
    unsafe {
        let last = table.add(BUILT + 1).read();
        if last == 0 {
            return;
        }
        let allocate: extern "system" fn(usize) -> usize = std::mem::transmute(live.base + v.allocate);
        for &index in live.added {
            // A thread's slot, and the one after it.
            for entry in [index as usize + 1, index as usize + 2] {
                let mut viewport = table.add(entry).read();
                if viewport == 0 {
                    viewport = allocate(v.size);
                    if viewport == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                table.add(entry).write(viewport);
            }
        }
    }
}

extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

/// The particle manager's three arrays at its end: (offset, bytes, fill).
fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

/// The particle manager's constructor as it was.
static PARTICLES: AtomicUsize = AtomicUsize::new(0);

/// In place of the particle manager's constructor: the constructor, then
/// the arrays at the object's end filled as it fills the build's.
extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> usize = unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
    let result = original(this, b, c, d);
    if let Some(live) = LIVE.get() {
        for (at, bytes, fill) in particle_arrays(live.table).0 {
            // SAFETY: the object is allocated as long as these arrays need.
            unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
        }
    }
    result
}

/// The async queue's length with an event for every slot.
fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8).next_multiple_of(16)
}

/// In place of the call of the async queue's constructor: the call, then
/// an event for every slot behind the build's six.
extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(live) = LIVE.get() else { return 0 };
    let q = &live.table.async_queue;
    let rel = i32::from_le_bytes([q.construct.bytes[1], q.construct.bytes[2], q.construct.bytes[3], q.construct.bytes[4]]);
    let target = (live.base + q.construct.rva + 5).wrapping_add_signed(rel as isize);
    // SAFETY: the constructor the title's call names, and its own maker of
    // these events; the object is allocated as long as the events need.
    unsafe {
        let constructor: extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(target);
        let result = constructor(this, b, c, d);
        let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
        for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
            ((this + q.events_at + slot * 8) as *mut usize).write(create());
        }
        result
    }
}

/// `mov byte [rax + flag], 1` as the title has it, then the index byte:
/// the thread's number (sil) for the build's five, an added one's from
/// `added`, which are consecutive.
fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]); // cmp sil, 5; jb +4
    stub.extend([0x40, 0x80, 0xC6, s.added[0] - BUILT as u8]); // add sil, first - 5
    stub.extend([0x40, 0x88, 0xB0]); // mov [rax + index], sil
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

/// `movzx r10d, byte [rax + index]` as the title has it, then the
/// thread's number from an added thread's index byte.
fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]); // cmp r10b, first; jb +4
    stub.extend([0x41, 0x83, 0xEA, s.added[0] - BUILT as u8]); // sub r10d, first - 5
    stub.push(0xC3);
    stub
}

/// Default recording-thread count scaled by logical CPU count so `<= 8`-thread
/// hosts (e.g. 4C/8T, 6C/6T, 8C/8T) keep the title's native 5 workers instead
/// of adding 3 extra `ABOVE_NORMAL` subrender threads that saturate every core
/// and starve GPU submission / streaming. `>= 16`-thread hosts keep all 8.
fn default_workers_for(logical: usize, most: usize) -> usize {
    let target = match logical {
        0..=8 => BUILT,
        9..=12 => 6,
        13..=15 => 7,
        _ => 8,
    };
    target.min(most).max(BUILT)
}

/// Resolves the recording-thread count (> `BUILT`, or `None` to keep the
/// title's native 5) from an optional `LARP_SUBRENDER_WORKERS` value and the
/// host's logical CPU count.
fn asked_for(most: usize, logical: usize, env: Option<&str>) -> Option<usize> {
    let Some(text) = env else {
        let default = default_workers_for(logical, most);
        return (default > BUILT).then_some(default);
    };
    match text.trim().parse::<usize>() {
        Ok(n) if n == BUILT => None,
        Ok(n) if (BUILT + 1..=most).contains(&n) => Some(n),
        _ => {
            tracing::warn!("recording threads: LARP_SUBRENDER_WORKERS={text} is not {BUILT} to {most}; the title keeps its {BUILT}");
            None
        }
    }
}

/// The recording threads to run, if more than the build's: what
/// `LARP_SUBRENDER_WORKERS` asks for, else scaled by logical CPU count up to
/// `most`.
fn asked(most: usize) -> Option<usize> {
    let logical = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
    let env = std::env::var("LARP_SUBRENDER_WORKERS").ok();
    asked_for(most, logical, env.as_deref())
}

/// Gives the title in the image at `base` the recording threads
/// [`asked`] says, if it is a build we have the table
/// for. Call before any other hook is placed (a detour's moved
/// instructions would keep an address this aims elsewhere) and before the
/// title runs. On error the image may be partially patched and must not run.
pub fn recording_threads(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        tracing::warn!("hook: none for this build (recording threads); the title keeps its {BUILT}");
        return Ok(());
    };
    // Eight at most: a recording thread's context takes a bit of a byte.
    let Some(threads) = asked((BUILT + s.added.len().min(larp_loader::MAX_ADDED)).min(8)) else {
        // Keep the title's native 5 recording threads without moving arrays or
        // adding workers, while still installing the lightweight render-thread
        // priority/topology detours so MainRender and the native workers stay
        // ABOVE_NORMAL (matching `larp-emit`) and protected against offload.
        match place_render_thread_hooks(base, s) {
            Ok(()) => tracing::info!(
                "recording threads: {BUILT} (native; render-thread priority hooks active)"
            ),
            Err(e) => tracing::warn!(
                "recording threads: native {BUILT} priority hooks skipped: {e}"
            ),
        }
        return Ok(());
    };
    let added = &s.added[..threads - BUILT];
    let Some(tls) = larp_loader::title_tls_index() else {
        tracing::warn!("recording threads: the title's TLS index is not known; the title keeps its {BUILT}");
        return Ok(());
    };
    let highest = *s.added.iter().max().unwrap_or(&0);

    // 1. The arrays.
    let moved: Vec<larp_loader::Moved> = s
        .tables
        .iter()
        .map(|t| larp_loader::Moved { rva: t.rva as u32, len: t.len as u32, room: room(t, highest) as u32, sites: t.sites, extra: t.extra, fields: t.fields })
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`; no title code has run and no hook is placed.
    let homes = match unsafe { larp_loader::move_data(base, &moved) } {
        Ok(homes) => homes,
        // Earlier sections may already point at the moved arrays.
        Err(e @ larp_loader::MoveError::Protect(_)) => return Err(incomplete_installation(e)),
        Err(e) => {
            tracing::warn!("recording threads: the title's arrays not moved: {e}; the title keeps its {BUILT}");
            return Ok(());
        }
    };
    let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
    tracing::debug!("hook: recording threads: {} arrays moved, {sites} instructions aimed at them", s.tables.len());
    let live = Live { table: s, base, homes, added };
    for (i, t) in s.tables.iter().enumerate() {
        if t.fill == Fill::Ones {
            // SAFETY: elements of an array of ours.
            live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride) });
        }
    }

    let scheduled = schedule::requested(blake3_hex, s.run_phases);
    install(&LIVE, live, |live| place(live, tls, scheduled))?;
    if scheduled {
        schedule::activate(base);
    }
    let replayed = s.replay.len();
    tracing::info!(
        "recording threads: {threads} (index bytes {added:?} for the added ones), {replayed} setters reach each; async compute off"
    );
    Ok(())
}

fn incomplete_installation(error: impl std::fmt::Display) -> String {
    format!("recording threads: {error}. Installation incomplete. Restart with LARP_SUBRENDER_WORKERS={BUILT}.")
}

// Nothing runs the title during placement. Publish the callback state only
// after every patch, including the final thread count, has succeeded.
fn install(published: &OnceLock<Live>, live: Live, place: impl FnOnce(&Live) -> Result<(), String>) -> Result<(), String> {
    place(&live).map_err(incomplete_installation)?;
    published.set(live).map_err(|_| "recording threads: callback state already installed. Restart the application.".to_owned())
}

// The copies in `built` reach beyond the original objects even before
// the title starts its recording threads. Grow every allocation and free first.
fn place_viewports(
    s: &Subrender,
    mut grow: impl FnMut(&Site, u32) -> Result<(), String>,
    mut hook: impl FnMut(usize, &Built) -> Result<(), String>,
) -> Result<(), String> {
    for (site, size) in s.grown {
        grow(site, *size)?;
    }
    for (k, b) in s.built.iter().enumerate() {
        hook(k, b)?;
    }
    Ok(())
}

/// Resolves `[start, end)` addresses for `rva` in the image at `base` and
/// installs a detour into `hook`, storing the original trampoline in `original`.
fn detour_rva(
    base: usize,
    what: &str,
    rva: usize,
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), String> {
    let rvas = [rva as u32];
    // SAFETY: `base` is the mapped title image; `rva` is from the build table.
    let end = unsafe { larp_loader::function_ends(base, &rvas) }[0]
        .ok_or_else(|| format!("title+{rva:#x} is no function of the image"))?;
    // SAFETY: no title code runs yet; `detour_found` decodes and validates the prologue.
    unsafe { larp_loader::detour_found(base + rva, base + end as usize, hook, original) }
        .map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
}

/// Installs only the `frame_subrender_worker_main` and `frame_run_render_phases`
/// detours when running with the title's native 5 recording threads so
/// `MainRender` and native subrender workers still run
/// [`configure_main_render_thread`] / [`configure_render_thread`] (`ABOVE_NORMAL`
/// priority + `mark_render_thread` guard) without moving arrays or patching
/// the worker count.
fn place_render_thread_hooks(base: usize, s: &Subrender) -> Result<(), String> {
    detour_rva(base, "frame_subrender_worker_main", s.worker_main, worker_main as *const () as usize, &WORKER_MAIN)?;
    detour_rva(base, "frame_run_render_phases", s.run_phases, run_phases as *const () as usize, &RUN_PHASES)?;
    Ok(())
}

/// Steps 3 to 5, the count last. Individual patches cannot undo earlier ones.
fn place(live: &Live, tls: u32, scheduled: bool) -> Result<(), String> {
    let s = live.table;
    let base = live.base;
    let threads = BUILT + live.added.len();
    // SAFETY (every call below): the table is for this exact image (its
    // hash), mapped at `base`; each patch compares the bytes it replaces,
    // each detour decodes the function it is placed in, and no title code
    // runs yet.
    let patch = |what: &str, rva: usize, old: &[u8], new: &[u8]| unsafe {
        larp_loader::patch(base + rva, old, new).map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
    };
    let ends = |starts: &[usize]| -> Result<Vec<(usize, usize)>, String> {
        let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
        unsafe { larp_loader::function_ends(base, &rvas) }
            .iter()
            .zip(starts)
            .map(|(end, &start)| end.map(|end| (base + start, base + end as usize)).ok_or(format!("title+{start:#x} is no function of the image")))
            .collect()
    };
    let detour = |what: &str, rva: usize, hook: usize, original: &AtomicUsize| -> Result<(), String> {
        detour_rva(base, what, rva, hook, original)
    };
    let with_last = |site: &Site, last: &[u8]| -> Vec<u8> {
        let mut new = site.old.to_vec();
        let at = new.len() - last.len();
        new[at..].copy_from_slice(last);
        new
    };

    // 3. The setters.
    larp_loader::replay_bytes(tls, s.flag_at, s.index_at);
    let dirty = live.homes[s.dirty_words];
    larp_loader::replay_dirty(std::array::from_fn(|row| dirty + s.tables[s.dirty_words].rows[row]));
    let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
    let functions: Vec<(usize, usize, u32)> = ends(&starts)?.iter().zip(s.replay).map(|(&(start, end), &(_, dirty))| (start, end, dirty)).collect();
    let failed = unsafe { larp_loader::replay_install(&functions) };
    if let Some((at, e)) = failed.first() {
        return Err(format!("{} of {} setters not detoured, the first at {at:#x}: {e}", failed.len(), s.replay.len()));
    }

    // 5. Arrays inside objects, and elements the title constructs.
    let p = &s.particles;
    let (arrays, size) = particle_arrays(s);
    patch("the particle manager's size", p.alloc.rva, p.alloc.old, &with_last(&p.alloc, &(size as u32).to_le_bytes()))?;
    patch("the particle manager's size", p.free.rva, p.free.old, &with_last(&p.free, &(size as u32).to_le_bytes()))?;
    detour("the particle manager's constructor", p.constructor, particles as *const () as usize, &PARTICLES)?;
    for &(rva, array) in p.uses {
        patch("a particle array's offset", rva, &(p.arrays[array].0 as u32).to_le_bytes(), &(arrays[array].0 as u32).to_le_bytes())?;
    }
    let q = &s.async_queue;
    let size = (async_queue_size(s) as u32).to_le_bytes();
    patch("the async queue's size", q.alloc.rva, q.alloc.old, &with_last(&q.alloc, &size))?;
    patch("the async queue's size", q.free.rva, q.free.old, &with_last(&q.free, &size))?;
    unsafe { larp_loader::call_site(base + q.construct.rva, &q.construct.bytes, async_queue as *const () as usize) }
        .map_err(|e| format!("the async queue's constructor call not replaced: {e}"))?;
    place_viewports(
        s,
        |site, size| patch("an object's size", site.rva, site.old, &with_last(site, &size.to_le_bytes())),
        |k, b| {
            // SAFETY: the build table identifies this direct call and its returning callee.
            // No title thread runs during installation.
            unsafe { larp_loader::call_after(base + b.call.rva, &b.call.bytes, built, k) }
                .map_err(|e| format!("the call at title+{:#x} not replaced: {e}", b.call.rva))
        },
    )?;
    detour("the slot viewports' maker", s.slot_viewports.create, viewports_create as *const () as usize, &VIEWPORTS_CREATE)?;
    detour("the slot viewports' refresh", s.slot_viewports.refresh, viewports_refresh as *const () as usize, &VIEWPORTS_REFRESH)?;
    detour("the reset of an array", s.reset.0, reset as *const () as usize, &RESET)?;

    // 4. Counted or encoded by thread.
    unsafe { larp_loader::call_stub(base + s.tag_index.rva, s.tag_index.old, &tag_stub(s)) }
        .map_err(|e| format!("the waiter's tag at title+{:#x} not patched: {e}", s.tag_index.rva))?;
    unsafe { larp_loader::call_stub(base + s.index_store.rva, s.index_store.old, &index_store_stub(s)) }
        .map_err(|e| format!("the index byte's store at title+{:#x} not patched: {e}", s.index_store.rva))?;
    // Every rank the table of ours has an entry for; the title fills as
    // many as it has threads and the rest stay 0, which is what a rank
    // without an entry gets.
    for bound in &s.rank_bounds {
        patch("a rank bound", bound.rva, bound.old, &with_last(bound, &[(BUILT + s.added.len() - 1) as u8]))?;
    }
    let routines: [unsafe extern "C" fn(); 6] = [
        larp_track_load_first,
        larp_track_store_first,
        larp_track_clear_second,
        larp_track_load_second,
        larp_track_store_second,
        larp_track_clear_first,
    ];
    for (site, routine) in s.track_slots.iter().zip(routines) {
        // `jmp [rip]` and the routine's address: the title's call of the
        // stub goes on into the routine, which returns to the title.
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a state record's slot at title+{:#x} not patched: {e}", site.rva))?;
    }
    let views: [unsafe extern "C" fn(); 2] = [larp_shadow_view_r12, larp_shadow_view_r15];
    for (site, routine) in s.shadow_views.iter().zip(views) {
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a shadow map's view at title+{:#x} not patched: {e}", site.rva))?;
    }
    unsafe { larp_loader::call_after(base + s.track_made.rva, &s.track_made.bytes, track_made, 0) }
        .map_err(|e| format!("the state record's clearing at title+{:#x} not replaced: {e}", s.track_made.rva))?;
    patch("the contexts' slot mask", s.context_slots.rva, s.context_slots.old, &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]))?;
    detour("frame_subrender_worker_main", s.worker_main, worker_main as *const () as usize, &WORKER_MAIN)?;
    let runner = if scheduled {
        schedule::place(base, detour)?;
        schedule::run as *const ()
    } else {
        run_phases as *const ()
    };
    detour("frame_run_render_phases", s.run_phases, runner as usize, &RUN_PHASES)?;
    patch("async compute's switch", s.async_compute.rva, s.async_compute.old, &with_last(&s.async_compute, &[0]))?;
    patch("the count", s.count.rva, s.count.old, &with_last(&s.count, &(threads as u32).to_le_bytes()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subrender_table() -> &'static Subrender {
        larp_game::KNOWN_BUILDS
            .iter()
            .filter_map(|build| larp_game::hooks::hooks(build.blake3))
            .find_map(|hooks| hooks.subrender)
            .expect("a build with recording thread hooks")
    }

    #[test]
    fn viewport_hooks_require_every_allocation_and_sized_free() {
        let s = subrender_table();
        assert_eq!(s.grown.len(), 8, "allocation and sized free for each of four objects");
        assert!(s.built.len() >= 2);
        for fail in 0..=s.grown.len() {
            let mut grown = 0;
            let mut hooks = Vec::new();
            let result = place_viewports(
                s,
                |_, _| {
                    if grown == fail {
                        return Err("size patch failed".into());
                    }
                    grown += 1;
                    Ok(())
                },
                |k, b| {
                    hooks.push((k, b.call.rva));
                    Ok(())
                },
            );
            assert_eq!(grown, fail);
            if fail < s.grown.len() {
                assert!(result.unwrap_err().contains("size patch"));
                assert!(hooks.is_empty(), "installed hooks after only {fail} size patches");
            } else {
                result.unwrap();
                assert_eq!(hooks, s.built.iter().enumerate().map(|(k, b)| (k, b.call.rva)).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn partial_placement_returns_an_error_without_publishing_callbacks() {
        let s = subrender_table();
        // A private instance of LIVE lets the success case publish without affecting other tests.
        let published = OnceLock::new();
        let live = || Live { table: s, base: 0, homes: vec![], added: &s.added[..1] };
        for (fail_size, expected) in [(true, "sized free failed"), (false, "second hook failed")] {
            let result = install(&published, live(), |_| {
                assert!(published.get().is_none(), "callbacks active before placement finished");
                place_viewports(
                    s,
                    |site, _| {
                        if fail_size && site.rva == s.grown[1].0.rva {
                            return Err("sized free failed".into());
                        }
                        Ok(())
                    },
                    |k, _| {
                        if k == 1 {
                            return Err("second hook failed".into());
                        }
                        Ok(())
                    },
                )
            });
            let error = result.unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(error.contains("LARP_SUBRENDER_WORKERS=5"), "{error}");
            assert!(published.get().is_none(), "callbacks active after {expected}");
        }

        install(&published, live(), |_| place_viewports(s, |_, _| Ok(()), |_, _| Ok(()))).unwrap();
        assert!(published.get().is_some(), "callbacks inactive after placement");
    }

    #[test]
    fn duplicate_install_preserves_the_original_callback_state() {
        let s = subrender_table();
        let published = OnceLock::new();
        let live = |base| Live { table: s, base, homes: vec![], added: &s.added[..1] };
        install(&published, live(1), |_| Ok(())).unwrap();
        let error = install(&published, live(2), |_| Ok(())).unwrap_err();
        assert!(error.contains("callback state already installed"), "{error}");
        assert_eq!(published.get().map(|live| live.base), Some(1));
    }

    #[test]
    fn track_cell_tls_returns_stable_pointers_and_observes_in_place_reset() {
        let entry = 0x1000_2040usize;
        let p1 = track_cell(entry, BUILT, 0);
        let p2 = track_cell(entry, BUILT, 0);
        assert_eq!(p1, p2);
        // SAFETY: `track_cell` returns a valid `&'static AtomicU64`.
        unsafe { (*p1).store(0xDEAD_BEEF, Ordering::Relaxed) };
        track_made(entry, 0);
        assert_eq!(unsafe { (*p2).load(Ordering::Relaxed) }, 0);

        // Second thread resolves the exact same backing cell pointer.
        let other = std::thread::spawn(move || track_cell(entry, BUILT, 0) as usize)
            .join()
            .unwrap();
        assert_eq!(other, p1 as usize);
    }

    #[test]
    fn shadow_view_tls_copies_first_view_and_reuses_slot() {
        let mut first_view = [0u8; 32];
        for (i, b) in first_view.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3);
        }
        let table = [first_view.as_ptr() as usize];
        let table_ptr = table.as_ptr() as usize;
        let row = &table_ptr as *const usize as usize;
        let v1 = shadow_view(row, 5 << 4, 0);
        let v2 = shadow_view(row, 5 << 4, 0);
        assert_eq!(v1, v2);
        // SAFETY: `shadow_view` returns a leaked 32-byte `View`.
        let copied = unsafe { std::slice::from_raw_parts(v1 as *const u8, 32) };
        assert_eq!(copied, &first_view);
    }

    #[test]
    fn hash_usize_spreads_power_of_two_spaced_addresses_across_shards_and_tls() {
        let mut shards = std::collections::HashSet::new();
        let mut slots = std::collections::HashSet::new();
        for i in 0..64usize {
            let addr = 0x1_0000_0000usize + i * 4096;
            let h = hash_usize(addr);
            shards.insert(h & (SHARDS - 1));
            slots.insert(h & (TRACK_TLS_SIZE - 1));
        }
        assert!(shards.len() >= 32, "expected wide shard spread, got {}", shards.len());
        assert!(slots.len() >= 56, "expected wide TLS spread, got {}", slots.len());
    }

    #[test]
    fn larp_track_cell_preserves_gprs_flags_and_xmm_on_miss_and_hit() {
        unsafe extern "C" {
            fn larp_track_cell();
        }

        // Run on a fresh thread so the first call exercises the cold TLS-init +
        // miss path (`1:`) and the second call exercises the pure-integer hot
        // TLS-hit path without XMM spills.
        std::thread::spawn(|| {
            let entry = 0x2000_4080usize;
            for pass in 0..2usize {
                for slot in 5..=7usize {
                    for kind in 0..=1usize {
                        // On pass 0, do NOT warm TLS before calling `larp_track_cell` so
                        // slot 5 kind 0 exercises the uninitialized-TLS cold path too.
                        let target_entry = if pass == 0 { entry + 0x100 * slot + 0x10 * kind } else { entry };
                        let expected = if pass == 0 {
                            0usize
                        } else {
                            track_cell(entry, slot, kind) as usize
                        };

                        let xmm_in: [[u64; 2]; 6] = [
                            [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
                            [0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001],
                            [0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321],
                            [0xCAFE_BABE_DEAD_BEEF, 0xFACE_FEED_B00C_1234],
                            [0x0102_0304_0506_0708, 0x090A_0B0C_0D0E_0F10],
                            [0xA5A5_5A5A_F0F0_0F0F, 0x3333_CCCC_7777_8888],
                        ];
                        let mut xmm_out = [[0u64; 2]; 6];
                        let mut rcx_out: u64;
                        let mut rdx_out: u64;
                        let mut r8_out: u64;
                        let mut r9_out: u64;
                        let mut r10_out: u64;
                        let mut r11_out: u64;
                        let mut flags_before: u64;
                        let mut flags_after: u64;
                        let mut cell_ptr: usize;

                        // SAFETY: calls `larp_track_cell` with its exact stack calling
                        // convention (`push entry; push slot; push kind; call larp_track_cell`)
                        // and verifies every volatile GPR, RFLAGS, and XMM0..XMM5 is preserved.
                        unsafe {
                            std::arch::asm!(
                                "movups xmm0, [{xin} + 0x00]",
                                "movups xmm1, [{xin} + 0x10]",
                                "movups xmm2, [{xin} + 0x20]",
                                "movups xmm3, [{xin} + 0x30]",
                                "movups xmm4, [{xin} + 0x40]",
                                "movups xmm5, [{xin} + 0x50]",
                                "push {entry}",
                                "push {slot}",
                                "push {kind}",
                                "mov rcx, 0x1111111122222222",
                                "mov rdx, 0x3333333344444444",
                                "mov r8,  0x5555555566666666",
                                "mov r9,  0x7777777788888888",
                                "mov r10, 0x99999999AAAAAAAA",
                                "mov r11, 0xBBBBBBBBCCCCCCCC",
                                "stc",
                                "pushfq",
                                "pop {f_before}",
                                "call {func}",
                                "pushfq",
                                "pop {f_after}",
                                "lea rsp, [rsp + 24]",
                                "movups [{xout} + 0x00], xmm0",
                                "movups [{xout} + 0x10], xmm1",
                                "movups [{xout} + 0x20], xmm2",
                                "movups [{xout} + 0x30], xmm3",
                                "movups [{xout} + 0x40], xmm4",
                                "movups [{xout} + 0x50], xmm5",
                                xin = in(reg) xmm_in.as_ptr(),
                                xout = in(reg) xmm_out.as_mut_ptr(),
                                entry = in(reg) target_entry,
                                slot = in(reg) slot,
                                kind = in(reg) kind,
                                func = sym larp_track_cell,
                                f_before = out(reg) flags_before,
                                f_after = out(reg) flags_after,
                                out("rax") cell_ptr,
                                out("rcx") rcx_out,
                                out("rdx") rdx_out,
                                out("r8") r8_out,
                                out("r9") r9_out,
                                out("r10") r10_out,
                                out("r11") r11_out,
                                out("xmm0") _,
                                out("xmm1") _,
                                out("xmm2") _,
                                out("xmm3") _,
                                out("xmm4") _,
                                out("xmm5") _,
                            );
                        }

                        let want = if pass == 0 {
                            track_cell(target_entry, slot, kind) as usize
                        } else {
                            expected
                        };
                        assert_eq!(cell_ptr, want, "pass={pass} slot={slot} kind={kind}");
                        assert_eq!(rcx_out, 0x1111_1111_2222_2222);
                        assert_eq!(rdx_out, 0x3333_3333_4444_4444);
                        assert_eq!(r8_out, 0x5555_5555_6666_6666);
                        assert_eq!(r9_out, 0x7777_7777_8888_8888);
                        assert_eq!(r10_out, 0x9999_9999_AAAA_AAAA);
                        assert_eq!(r11_out, 0xBBBB_BBBB_CCCC_CCCC);
                        assert_eq!(flags_after, flags_before);
                        assert_eq!(xmm_out, xmm_in);
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn subrender_worker_ideal_processor_places_8_workers_on_ccd0_even_physical_cores_at_above_normal() {
        assert_eq!(
            THREAD_PRIORITY_ABOVE_NORMAL, 1,
            "must use ABOVE_NORMAL (+1, Pri 14), never TIME_CRITICAL (15)"
        );
        let ccd0_order = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];
        let ccd0_smt = [1, 3, 5, 7, 9, 11, 13, 15];
        let picked: Vec<u32> = (0..8)
            .map(|w| select_worker_ideal_processor(&ccd0_order, w).unwrap())
            .collect();
        assert_eq!(picked, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        // MainRender moves off Core 0 -> 1 on dual-CCD (avoiding Core-0 collision with Subrender[0]),
        // while preserving slot 0 on single-CCD hosts.
        assert_eq!(
            select_main_render_ideal_processor(&ccd0_order, &ccd0_smt, true),
            Some(1)
        );
        assert_eq!(
            select_main_render_ideal_processor(&ccd0_order, &ccd0_smt, false),
            Some(0)
        );
        assert_eq!(
            select_main_render_ideal_processor(&ccd0_order, &[], true),
            Some(0)
        );
        assert_eq!(select_worker_ideal_processor(&[0, 2, 4, 6], 5), Some(2));
        assert_eq!(select_worker_ideal_processor(&[], 0), None);
    }

    #[test]
    fn configure_render_thread_marks_tls_guard_against_secondary_ccd_offload() {
        let protected = std::thread::spawn(|| {
            assert!(!larp_core::topology::is_render_or_main_thread());
            configure_main_render_thread();
            assert!(larp_core::topology::is_render_or_main_thread());
            !larp_core::topology::bind_secondary_worker_normal()
        })
        .join()
        .expect("render config worker");
        assert!(protected, "configured render thread must never offload to secondary CCD");
    }

    #[test]
    fn subrender_default_workers_scale_by_logical_cpus_and_respect_env_override() {
        // <= 8T (e.g. 4C/8T, 8C/8T i7-9700F): keep the title's native 5 workers.
        assert_eq!(asked_for(8, 4, None), None);
        assert_eq!(asked_for(8, 6, None), None);
        assert_eq!(asked_for(8, 8, None), None);
        // 9..=12T (e.g. 6C/12T): 6 workers; 13..=15T: 7 workers; >= 16T: full 8.
        assert_eq!(asked_for(8, 12, None), Some(6));
        assert_eq!(asked_for(8, 14, None), Some(7));
        assert_eq!(asked_for(8, 16, None), Some(8));
        assert_eq!(asked_for(8, 32, None), Some(8));
        // Clamps to `most`.
        assert_eq!(asked_for(6, 32, None), Some(6));
        assert_eq!(asked_for(5, 32, None), None);
        // Explicit env var overrides CPU-based defaults on any machine.
        assert_eq!(asked_for(8, 8, Some("8")), Some(8));
        assert_eq!(asked_for(8, 32, Some("5")), None);
        assert_eq!(asked_for(8, 32, Some(" 6 ")), Some(6));
        assert_eq!(asked_for(8, 32, Some("invalid")), None);
    }
}
