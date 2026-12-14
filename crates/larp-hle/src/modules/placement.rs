//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores (primary L3 cache domain / fastest core class), with
//!   the layer's threads that do a frame's work beside them, and the title's
//!   masks are not passed on: the host's scheduler spreads those threads over
//!   those cores. On multi-CCD / multi-L3 hosts, bulk background streaming and
//!   texture detiling workers (`dstorage`, `texevents`) are offloaded to the
//!   secondary L3 cache domain ([`background_thread`], shared via
//!   `larp_core::topology`) so they do not thrash the primary CCD's cache or
//!   SMT siblings. Every other thread runs on all the processors the process
//!   was started with, so that compiles and writes do not take processors from
//!   the title's threads while the others idle: the layer's pipeline workers,
//!   its writers and watchers, XMA, and the host libraries' threads (the host
//!   D3D12's, the card driver's, the host's thread pool). The process itself
//!   is not bound: a thread's mask must lie inside its process's. A new thread
//!   starts with its process's mask, not its creator's (on Windows; Wine's
//!   server does the same), so each thread is bound by itself, before it runs
//!   anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`);
//!   - bulk background streaming/detile workers onto the secondary L3 domain
//!     on multi-CCD hosts ([`background_thread`] /
//!     `larp_core::topology::bind_background_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): on single-CCD hosts it is
//!   ignored so the thread stays on the better cores, while on dual-CCD hosts
//!   those video decode threads are rebound onto `secondary_worker_mask()` so
//!   they do not contend with the primary CCD.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use larp_core::topology::{
    CONSOLE_PROCESSORS, CoresMode as Mode, NoCores, classed_cores, listed,
};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// The `LARP_CORES` mode, read once and shared with `larp_core::topology`.
fn mode() -> Mode {
    larp_core::topology::cores_mode()
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    let masks = larp_core::topology::masks();
    if masks.primary.is_some() {
        larp_gpu::on_frame_thread(frame_thread);
    }
    #[cfg(feature = "diagnostics")]
    if masks.primary.is_some() || masks.background.is_some() {
        larp_gpu::on_report(report);
    }
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    larp_core::topology::masks().primary
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's (primary), the layer's frame threads
/// (primary), binds the host refused, and title threads offloaded to the
/// secondary CCD worker partition (e.g. Bink video decode threads).
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Win32 pseudo-handle returned by `GetCurrentThread()`.
const CURRENT_THREAD_PSEUDO: isize = -2;
/// `THREAD_PRIORITY_NORMAL` (0): strictly below Main Render & Subrender
/// Workers (`+1`) and `larp-emit` / `larp-present` (`+1`), while remaining
/// cleanly above desktop background apps in `AboveNormal` process class.
const THREAD_PRIORITY_NORMAL: i32 = 0;
/// `THREAD_PRIORITY_HIGHEST` (+2).
const THREAD_PRIORITY_HIGHEST: i32 = 2;

#[derive(Clone, Copy)]
struct TitleThreadRecord {
    tid: u32,
    title_created: bool,
    smt_ideal_assigned: bool,
    affinity_offloaded: bool,
}

/// Per-TID scheduling flags for title threads created via [`CreateThread`] (or
/// offloaded via [`SetThreadAffinityMask`]).
/// `title-main` is spawned by `larp_loader::spawn_main` (calls [`title_thread`],
/// not `CreateThread`), so `title_created` is `false` for it and it retains its
/// full priority and primary-CCD ideal processor.
static TITLE_CREATED_TIDS: Mutex<Vec<TitleThreadRecord>> = Mutex::new(Vec::new());

fn record_title_created_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    let fresh = TitleThreadRecord {
        tid,
        title_created: true,
        smt_ideal_assigned: false,
        affinity_offloaded: false,
    };
    if let Some(entry) = tids.iter_mut().find(|e| e.tid == tid) {
        *entry = fresh;
    } else {
        tids.push(fresh);
    }
}

/// Looks up whether `tid` was created by title `CreateThread` and whether its
/// primary-CCD SMT ideal processor has already been assigned.
fn lookup_title_created(tid: u32) -> Option<bool> {
    if tid == 0 {
        return None;
    }
    let tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    tids.iter()
        .find(|e| e.tid == tid && e.title_created)
        .map(|e| e.smt_ideal_assigned)
}

/// Marks `tid` as having received its primary-CCD SMT ideal processor; returns
/// `true` on the first transition so ideal-processor slots advance once per
/// thread.
fn mark_title_smt_assigned(tid: u32) -> bool {
    let mut tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = tids.iter_mut().find(|e| e.tid == tid && e.title_created)
        && !entry.smt_ideal_assigned
    {
        entry.smt_ideal_assigned = true;
        return true;
    }
    false
}

/// Records `tid` as offloaded via `SetThreadAffinityMask`; returns `true` on
/// the first transition for the current thread instance (reset automatically
/// when `CreateThread` reuses a recycled Windows TID).
fn mark_affinity_offloaded(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    let mut tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = tids.iter_mut().find(|e| e.tid == tid) {
        if entry.affinity_offloaded {
            return false;
        }
        entry.affinity_offloaded = true;
        return true;
    }
    tids.push(TitleThreadRecord {
        tid,
        title_created: false,
        smt_ideal_assigned: false,
        affinity_offloaded: true,
    });
    true
}

/// Priority & primary-CCD ideal-CPU scheduling decision for a title
/// `SetThreadPriority` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TitleThreadPolicy {
    /// Effective Win32 thread priority passed to host `SetThreadPriority`.
    priority: i32,
    /// Whether to assign an odd/SMT-sibling ideal CPU on the primary CCD
    /// (`[15, 13, 11, 9, 7, 5, 3, 1]` on 7950X3D) while keeping the thread
    /// bound to the primary CCD.
    assign_primary_smt_ideal: bool,
}

/// Classifies a title `SetThreadPriority(thread, asked_priority)` call.
///
/// Hybrid dual-CCD scheduling hierarchy:
/// - `title-main` (not created via `CreateThread`): keeps requested priority
///   (`TIME_CRITICAL`) and ideal CPU `0` on CCD0.
/// - Main Render (`+1`), Subrender Workers (boosted to `+1` on CCD0 even
///   physical cores `[0, 2, 4, 6, 8, 10, 12, 14]` by `subrender.rs`), and
///   low-prio title threads (`< +2`): stay on CCD0 unchanged.
/// - Title-created RAGE Sim/job workers asking `>= +2`: stay together on
///   **CCD0** (keeping the 8 Sim workers inside one 3D V-Cache L3 domain —
///   splitting Sim across CCD0+CCD1 regressed Sim+DP by +3.5 ms from cross-CCD
///   queue/entity cache-line bouncing), capped to `THREAD_PRIORITY_NORMAL` (`0`)
///   so they never preempt Main Render/Subrender (`+1`), and on dual-CCD hosts
///   receive odd SMT-sibling ideal CPUs (`[15, 13, 11, 9, 7, 5, 3, 1]`).
///   (Pool 3 Audio rebinds to CCD1 at `+1` on its first `apu.rs` `PROCESS`
///   call; all 5 `DrawPacket` workers self-offload to CCD1 in `heap_events.rs`.)
fn classify_title_priority(
    is_title_created: bool,
    asked_priority: i32,
    is_dual_ccd: bool,
) -> TitleThreadPolicy {
    if !is_title_created || asked_priority < THREAD_PRIORITY_HIGHEST {
        return TitleThreadPolicy {
            priority: asked_priority,
            assign_primary_smt_ideal: false,
        };
    }
    TitleThreadPolicy {
        priority: THREAD_PRIORITY_NORMAL,
        assign_primary_smt_ideal: is_dual_ccd,
    }
}

/// Decides whether `SetThreadAffinityMask` should offload the target thread
/// (Bink video decode threads) onto `secondary_worker_mask()` on dual-CCD hosts.
fn should_offload_affinity_mask(
    is_dual_ccd: bool,
    has_secondary_worker_domain: bool,
    is_current_render_or_main: bool,
) -> bool {
    is_dual_ccd && has_secondary_worker_domain && !is_current_render_or_main
}

/// Resolves the Win32 thread ID for a handle (including `GetCurrentThread()`).
fn thread_id_of(thread: *mut c_void) -> u32 {
    if thread as isize == CURRENT_THREAD_PSEUDO {
        return host!("kernel32.dll", "GetCurrentThreadId": extern "system" fn() -> u32)();
    }
    if thread.is_null() {
        return 0;
    }
    host!("kernel32.dll", "GetThreadId": extern "system" fn(*mut c_void) -> u32)(thread)
}

/// Assigns an odd/SMT-sibling ideal processor inside the primary CCD
/// (`[1, 3, 5, 7, 9, 11, 13, 15]` on 7950X3D, falling back to physical cores
/// on non-SMT CPUs) so CCD0 RAGE Sim workers stay on CCD0 L3 without taking
/// Main Render / Subrender ideal slots.
fn assign_primary_smt_ideal(thread: *mut c_void) -> bool {
    let Some(ideal) = larp_core::topology::next_primary_smt_ideal_processor() else {
        return false;
    };
    let set_ideal = host!("kernel32.dll", "SetThreadIdealProcessor": extern "system" fn(*mut c_void, u32) -> u32);
    set_ideal(thread, ideal) != u32::MAX
}

/// Rebinds an offloaded title thread (e.g. a Bink video decode thread) onto
/// the secondary CCD worker partition (`secondary_worker_mask`, excluding the
/// first 2 reserved CCD1 physical cores) with a physical-core-first ideal CPU.
fn bind_secondary(thread: *mut c_void) -> bool {
    let Some(mask) = larp_core::topology::secondary_worker_mask() else {
        return false;
    };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        BOUND_THREADS[2].fetch_add(1, Relaxed);
        return false;
    }
    if let Some(ideal) = larp_core::topology::next_secondary_worker_ideal_processor() {
        let set_ideal = host!("kernel32.dll", "SetThreadIdealProcessor": extern "system" fn(*mut c_void, u32) -> u32);
        let _ = set_ideal(thread, ideal);
    }
    BOUND_THREADS[3].fetch_add(1, Relaxed);
    true
}

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    if let Some(ideal) = larp_core::topology::next_primary_ideal_processor() {
        let set_ideal = host!("kernel32.dll", "SetThreadIdealProcessor": extern "system" fn(*mut c_void, u32) -> u32);
        let _ = set_ideal(thread, ideal);
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    larp_core::topology::mark_main_thread();
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// Binds the calling bulk background worker thread (e.g. DirectStorage
/// decompression) to the secondary L3 cache domain on multi-CCD hosts,
/// keeping bulk streaming off the primary CCD's cache. No-op on single-CCD
/// hosts or when `LARP_CORES` disables fast placement.
pub fn background_thread() {
    larp_core::topology::bind_background_thread();
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let (bg_bound, bg_refused) = larp_core::topology::background_counts();
    let now = [
        BOUND_THREADS[0].load(Relaxed),
        BOUND_THREADS[1].load(Relaxed),
        bg_bound,
        BOUND_THREADS[3].load(Relaxed),
        BOUND_THREADS[2].load(Relaxed) + bg_refused,
    ];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound so far: {} title threads, {} frame threads (primary), \
         {} background/runtime/worker threads + {} offloaded title threads (secondary CCD); {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3],
        now[4]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

fn resume_created_thread(
    thread: *mut c_void,
    flags: u32,
    resume: impl FnOnce(*mut c_void) -> u32,
    close: impl FnOnce(*mut c_void),
) -> bool {
    if flags & CREATE_SUSPENDED != 0 {
        return true;
    }
    if resume(thread) == u32::MAX {
        close(thread);
        false
    } else {
        true
    }
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    let mut local_tid = 0u32;
    let tid_out = if id.is_null() { &mut local_tid } else { id };
    if bound_to().is_none() {
        let thread = create(attributes, stack, start, parameter, flags, tid_out);
        if !thread.is_null() {
            // SAFETY: `tid_out` is either `&mut local_tid` or the title's valid non-null `id` pointer.
            record_title_created_tid(unsafe { *tid_out });
        }
        return thread;
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, tid_out);
    if thread.is_null() {
        return thread;
    }
    // SAFETY: `tid_out` is either `&mut local_tid` or the title's valid non-null `id` pointer.
    record_title_created_tid(unsafe { *tid_out });
    bind(thread, Side::Title);
    if !resume_created_thread(
        thread,
        flags,
        |thread| host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread),
        |thread| {
            host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(thread);
        },
    ) {
        tracing::warn!("thread placement: ResumeThread failed; closing the suspended title thread");
        return std::ptr::null_mut();
    }
    thread
}

/// Intercepts the title's `SetThreadPriority` so title-created RAGE Sim/job
/// workers (`THREAD_PRIORITY_HIGHEST`) stay together on **CCD0** capped to
/// `THREAD_PRIORITY_NORMAL` (`0`) — strictly below Main Render/Subrender (`+1`)
/// and `larp-emit`/`larp-present` (`+1`) — and on dual-CCD hosts receive odd
/// SMT-sibling ideal CPUs (`[15, 13, 11, 9, 7, 5, 3, 1]` on 7950X3D).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let tid = thread_id_of(thread);
    let created = lookup_title_created(tid);
    let policy = classify_title_priority(
        created.is_some(),
        priority,
        larp_core::topology::is_dual_ccd(),
    );
    if policy.assign_primary_smt_ideal && created == Some(false) && mark_title_smt_assigned(tid) {
        let _ = assign_primary_smt_ideal(thread);
    }
    set(thread, policy.priority)
}

/// A title image's mask for a thread (Bink video decode threads): in
/// [`Mode::Fast`] on dual-CCD hosts, rebinds the target thread onto
/// `secondary_worker_mask()` (keeping video decode off CCD0) and returns the
/// primary mask; on single-CCD hosts, ignores the mask and returns `bound`; in
/// the other modes forwards to the host as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            let is_current_protected = thread as isize == CURRENT_THREAD_PSEUDO
                && larp_core::topology::is_render_or_main_thread();
            if should_offload_affinity_mask(
                larp_core::topology::is_dual_ccd(),
                larp_core::topology::secondary_worker_mask().is_some(),
                is_current_protected,
            ) {
                let tid = thread_id_of(thread);
                if mark_affinity_offloaded(tid) {
                    let offloaded = bind_secondary(thread);
                    SAID.call_once(|| {
                        tracing::debug!(
                            asked = listed(mask as u64),
                            offloaded,
                            "thread placement: a title image places a thread with SetThreadAffinityMask; \
                             offloaded to secondary CCD worker partition"
                        )
                    });
                }
            } else {
                SAID.call_once(|| {
                    tracing::debug!(
                        asked = listed(mask as u64),
                        "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                    )
                });
            }
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{CONSOLE_PROCESSORS, CREATE_SUSPENDED, Mode, resume_created_thread};
    use larp_core::topology::{largest_cache_mask, parse_cores_mode as parse_mode};
    use std::ffi::c_void;
    use std::ffi::OsStr;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast, "unset");
        assert_eq!(mode("fast"), Mode::Fast);
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast, "{value:?}");
        }
    }

    #[test]
    fn failed_resume_closes_the_new_thread() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut closed = std::ptr::null_mut();
        assert!(!resume_created_thread(
            thread,
            0,
            |_| u32::MAX,
            |handle| closed = handle,
        ));
        assert_eq!(closed, thread);
    }

    #[test]
    fn caller_suspended_threads_are_not_resumed_or_closed() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        assert!(resume_created_thread(
            thread,
            CREATE_SUSPENDED,
            |_| panic!("a caller-suspended thread must stay suspended"),
            |_| panic!("a caller-suspended thread must stay open"),
        ));
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second),
            first | second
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
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    #[test]
    fn classify_title_priority_caps_rage_workers_to_normal_on_ccd0_with_smt_ideal_on_dual_ccd() {
        use super::{
            THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL, TitleThreadPolicy,
            classify_title_priority,
        };

        // 1. `title-main` (not created via `CreateThread`) keeps its priority and ideal CPU 0 on CCD0.
        assert_eq!(
            classify_title_priority(false, THREAD_PRIORITY_HIGHEST, true),
            TitleThreadPolicy {
                priority: THREAD_PRIORITY_HIGHEST,
                assign_primary_smt_ideal: false,
            }
        );
        assert_eq!(
            classify_title_priority(false, 15, true),
            TitleThreadPolicy {
                priority: 15,
                assign_primary_smt_ideal: false,
            }
        );

        // 2. Main Render (+1), Subrender Workers (0), and low-prio title threads (-1/-2) stay unchanged.
        for asked in [-2, -1, 0, 1] {
            assert_eq!(
                classify_title_priority(true, asked, true),
                TitleThreadPolicy {
                    priority: asked,
                    assign_primary_smt_ideal: false,
                },
                "asked={asked}"
            );
        }

        // 3. Title-created RAGE job workers (>= +2):
        //    - Capped to NORMAL (0) on CCD0 (never demoted below NORMAL, strictly below Render +1).
        //    - Assigned odd SMT-sibling ideal CPUs ONLY on dual-CCD hosts.
        for asked in [THREAD_PRIORITY_HIGHEST, 15] {
            assert_eq!(
                classify_title_priority(true, asked, true),
                TitleThreadPolicy {
                    priority: THREAD_PRIORITY_NORMAL,
                    assign_primary_smt_ideal: true,
                },
                "dual-ccd asked={asked}"
            );
            assert_eq!(
                classify_title_priority(true, asked, false),
                TitleThreadPolicy {
                    priority: THREAD_PRIORITY_NORMAL,
                    assign_primary_smt_ideal: false,
                },
                "single-ccd asked={asked}"
            );
        }
    }

    #[test]
    fn title_created_tid_tracking_records_and_assigns_smt_once_per_thread() {
        use super::{lookup_title_created, mark_title_smt_assigned, record_title_created_tid};

        let tid = 0x7FFF_1234u32;
        assert_eq!(lookup_title_created(tid), None);
        record_title_created_tid(tid);
        assert_eq!(lookup_title_created(tid), Some(false));
        assert!(mark_title_smt_assigned(tid), "first assignment marks transition");
        assert_eq!(lookup_title_created(tid), Some(true));
        assert!(!mark_title_smt_assigned(tid), "second assignment must be a no-op");
    }

    #[test]
    fn set_thread_affinity_mask_offload_policy_gates_on_dual_ccd_and_protects_render_threads() {
        use super::{
            lookup_title_created, mark_affinity_offloaded, record_title_created_tid,
            should_offload_affinity_mask,
        };

        assert!(should_offload_affinity_mask(true, true, false));
        assert!(!should_offload_affinity_mask(false, true, false));
        assert!(!should_offload_affinity_mask(true, false, false));
        assert!(!should_offload_affinity_mask(true, true, true));

        assert!(!mark_affinity_offloaded(0), "zero tid must never record");
        let bink_tid = 0x7FFF_5678u32;
        assert!(mark_affinity_offloaded(bink_tid));
        assert!(!mark_affinity_offloaded(bink_tid));
        assert_eq!(
            lookup_title_created(bink_tid),
            None,
            "non-CreateThread affinity offload must not be treated as title-created"
        );

        // Recycled Windows TID created via `CreateThread` resets both flags so the
        // replacement Bink worker still migrates onto CCD1.
        let recycled_tid = 0x7FFF_5679u32;
        record_title_created_tid(recycled_tid);
        assert!(mark_affinity_offloaded(recycled_tid));
        assert!(!mark_affinity_offloaded(recycled_tid));
        record_title_created_tid(recycled_tid);
        assert!(
            mark_affinity_offloaded(recycled_tid),
            "recycled TID must reset affinity_offloaded in record_title_created_tid"
        );
        assert!(!mark_affinity_offloaded(recycled_tid));
    }
}
