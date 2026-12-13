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
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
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
/// (primary), binds the host refused, and title job workers offloaded to the
/// secondary CCD worker partition.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Win32 pseudo-handle returned by `GetCurrentThread()`.
const CURRENT_THREAD_PSEUDO: isize = -2;
/// `THREAD_PRIORITY_BELOW_NORMAL` (-1 = base priority 12 in `HIGH_PRIORITY_CLASS`):
/// strictly below Main Render & Subrender Workers (Pri 14), `larp-emit` &
/// `larp-present` (Pri 14), `larp-land`/`larp-relay` (Pri 13), and Windows
/// `dwm.exe` / `nvwgf2umx.dll` threads (Pri 13+).
const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
/// `THREAD_PRIORITY_HIGHEST` (+2 = base priority 15 in `HIGH_PRIORITY_CLASS`).
const THREAD_PRIORITY_HIGHEST: i32 = 2;

/// Title threads created via [`CreateThread`]: `(tid, offloaded_to_secondary_ccd)`.
/// `title-main` is spawned by `larp_loader::spawn_main` (calls [`title_thread`],
/// not `CreateThread`), so it is absent from this table and retains its full
/// priority and primary-CCD affinity.
static TITLE_CREATED_TIDS: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());

fn record_title_created_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = tids.iter_mut().find(|(t, _)| *t == tid) {
        entry.1 = false;
    } else {
        tids.push((tid, false));
    }
}

/// Looks up whether `tid` was created by title `CreateThread` and whether it
/// has already been offloaded to the secondary CCD worker partition.
fn lookup_title_created(tid: u32) -> Option<bool> {
    if tid == 0 {
        return None;
    }
    let tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    tids.iter().find(|&&(t, _)| t == tid).map(|&(_, offloaded)| offloaded)
}

/// Marks `tid` as offloaded to the secondary CCD worker partition; returns
/// `true` on the first transition so ideal-processor slots and counters advance
/// once per thread.
fn mark_title_offloaded(tid: u32) -> bool {
    let mut tids = TITLE_CREATED_TIDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = tids.iter_mut().find(|(t, _)| *t == tid)
        && !entry.1
    {
        entry.1 = true;
        return true;
    }
    false
}

/// Priority & CCD scheduling decision for a title `SetThreadPriority` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TitleThreadPolicy {
    /// Effective Win32 thread priority passed to host `SetThreadPriority`.
    priority: i32,
    /// Whether to rebind this thread onto the secondary CCD worker partition
    /// (`secondary_worker_mask`, disjoint from the 2 reserved GPU runtime cores).
    offload_secondary_ccd: bool,
}

/// Classifies a title `SetThreadPriority(thread, asked_priority)` call.
///
/// Starvation-proof dual-CCD priority hierarchy:
/// - `title-main` (not created via `CreateThread`): keeps requested priority on CCD0.
/// - Main Render (+1 = Pri 14), Subrender Workers (boosted to +1 = Pri 14 by
///   `subrender.rs`), and low-prio title threads (`< +2`): stay on CCD0 unchanged.
/// - Title-created RAGE Update/Sim & DrawPacket job workers asking `>= +2`:
///   capped to `THREAD_PRIORITY_BELOW_NORMAL` (-1 = Pri 12) and, on dual-CCD
///   hosts with a disjoint worker partition (`secondary_worker_mask`, CPUs
///   `20..31` on 7950X3D), offloaded onto those 6 physical worker cores,
///   leaving CCD1 cores `16..19` reserved for `larp-emit`/`larp-present`/
///   `larp-land`/`dwm.exe`/`nvwgf2umx.dll`.
fn classify_title_priority(
    is_title_created: bool,
    asked_priority: i32,
    has_secondary_worker_domain: bool,
) -> TitleThreadPolicy {
    if !is_title_created || asked_priority < THREAD_PRIORITY_HIGHEST {
        return TitleThreadPolicy {
            priority: asked_priority,
            offload_secondary_ccd: false,
        };
    }
    TitleThreadPolicy {
        priority: THREAD_PRIORITY_BELOW_NORMAL,
        offload_secondary_ccd: has_secondary_worker_domain,
    }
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

/// Rebinds a title-created job worker `thread` onto the secondary CCD worker
/// partition (`secondary_worker_mask`, excluding the first 2 reserved CCD1
/// physical cores) with a physical-core-first ideal CPU.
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
         {} background/runtime threads + {} title job workers (secondary CCD); {} binds refused",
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

/// Intercepts the title's `SetThreadPriority` so RAGE Update/Sim and
/// DrawPacket/Culling job workers (`THREAD_PRIORITY_HIGHEST` = `Pr 15`) are
/// capped to `THREAD_PRIORITY_BELOW_NORMAL` (`-1` = `Pr 12`) — strictly below
/// Main Render/Subrender (`Pr 14`), `larp-emit`/`larp-present` (`Pr 14`),
/// `larp-land`/`dwm.exe`/`nvwgf2umx.dll` (`Pr 13`) — and on dual-CCD hosts
/// offloaded onto `secondary_worker_mask()` (disjoint from CCD1's first 2
/// reserved GPU/DWM/driver cores).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let tid = thread_id_of(thread);
    let created = lookup_title_created(tid);
    let has_worker_domain = larp_core::topology::is_dual_ccd()
        && larp_core::topology::secondary_worker_mask().is_some();
    let policy = classify_title_priority(created.is_some(), priority, has_worker_domain);
    if policy.offload_secondary_ccd && created == Some(false) && mark_title_offloaded(tid) {
        let _ = bind_secondary(thread);
    }
    set(thread, policy.priority)
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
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
    fn classify_title_priority_caps_rage_workers_to_below_normal_and_offloads_to_worker_partition() {
        use super::{
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST, TitleThreadPolicy,
            classify_title_priority,
        };

        // 1. `title-main` (not created via `CreateThread`) keeps its priority and stays on CCD0.
        assert_eq!(
            classify_title_priority(false, THREAD_PRIORITY_HIGHEST, true),
            TitleThreadPolicy { priority: THREAD_PRIORITY_HIGHEST, offload_secondary_ccd: false }
        );
        assert_eq!(
            classify_title_priority(false, 15, true),
            TitleThreadPolicy { priority: 15, offload_secondary_ccd: false }
        );

        // 2. Main Render (+1), Subrender Workers (0), and low-prio title threads (-1/-2) stay on CCD0 unchanged.
        for asked in [-2, -1, 0, 1] {
            assert_eq!(
                classify_title_priority(true, asked, true),
                TitleThreadPolicy { priority: asked, offload_secondary_ccd: false },
                "asked={asked}"
            );
        }

        // 3. Title-created RAGE job workers (>= +2):
        //    - Capped strictly to BELOW_NORMAL (-1 = Pri 12).
        //    - Offloaded onto CCD1's worker partition ONLY when a disjoint worker partition exists.
        for asked in [THREAD_PRIORITY_HIGHEST, 15] {
            assert_eq!(
                classify_title_priority(true, asked, true),
                TitleThreadPolicy {
                    priority: THREAD_PRIORITY_BELOW_NORMAL,
                    offload_secondary_ccd: true,
                },
                "dual-ccd asked={asked}"
            );
            assert_eq!(
                classify_title_priority(true, asked, false),
                TitleThreadPolicy {
                    priority: THREAD_PRIORITY_BELOW_NORMAL,
                    offload_secondary_ccd: false,
                },
                "single-ccd asked={asked}"
            );
        }
    }

    #[test]
    fn title_created_tid_tracking_records_and_offloads_once_per_thread() {
        use super::{lookup_title_created, mark_title_offloaded, record_title_created_tid};

        let tid = 0x7FFF_1234u32;
        assert_eq!(lookup_title_created(tid), None);
        record_title_created_tid(tid);
        assert_eq!(lookup_title_created(tid), Some(false));
        assert!(mark_title_offloaded(tid), "first offload marks transition");
        assert_eq!(lookup_title_created(tid), Some(true));
        assert!(!mark_title_offloaded(tid), "second offload must be a no-op");
    }
}
