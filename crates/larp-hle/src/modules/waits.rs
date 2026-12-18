//! Title synchronization primitives and waits.
//!
//! 1. `Sleep`: passed to the host with the call's place in the title noted for
//!    `larp_gpu::framewaits` so frame-end sleeps and pool-exhaustion sleeps can
//!    be told apart.
//! 2. Pure user-mode `FutexEvent` (auto-reset & manual-reset) and
//!    `FutexSemaphore`: cache-line-separated, 128-byte-aligned (`#[repr(C, align(128))]`)
//!    `AtomicU32` primitives with a brief bare user-mode poll (`16` `spin_loop()`
//!    iterations, zero QPC/`Instant::now()` calls on infinite waits) backed by
//!    Win32 `WaitOnAddress` / `WakeByAddressSingle` / `WakeByAddressAll`
//!    (leveraging Windows 11 Zen 4 native `MONITORX`/`MWAITX` spinning).
//!    - Allocated via tagged, generation-versioned pseudo-handles that can
//!      never collide with real Win32 kernel `HANDLE`s (which are small
//!      4-byte-aligned indices, low 2 bits `0b00`).
//!    - Scoped strictly to anonymous, non-inheritable in-process semaphores
//!      (`CreateSemaphoreW` / `CreateSemaphoreExW`) and verified pure
//!      in-process title event constructors (RAGE job worker pool `wake_event`
//!      and Subrender worker / phase completion events) that never escape to
//!      unhooked host Win32 APIs (such as `ID3D12Fence::SetEventOnCompletion`
//!      or `OVERLAPPED` I/O).
//!    - Handled across all sync & handle operations (`WaitForSingleObject(Ex)`,
//!      `WaitForMultipleObjects(Ex)`, `SetEvent`, `ResetEvent`,
//!      `ReleaseSemaphore`, `SignalObjectAndWait`, `CloseHandle`,
//!      `DuplicateHandle`).
//! 3. The legacy optional `LARP_WAIT_SPIN_US` setting continues to apply to
//!    real kernel handles in `WaitForSingleObject(Ex)` when explicitly set.
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle as host_close_handle, DUPLICATE_CLOSE_SOURCE,
    DuplicateHandle as host_duplicate_handle, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_TIMEOUT, ERROR_TOO_MANY_POSTS, GetLastError, HANDLE, SetLastError, WAIT_FAILED,
    WAIT_IO_COMPLETION, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::Threading::{
    CreateEventA as host_create_event_a, CreateSemaphoreExW as host_create_semaphore_ex_w,
    CreateSemaphoreW as host_create_semaphore_w, GetCurrentProcess, GetCurrentProcessId,
    GetProcessId, INFINITE, ReleaseSemaphore as host_release_semaphore,
    ResetEvent as host_reset_event, SetEvent as host_set_event,
    SignalObjectAndWait as host_signal_object_and_wait, SleepEx,
    WaitForMultipleObjects as host_wait_for_multiple_objects,
    WaitForMultipleObjectsEx as host_wait_for_multiple_objects_ex,
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use larp_core::config::parse_saturating_u128;

use crate::{HleModule, hle_export, runtime};

const PACER_SAMPLE_AT: u32 = 100;
const PACER_PROMOTE_AT: u32 = 600;
const PACER_MAX_BUSY_PERCENT: u64 = 30;
const MAX_PACER_THREADS: u32 = 3;

thread_local! {
    /// This thread's `1..=2 ms` sleep count, CPU time snapshot, and timestamp
    /// recorded at sleep [`PACER_SAMPLE_AT`].
    static SHORT: std::cell::Cell<(u32, u64, Option<Instant>)> =
        const { std::cell::Cell::new((0, 0, None)) };
}

/// Lifetime count of short-sleep audio pacer threads promoted to `"Pro Audio"`
/// (capped at [`MAX_PACER_THREADS`] per process).
static PACERS: AtomicU32 = AtomicU32::new(0);

/// Atomically claims one pacer promotion slot without exceeding `limit`.
fn try_claim_pacer_slot(counter: &AtomicU32, limit: u32) -> bool {
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < limit).then_some(n + 1))
        .is_ok()
}

/// Computes `(cpu_delta * 100) / wall` in 100 ns units using `u128` to prevent
/// multiplication overflow, returning `None` when elapsed wall time is zero.
fn pacer_busy_percent(cpu_delta_100ns: u64, wall_100ns: u64) -> Option<u64> {
    if wall_100ns == 0 {
        return None;
    }
    let pct = (u128::from(cpu_delta_100ns) * 100) / u128::from(wall_100ns);
    Some(u64::try_from(pct).unwrap_or(u64::MAX))
}

/// Calling thread's kernel + user processor time in 100 ns units (`None` on OS error).
#[cfg(windows)]
fn thread_cpu() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: `GetCurrentThread()` is valid on the calling thread and points to initialized outputs.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut made, &mut ended, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Some(ticks(kernel).saturating_add(ticks(user)))
}

#[cfg(not(windows))]
fn thread_cpu() -> Option<u64> {
    None
}

/// Detects low-CPU audio timer threads that repeatedly sleep `1..=2 ms` and
/// promotes up to [`MAX_PACER_THREADS`] into `"Pro Audio"` MMCSS (`LARP_SOUND_THREADS=0` disables).
fn pacer() {
    let (n, cpu, at) = SHORT.get();
    if n >= PACER_PROMOTE_AT {
        return;
    }
    let n = n + 1;
    if n == PACER_SAMPLE_AT {
        if let Some(cpu_start) = thread_cpu() {
            SHORT.set((n, cpu_start, Some(Instant::now())));
        } else {
            SHORT.set((PACER_PROMOTE_AT, 0, None));
        }
        return;
    }
    if n < PACER_PROMOTE_AT {
        SHORT.set((n, cpu, at));
        return;
    }
    SHORT.set((PACER_PROMOTE_AT, 0, None));
    if !super::audio::sound_threads() {
        return;
    }
    let (Some(at), Some(cpu_now)) = (at, thread_cpu()) else {
        return;
    };
    let wall_100ns = u64::try_from(at.elapsed().as_nanos() / 100).unwrap_or(u64::MAX);
    let Some(busy) = pacer_busy_percent(cpu_now.saturating_sub(cpu), wall_100ns) else {
        return;
    };
    let mut class = false;
    if busy < PACER_MAX_BUSY_PERCENT && try_claim_pacer_slot(&PACERS, MAX_PACER_THREADS) {
        if super::audio::register_sound_thread() {
            class = true;
        } else {
            PACERS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    #[cfg(windows)]
    // SAFETY: queries the calling thread's OS id.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    #[cfg(not(windows))]
    let thread = 0u32;
    tracing::info!(
        thread,
        busy_percent = busy,
        class,
        "a thread of the title sleeps 1 and 2 ms over and over (sound class if `class`)"
    );
}

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    if (1..=2).contains(&ms) && super::audio::sound_threads() {
        pacer();
    }
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || unsafe {
        windows_sys::Win32::System::Threading::Sleep(ms)
    });
}

// ============================================================================
// Pure User-Mode FutexEvent / FutexSemaphore + Zero-Syscall Adaptive Spin
// ============================================================================

/// Bare user-mode fast-path poll iterations (~0.8 µs on Zen 4, zero
/// `Instant::now()` QPC calls on infinite waits) before delegating to
/// Windows 11 `RtlWaitOnAddress`'s native Zen 4 `MONITORX`/`MWAITX` spin.
const FUTEX_FAST_SPINS: u32 = 64;

#[inline]
const fn futex_fast_spins() -> u32 {
    FUTEX_FAST_SPINS
}
/// Maximum number of individual `WakeByAddressSingle` calls issued by
/// `ReleaseSemaphore` before falling back to a single `WakeByAddressAll`.
const MAX_SEMAPHORE_SINGLE_WAKES: u32 = 8;

/// Tagged pseudo-handle bit layout (64-bit `HANDLE`):
/// - bits 63..48: `FUTEX_TAG` (`0x5A7E` — never `0x0000` or `0xFFFF`)
/// - bits 47..24: 24-bit generation (`1..=0x00FF_FFFF`, prevents ABA on reuse)
/// - bits 23..20: 4-bit object kind (`1`=AutoEvent, `2`=ManualEvent, `3`=Semaphore)
/// - bits 19.. 2: 18-bit slot index (`0..MAX_SLOTS`)
/// - bits  1.. 0: `0b11` (real Win32 kernel handles are always 4-byte aligned)
const FUTEX_TAG_SHIFT: u32 = 48;
const FUTEX_TAG: usize = 0x5A7E;
const FUTEX_GEN_SHIFT: u32 = 24;
const FUTEX_GEN_MASK: u32 = 0x00FF_FFFF;
const FUTEX_KIND_SHIFT: u32 = 20;
const FUTEX_KIND_MASK: u32 = 0xF;
const FUTEX_IDX_SHIFT: u32 = 2;
const FUTEX_IDX_MASK: usize = 0x3_FFFF;
const FUTEX_LOW_BITS: usize = 0b11;

const CHUNK_BITS: usize = 10;
const CHUNK_SIZE: usize = 1 << CHUNK_BITS;
const MAX_CHUNKS: usize = 64;
const MAX_SLOTS: usize = CHUNK_SIZE * MAX_CHUNKS;

const ALIVE_BIT: u32 = 1 << 31;
const OPS_MASK: u32 = !ALIVE_BIT;
const MAXIMUM_WAIT_OBJECTS: usize = 64;

/// Verified pure-in-process title `frame_event_create_auto` (`0x19ecd00`) call
/// sites (return address = call RVA + 5, since `0x19ecd00` tail-jumps directly
/// to `[CreateEventA]`):
/// - `0x01AD_0E0F`: RAGE job worker pool `wake_event` (8 Sim + 5 DrawPacket + all RAGE pools)
/// - `0x0258_AE06`: RAGE CPU job-group sync event `[this + 0x50]` created in
///   `0x258adc0` (`call 0x19ecd00` at `0x258ae01`), waited via `0x5098940` /
///   `0x1a3aaa0` (`WaitForSingleObject`), signaled via `0x500a24b` (`SetEvent`),
///   and closed in `0x580d46a` (`CloseHandle`).
/// - `0x043C_3945`: Subrender worker wake event `[r13 + 0x08]`
/// - `0x043C_394E`: Subrender worker done event `[r13 + 0x10]`
/// - `0x043C_39E1`: Subrender phase task completion events `[rbx + 0x18 + 0x30*i]`
///
/// None of these handles ever escape to `ID3D12Fence::SetEventOnCompletion`,
/// `OVERLAPPED` I/O, `DStorage`, or external host Win32 APIs.
const PURE_IN_PROCESS_EVENT_RETURNS: [usize; 5] = [
    0x01AD_0E0F,
    0x0258_AE06,
    0x043C_3945,
    0x043C_394E,
    0x043C_39E1,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum FutexKind {
    AutoEvent = 1,
    ManualEvent = 2,
    Semaphore = 3,
}

impl FutexKind {
    #[inline]
    fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::AutoEvent),
            2 => Some(Self::ManualEvent),
            3 => Some(Self::Semaphore),
            _ => None,
        }
    }
}

#[inline]
fn pack_meta(generation: u32, kind: FutexKind) -> u32 {
    (generation << 8) | u32::from(kind as u8)
}

#[inline]
fn encode_handle(generation: u32, kind: FutexKind, idx: usize) -> HANDLE {
    debug_assert!(generation >= 1 && generation <= FUTEX_GEN_MASK);
    debug_assert!(idx < MAX_SLOTS);
    let raw = (FUTEX_TAG << FUTEX_TAG_SHIFT)
        | ((generation as usize) << FUTEX_GEN_SHIFT)
        | ((kind as usize) << FUTEX_KIND_SHIFT)
        | (idx << FUTEX_IDX_SHIFT)
        | FUTEX_LOW_BITS;
    raw as HANDLE
}

#[inline]
fn is_futex_handle(handle: HANDLE) -> bool {
    let raw = handle as usize;
    (raw >> FUTEX_TAG_SHIFT) == FUTEX_TAG && (raw & 0b11) == FUTEX_LOW_BITS
}

#[inline]
fn decode_handle(handle: HANDLE) -> Option<(u32, FutexKind, usize)> {
    if !is_futex_handle(handle) {
        return None;
    }
    let raw = handle as usize;
    let generation = ((raw >> FUTEX_GEN_SHIFT) as u32) & FUTEX_GEN_MASK;
    let kind_raw = ((raw >> FUTEX_KIND_SHIFT) as u32) & FUTEX_KIND_MASK;
    let kind = FutexKind::from_raw(kind_raw as u8)?;
    let idx = (raw >> FUTEX_IDX_SHIFT) & FUTEX_IDX_MASK;
    (generation != 0 && idx < MAX_SLOTS).then_some((generation, kind, idx))
}

type WaitOnAddressFn =
    unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;
type WakeByAddressFn = unsafe extern "system" fn(*const c_void);

struct FutexApi {
    wait: WaitOnAddressFn,
    wake_single: WakeByAddressFn,
    wake_all: WakeByAddressFn,
}

fn futex_api() -> Option<&'static FutexApi> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleW, GetProcAddress, LoadLibraryW,
    };

    static API: OnceLock<Option<FutexApi>> = OnceLock::new();
    API.get_or_init(|| {
        const DLL: &[u16] = &[
            b'a' as u16, b'p' as u16, b'i' as u16, b'-' as u16, b'm' as u16, b's' as u16,
            b'-' as u16, b'w' as u16, b'i' as u16, b'n' as u16, b'-' as u16, b'c' as u16,
            b'o' as u16, b'r' as u16, b'e' as u16, b'-' as u16, b's' as u16, b'y' as u16,
            b'n' as u16, b'c' as u16, b'h' as u16, b'-' as u16, b'l' as u16, b'1' as u16,
            b'-' as u16, b'2' as u16, b'-' as u16, b'0' as u16, b'.' as u16, b'd' as u16,
            b'l' as u16, b'l' as u16, 0,
        ];
        // SAFETY: NUL-terminated API-set DLL name and symbol names; loaded API
        // set stays resident for the lifetime of the process.
        unsafe {
            let mut module = GetModuleHandleW(DLL.as_ptr());
            if module.is_null() {
                module = LoadLibraryW(DLL.as_ptr());
            }
            if module.is_null() {
                return None;
            }
            type Proc = unsafe extern "system" fn() -> isize;
            let wait = GetProcAddress(module, c"WaitOnAddress".as_ptr().cast())
                .map(|p| std::mem::transmute::<Proc, WaitOnAddressFn>(p))?;
            let wake_single = GetProcAddress(module, c"WakeByAddressSingle".as_ptr().cast())
                .map(|p| std::mem::transmute::<Proc, WakeByAddressFn>(p))?;
            let wake_all = GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast())
                .map(|p| std::mem::transmute::<Proc, WakeByAddressFn>(p))?;
            Some(FutexApi {
                wait,
                wake_single,
                wake_all,
            })
        }
    })
    .as_ref()
}

#[inline]
fn wait_on_u32(addr: &AtomicU32, undesired: u32, timeout_ms: u32) -> i32 {
    let Some(api) = futex_api() else {
        return 0;
    };
    // SAFETY: `addr` and `undesired` are valid 4-byte-aligned `u32` locations.
    unsafe {
        (api.wait)(
            (addr as *const AtomicU32).cast(),
            (&raw const undesired).cast(),
            size_of::<u32>(),
            timeout_ms,
        )
    }
}

#[inline]
fn wake_single_u32(addr: &AtomicU32) {
    if let Some(api) = futex_api() {
        // SAFETY: `addr` is a valid `AtomicU32` address.
        unsafe { (api.wake_single)((addr as *const AtomicU32).cast()) };
    }
}

#[inline]
fn wake_all_u32(addr: &AtomicU32) {
    if let Some(api) = futex_api() {
        // SAFETY: `addr` is a valid `AtomicU32` address.
        unsafe { (api.wake_all)((addr as *const AtomicU32).cast()) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SemaphoreWake {
    None,
    Single(u32),
    All,
}

#[inline]
fn choose_semaphore_wake(add: u32, waiters: u32) -> SemaphoreWake {
    if waiters == 0 || add == 0 {
        SemaphoreWake::None
    } else if add >= waiters || add > MAX_SEMAPHORE_SINGLE_WAKES {
        SemaphoreWake::All
    } else {
        SemaphoreWake::Single(add)
    }
}

/// Hot futex wait/signal atomics placed on their own dedicated 64-byte cache line.
#[repr(C, align(64))]
struct FutexHot {
    /// Event: `0` = unsignaled, `1` = signaled.
    /// Semaphore: current count `0..=max_count`.
    state: AtomicU32,
    /// Number of threads currently parked (or entering park) in `WaitOnAddress`.
    waiters: AtomicU32,
}

/// Handle-table lifecycle & ABA metadata placed on a separate 64-byte cache line
/// so `pin_handle`/`SlotPin::drop` RMWs on `live_and_ops` never steal exclusive
/// MESI ownership of `FutexHot` (`state`, `waiters`).
#[repr(C, align(64))]
struct FutexMeta {
    /// Semaphore maximum count (`0` for events).
    max_count: AtomicU32,
    /// Packed `(generation24 << 8) | kind8`; `0` while slot is free.
    meta: AtomicU32,
    /// Open handle reference count (`1` on create, `+1` on duplicate, `-1` on close).
    handle_refs: AtomicU32,
    /// Bit 31 (`ALIVE_BIT`) = live; bits 0..30 = active pinned operations.
    /// The slot is recycled only when `ALIVE_BIT == 0` and active ops hit `0`.
    live_and_ops: AtomicU32,
    /// Next generation assigned when this slot is allocated (monotonically advances, skipping 0).
    next_gen: AtomicU32,
}

/// Cache-line-separated, 128-byte-aligned user-mode futex backing a
/// `FutexEvent` or `FutexSemaphore`.
///
/// Alignment to 128 bytes confines Zen 4 adjacent-line prefetching to one slot
/// and separates `state`/`waiters` (`hot`, offset 0) from `live_and_ops`/handle
/// metadata (`ctrl`, offset 64).
#[repr(C, align(128))]
struct FutexSlot {
    hot: FutexHot,
    ctrl: FutexMeta,
}

const _: () = {
    assert!(align_of::<FutexHot>() == 64);
    assert!(size_of::<FutexHot>() == 64);
    assert!(align_of::<FutexMeta>() == 64);
    assert!(size_of::<FutexMeta>() == 64);
    assert!(align_of::<FutexSlot>() == 128);
    assert!(size_of::<FutexSlot>() == 128);
    assert!(std::mem::offset_of!(FutexSlot, hot) == 0);
    assert!(std::mem::offset_of!(FutexSlot, ctrl) == 64);
};

impl FutexSlot {
    fn new_empty() -> Self {
        Self {
            hot: FutexHot {
                state: AtomicU32::new(0),
                waiters: AtomicU32::new(0),
            },
            ctrl: FutexMeta {
                max_count: AtomicU32::new(0),
                meta: AtomicU32::new(0),
                handle_refs: AtomicU32::new(0),
                live_and_ops: AtomicU32::new(0),
                next_gen: AtomicU32::new(1),
            },
        }
    }

    #[inline]
    fn is_alive(&self) -> bool {
        (self.ctrl.live_and_ops.load(Ordering::Acquire) & ALIVE_BIT) != 0
    }

    #[inline]
    fn is_signaled(&self) -> bool {
        self.hot.state.load(Ordering::Acquire) != 0
    }

    #[inline]
    fn try_acquire(&self, kind: FutexKind) -> bool {
        match kind {
            FutexKind::AutoEvent => {
                // SeqCst load participates in the Dekker total order with
                // `waiters.fetch_add(1, SeqCst)` / `state.swap(1, SeqCst)`
                // (compiles to a plain `mov` on x86-64).
                if self.hot.state.load(Ordering::SeqCst) == 0 {
                    return false;
                }
                self.hot
                    .state
                    .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            }
            FutexKind::ManualEvent => self.hot.state.load(Ordering::SeqCst) != 0,
            FutexKind::Semaphore => {
                let mut cur = self.hot.state.load(Ordering::SeqCst);
                while cur != 0 {
                    match self.hot.state.compare_exchange_weak(
                        cur,
                        cur - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            if cur > 1 && self.hot.waiters.load(Ordering::Acquire) != 0 {
                                wake_single_u32(&self.hot.state);
                            }
                            return true;
                        }
                        Err(actual) => cur = actual,
                    }
                }
                false
            }
        }
    }

    fn wait(&self, kind: FutexKind, timeout_ms: u32, alertable: bool) -> u32 {
        // 1. Zero-syscall fast path.
        if self.try_acquire(kind) {
            return WAIT_OBJECT_0;
        }
        if timeout_ms == 0 {
            return WAIT_TIMEOUT;
        }
        if alertable && unsafe { SleepEx(0, 1) } == WAIT_IO_COMPLETION {
            return WAIT_IO_COMPLETION;
        }

        // Compute finite deadlines BEFORE spinning so any deschedule during the
        // brief user-mode poll counts toward the caller's timeout budget (still
        // zero QPC/`Instant::now()` calls for INFINITE waits).
        let deadline = (timeout_ms != INFINITE)
            .then(|| Instant::now() + Duration::from_millis(u64::from(timeout_ms)));

        // 2. Brief bare user-mode poll (64 iters ~0.8 µs on single-CCD, 512 iters
        //    ~6 µs on dual-CCD with dedicated CCD1 cores; zero QPC calls for
        //    INFINITE) before delegating to Windows 11 `RtlWaitOnAddress`.
        for i in 0..futex_fast_spins() {
            spin_loop();
            if self.hot.state.load(Ordering::Relaxed) != 0 && self.try_acquire(kind) {
                return WAIT_OBJECT_0;
            }
            if (i & 15) == 15 && deadline.is_some_and(|d| Instant::now() >= d) {
                return WAIT_TIMEOUT;
            }
        }
        if !self.is_alive() {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return WAIT_FAILED;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return WAIT_TIMEOUT;
        }

        // 3. Park in `WaitOnAddress` with SeqCst Dekker check against `waiters`.
        struct WaiterGuard<'a>(&'a AtomicU32);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }

        self.hot.waiters.fetch_add(1, Ordering::SeqCst);
        let _guard = WaiterGuard(&self.hot.waiters);

        loop {
            if self.try_acquire(kind) {
                return WAIT_OBJECT_0;
            }
            if !self.is_alive() {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                return WAIT_FAILED;
            }
            if alertable && unsafe { SleepEx(0, 1) } == WAIT_IO_COMPLETION {
                return WAIT_IO_COMPLETION;
            }
            let wait_ms = match deadline {
                None => INFINITE,
                Some(d) => {
                    let rem = d.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return WAIT_TIMEOUT;
                    }
                    let ms = rem.as_millis().min(u128::from(u32::MAX - 1)) as u32;
                    ms.max(1)
                }
            };
            let ok = wait_on_u32(&self.hot.state, 0, wait_ms);
            if ok == 0 {
                // SAFETY: reads thread-local Win32 last error.
                let err = unsafe { GetLastError() };
                if err == ERROR_TIMEOUT {
                    if self.try_acquire(kind) {
                        return WAIT_OBJECT_0;
                    }
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        return WAIT_TIMEOUT;
                    }
                }
            }
        }
    }

    fn set_event(&self, kind: FutexKind) -> bool {
        match kind {
            FutexKind::AutoEvent => {
                // Coalesce redundant `SetEvent` calls while already signaled:
                // any waiter parked on `state == 0` requires a `0 -> 1`
                // transition (`swap(1, SeqCst) == 0`), which participates in
                // the SeqCst Dekker total order with `waiters.fetch_add(1, SeqCst)`
                // and `try_acquire`'s `state.load(SeqCst)`.
                if self.hot.state.swap(1, Ordering::SeqCst) == 0
                    && self.hot.waiters.load(Ordering::SeqCst) != 0
                {
                    wake_single_u32(&self.hot.state);
                }
                true
            }
            FutexKind::ManualEvent => {
                if self.hot.state.swap(1, Ordering::SeqCst) == 0
                    && self.hot.waiters.load(Ordering::SeqCst) != 0
                {
                    wake_all_u32(&self.hot.state);
                }
                true
            }
            FutexKind::Semaphore => {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                false
            }
        }
    }

    fn reset_event(&self, kind: FutexKind) -> bool {
        match kind {
            FutexKind::AutoEvent | FutexKind::ManualEvent => {
                self.hot.state.store(0, Ordering::Release);
                true
            }
            FutexKind::Semaphore => {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                false
            }
        }
    }

    fn release_semaphore(
        &self,
        kind: FutexKind,
        release_count: i32,
        previous_count: *mut i32,
    ) -> bool {
        if kind != FutexKind::Semaphore {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return false;
        }
        if release_count <= 0 {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
            return false;
        }
        let add = release_count as u32;
        let max = self.ctrl.max_count.load(Ordering::Relaxed);
        let mut cur = self.hot.state.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(add).filter(|&n| n <= max) else {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_TOO_MANY_POSTS) };
                return false;
            };
            match self
                .hot
                .state
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Acquire)
            {
                Ok(_) => {
                    if !previous_count.is_null() {
                        // SAFETY: Win32 caller provided a valid writable `lpPreviousCount`.
                        unsafe { previous_count.write(cur as i32) };
                    }
                    match choose_semaphore_wake(add, self.hot.waiters.load(Ordering::SeqCst)) {
                        SemaphoreWake::None => {}
                        SemaphoreWake::Single(n) => {
                            for _ in 0..n {
                                wake_single_u32(&self.hot.state);
                            }
                        }
                        SemaphoreWake::All => wake_all_u32(&self.hot.state),
                    }
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

struct AllocState {
    next_slot: usize,
    free_list: Vec<usize>,
}

struct FutexTable {
    chunks: [OnceLock<Box<[FutexSlot; CHUNK_SIZE]>>; MAX_CHUNKS],
    alloc: Mutex<AllocState>,
}

static FUTEX_TABLE: FutexTable = FutexTable {
    chunks: [const { OnceLock::new() }; MAX_CHUNKS],
    alloc: Mutex::new(AllocState {
        next_slot: 0,
        free_list: Vec::new(),
    }),
};

impl FutexTable {
    #[inline]
    fn slot(&self, idx: usize) -> Option<&FutexSlot> {
        let chunk = self.chunks.get(idx >> CHUNK_BITS)?.get()?;
        Some(&chunk[idx & (CHUNK_SIZE - 1)])
    }

    fn alloc_slot(
        &self,
        kind: FutexKind,
        initial_state: u32,
        max_count: u32,
    ) -> Option<HANDLE> {
        if futex_api().is_none() {
            return None;
        }
        let idx = {
            let mut state = self.alloc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reused) = state.free_list.pop() {
                reused
            } else {
                if state.next_slot >= MAX_SLOTS {
                    return None;
                }
                let idx = state.next_slot;
                state.next_slot += 1;
                let chunk_idx = idx >> CHUNK_BITS;
                self.chunks[chunk_idx].get_or_init(|| {
                    let v: Vec<FutexSlot> =
                        (0..CHUNK_SIZE).map(|_| FutexSlot::new_empty()).collect();
                    v.into_boxed_slice()
                        .try_into()
                        .unwrap_or_else(|_| unreachable!())
                });
                idx
            }
        };
        let slot = self.slot(idx)?;
        let generation = slot.ctrl.next_gen.load(Ordering::Relaxed);
        let next_gen = if generation >= FUTEX_GEN_MASK {
            1
        } else {
            generation + 1
        };
        slot.ctrl.next_gen.store(next_gen, Ordering::Relaxed);
        slot.hot.state.store(initial_state, Ordering::Relaxed);
        slot.hot.waiters.store(0, Ordering::Relaxed);
        slot.ctrl.max_count.store(max_count, Ordering::Relaxed);
        slot.ctrl.handle_refs.store(1, Ordering::Relaxed);
        slot.ctrl.meta.store(pack_meta(generation, kind), Ordering::Relaxed);
        // Release store publishes all initialized fields before any `pin_handle`.
        slot.ctrl.live_and_ops.store(ALIVE_BIT, Ordering::Release);
        Some(encode_handle(generation, kind, idx))
    }

    fn recycle_slot(&self, idx: usize) {
        let mut state = self.alloc.lock().unwrap_or_else(|e| e.into_inner());
        state.free_list.push(idx);
    }
}

struct SlotPin {
    idx: usize,
    kind: FutexKind,
    slot: &'static FutexSlot,
}

impl Drop for SlotPin {
    fn drop(&mut self) {
        let prev = self.slot.ctrl.live_and_ops.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // `ALIVE_BIT` was already cleared and we were the last active op.
            self.slot.ctrl.meta.store(0, Ordering::Release);
            FUTEX_TABLE.recycle_slot(self.idx);
        }
    }
}

/// Validates and pins a futex pseudo-handle with ABA generation check.
fn pin_handle(handle: HANDLE) -> Option<SlotPin> {
    let (generation, kind, idx) = decode_handle(handle)?;
    let slot = FUTEX_TABLE.slot(idx)?;
    let mut cur = slot.ctrl.live_and_ops.load(Ordering::Acquire);
    loop {
        if (cur & ALIVE_BIT) == 0 || (cur & OPS_MASK) == OPS_MASK {
            return None;
        }
        match slot.ctrl.live_and_ops.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    let pin = SlotPin { idx, kind, slot };
    if slot.ctrl.meta.load(Ordering::Acquire) != pack_meta(generation, kind) {
        // Stale handle from an earlier generation of this slot; dropping `pin`
        // cleanly releases our temporary op count.
        drop(pin);
        return None;
    }
    Some(pin)
}

#[cfg(test)]
fn create_futex_event(manual_reset: bool, initial_state: bool) -> Option<HANDLE> {
    let kind = if manual_reset {
        FutexKind::ManualEvent
    } else {
        FutexKind::AutoEvent
    };
    FUTEX_TABLE.alloc_slot(kind, u32::from(initial_state), 0)
}

fn create_futex_semaphore(initial_count: i32, maximum_count: i32) -> Option<HANDLE> {
    if maximum_count <= 0 || initial_count < 0 || initial_count > maximum_count {
        return None;
    }
    FUTEX_TABLE.alloc_slot(
        FutexKind::Semaphore,
        initial_count as u32,
        maximum_count as u32,
    )
}

#[inline]
fn is_inheritable(attrs: *const SECURITY_ATTRIBUTES) -> bool {
    if attrs.is_null() {
        return false;
    }
    // SAFETY: Win32 caller provided a valid `SECURITY_ATTRIBUTES` pointer.
    unsafe { (*attrs).bInheritHandle != 0 }
}

/// `CreateEventA`: captures caller return address so verified pure-in-process
/// title constructors (`0x19ecd00` callers for RAGE job workers and Subrender
/// barriers) receive a user-mode `FutexEvent`, while all other events stay
/// kernel handles (preserving `ID3D12Fence::SetEventOnCompletion`, `OVERLAPPED`,
/// and external Win32 consumers).
#[unsafe(naked)]
extern "system" fn CreateEventA(
    _attrs: *const SECURITY_ATTRIBUTES,
    _manual_reset: i32,
    _initial_state: i32,
    _name: *const u8,
) -> HANDLE {
    core::arch::naked_asm!(
        "mov rax, [rsp]",
        "sub rsp, 0x38",
        "mov [rsp + 0x20], rax",
        "call {from}",
        "add rsp, 0x38",
        "ret",
        from = sym create_event_a_from,
    )
}

extern "system" fn create_event_a_from(
    attrs: *const SECURITY_ATTRIBUTES,
    manual_reset: i32,
    initial_state: i32,
    name: *const u8,
    caller: usize,
) -> HANDLE {
    if name.is_null() && !is_inheritable(attrs) {
        let place = runtime::main_image()
            .and_then(|base| caller.checked_sub(base))
            .unwrap_or(0);
        if PURE_IN_PROCESS_EVENT_RETURNS.contains(&place) {
            let kind = if manual_reset != 0 {
                FutexKind::ManualEvent
            } else {
                FutexKind::AutoEvent
            };
            if let Some(handle) = FUTEX_TABLE.alloc_slot(kind, u32::from(initial_state != 0), 0) {
                return handle;
            }
        }
    }
    // SAFETY: forwarding the title's arguments unchanged to the host API.
    unsafe { host_create_event_a(attrs, manual_reset, initial_state, name) }
}

extern "system" fn CreateSemaphoreW(
    attrs: *const SECURITY_ATTRIBUTES,
    initial_count: i32,
    maximum_count: i32,
    name: *const u16,
) -> HANDLE {
    if name.is_null()
        && !is_inheritable(attrs)
        && let Some(handle) = create_futex_semaphore(initial_count, maximum_count)
    {
        return handle;
    }
    // SAFETY: forwarding the title's arguments unchanged to the host API.
    unsafe { host_create_semaphore_w(attrs, initial_count, maximum_count, name) }
}

extern "system" fn CreateSemaphoreExW(
    attrs: *const SECURITY_ATTRIBUTES,
    initial_count: i32,
    maximum_count: i32,
    name: *const u16,
    flags: u32,
    desired_access: u32,
) -> HANDLE {
    if name.is_null()
        && flags == 0
        && !is_inheritable(attrs)
        && let Some(handle) = create_futex_semaphore(initial_count, maximum_count)
    {
        return handle;
    }
    // SAFETY: forwarding the title's arguments unchanged to the host API.
    unsafe {
        host_create_semaphore_ex_w(
            attrs,
            initial_count,
            maximum_count,
            name,
            flags,
            desired_access,
        )
    }
}

extern "system" fn SetEvent(handle: HANDLE) -> i32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        return i32::from(pin.slot.set_event(pin.kind));
    }
    // SAFETY: forwarding real kernel handle to host API.
    unsafe { host_set_event(handle) }
}

extern "system" fn ResetEvent(handle: HANDLE) -> i32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        return i32::from(pin.slot.reset_event(pin.kind));
    }
    // SAFETY: forwarding real kernel handle to host API.
    unsafe { host_reset_event(handle) }
}

extern "system" fn ReleaseSemaphore(
    handle: HANDLE,
    release_count: i32,
    previous_count: *mut i32,
) -> i32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        return i32::from(pin.slot.release_semaphore(
            pin.kind,
            release_count,
            previous_count,
        ));
    }
    // SAFETY: forwarding real kernel handle to host API.
    unsafe { host_release_semaphore(handle, release_count, previous_count) }
}

extern "system" fn CloseHandle(handle: HANDLE) -> i32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        let prev = pin
            .slot
            .ctrl
            .handle_refs
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |r| r.checked_sub(1));
        let Ok(prev_refs) = prev else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        if prev_refs == 1 {
            pin.slot.ctrl.live_and_ops.fetch_and(!ALIVE_BIT, Ordering::SeqCst);
            if pin.slot.hot.waiters.load(Ordering::SeqCst) != 0 {
                wake_all_u32(&pin.slot.hot.state);
            }
        }
        return 1;
    }
    // SAFETY: forwarding real kernel handle to host API.
    unsafe { host_close_handle(handle) }
}

fn is_current_process(process: HANDLE) -> bool {
    // SAFETY: `GetCurrentProcess` returns the pseudo-handle `-1`; `GetProcessId`
    // is safe for any valid process handle (returns 0 on invalid handles).
    unsafe {
        process == GetCurrentProcess()
            || (!process.is_null() && GetProcessId(process) == GetCurrentProcessId())
    }
}

extern "system" fn DuplicateHandle(
    source_process: HANDLE,
    source_handle: HANDLE,
    target_process: HANDLE,
    target_handle: *mut HANDLE,
    desired_access: u32,
    inherit_handle: i32,
    options: u32,
) -> i32 {
    if is_futex_handle(source_handle) {
        if !is_current_process(source_process)
            || !is_current_process(target_process)
            || inherit_handle != 0
        {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
            return 0;
        }
        let Some(pin) = pin_handle(source_handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return 0;
        };
        let close_source = (options & DUPLICATE_CLOSE_SOURCE) != 0;
        if target_handle.is_null() {
            if close_source {
                drop(pin);
                return CloseHandle(source_handle);
            }
            return 1;
        }
        if !close_source {
            let bumped = pin
                .slot
                .ctrl
                .handle_refs
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |r| {
                    if r == 0 || r == u32::MAX {
                        None
                    } else {
                        Some(r + 1)
                    }
                });
            if bumped.is_err() {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                return 0;
            }
        }
        // SAFETY: `target_handle` is non-null per Win32 contract.
        unsafe { target_handle.write(source_handle) };
        return 1;
    }
    // SAFETY: forwarding real kernel handle to host API.
    unsafe {
        host_duplicate_handle(
            source_process,
            source_handle,
            target_process,
            target_handle,
            desired_access,
            inherit_handle,
            options,
        )
    }
}

/// Non-blocking single-object wait returning `WAIT_OBJECT_0`, `WAIT_TIMEOUT`, or
/// `WAIT_FAILED`.
fn try_wait_any_handle(handle: HANDLE) -> u32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return WAIT_FAILED;
        };
        if pin.slot.try_acquire(pin.kind) {
            WAIT_OBJECT_0
        } else {
            WAIT_TIMEOUT
        }
    } else {
        // SAFETY: zero-timeout poll of real kernel handle.
        unsafe { host_wait_for_single_object(handle, 0) }
    }
}

/// Only pure-futex wait-any calls use the user-mode spin loop; mixed arrays
/// with kernel handles skip straight to the deadline-bounded wait loop so
/// kernel polls cannot overshoot short caller timeouts.
#[inline]
fn should_spin_wait_any(host_len: usize) -> bool {
    host_len == 0
}

/// Handles `WaitForMultipleObjects(Ex)` when at least one element of `handles`
/// is a futex pseudo-handle.
fn wait_multiple_with_futex(
    handles: &[HANDLE],
    wait_all: bool,
    timeout_ms: u32,
    alertable: bool,
) -> u32 {
    // Validate every futex handle upfront so invalid handles always fail fast.
    let mut host_handles = [std::ptr::null_mut(); MAXIMUM_WAIT_OBJECTS];
    let mut host_indices = [0u32; MAXIMUM_WAIT_OBJECTS];
    let mut host_len = 0usize;
    let mut first_futex: Option<HANDLE> = None;

    for (i, &h) in handles.iter().enumerate() {
        if is_futex_handle(h) {
            if pin_handle(h).is_none() {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                return WAIT_FAILED;
            }
            if first_futex.is_none() {
                first_futex = Some(h);
            }
        } else {
            host_handles[host_len] = h;
            host_indices[host_len] = i as u32;
            host_len += 1;
        }
    }

    let deadline = (timeout_ms != INFINITE)
        .then(|| Instant::now() + Duration::from_millis(u64::from(timeout_ms)));

    if wait_all {
        // Wait for each handle in sequence within the shared deadline.
        // For pure-futex zero-timeout calls, peek all first so a timeout does
        // not partially consume an auto-reset event or semaphore.
        if timeout_ms == 0 && host_len == 0 {
            for &h in handles {
                let Some(pin) = pin_handle(h) else {
                    // SAFETY: sets thread-local Win32 last error.
                    unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                    return WAIT_FAILED;
                };
                if !pin.slot.is_signaled() {
                    return WAIT_TIMEOUT;
                }
            }
        }
        for &h in handles {
            let rem_ms = match deadline {
                None => INFINITE,
                Some(d) => {
                    let rem = d.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        0
                    } else {
                        rem.as_millis().min(u128::from(u32::MAX - 1)) as u32
                    }
                }
            };
            let res = WaitForSingleObjectEx(h, rem_ms, i32::from(alertable));
            if res != WAIT_OBJECT_0 {
                return res;
            }
        }
        return WAIT_OBJECT_0;
    }

    // Wait-any: fast zero-timeout scan first.
    let poll_all = || -> Option<u32> {
        for (i, &h) in handles.iter().enumerate() {
            let res = try_wait_any_handle(h);
            if res == WAIT_OBJECT_0 {
                return Some(WAIT_OBJECT_0 + i as u32);
            }
            if res != WAIT_TIMEOUT {
                return Some(res);
            }
        }
        None
    };

    if let Some(res) = poll_all() {
        return res;
    }
    if timeout_ms == 0 {
        return WAIT_TIMEOUT;
    }

    // Brief bare user-mode poll ONLY for pure-futex arrays (zero kernel handle
    // syscalls); mixed arrays containing host kernel handles skip straight to
    // the deadline-bounded wait loop so kernel polling cannot overshoot tight
    // timeouts.
    if should_spin_wait_any(host_len) {
        for i in 0..futex_fast_spins() {
            spin_loop();
            if let Some(res) = poll_all() {
                return res;
            }
            if (i & 15) == 15 && deadline.is_some_and(|d| Instant::now() >= d) {
                return WAIT_TIMEOUT;
            }
        }
    }

    loop {
        if let Some(res) = poll_all() {
            return res;
        }
        if alertable && unsafe { SleepEx(0, 1) } == WAIT_IO_COMPLETION {
            return WAIT_IO_COMPLETION;
        }
        let slice_ms = match deadline {
            None => 1,
            Some(d) => {
                let rem = d.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return WAIT_TIMEOUT;
                }
                (rem.as_millis().min(1) as u32).max(1)
            }
        };
        if host_len > 0 {
            // Sleep on the host handles for up to 1 ms so host signals wake immediately.
            let res = unsafe {
                host_wait_for_multiple_objects_ex(
                    host_len as u32,
                    host_handles.as_ptr(),
                    0,
                    slice_ms,
                    i32::from(alertable),
                )
            };
            if res >= WAIT_OBJECT_0 && res < WAIT_OBJECT_0 + host_len as u32 {
                return WAIT_OBJECT_0 + host_indices[(res - WAIT_OBJECT_0) as usize];
            }
            if res != WAIT_TIMEOUT {
                return res;
            }
        } else if let Some(fh) = first_futex {
            let Some(pin) = pin_handle(fh) else {
                // SAFETY: sets thread-local Win32 last error.
                unsafe { SetLastError(ERROR_INVALID_HANDLE) };
                return WAIT_FAILED;
            };
            // Park briefly on the first futex so a signal on it wakes immediately.
            pin.slot.hot.waiters.fetch_add(1, Ordering::SeqCst);
            let _ = wait_on_u32(&pin.slot.hot.state, 0, slice_ms);
            pin.slot.hot.waiters.fetch_sub(1, Ordering::Release);
        }
    }
}

extern "system" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const HANDLE,
    wait_all: i32,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    if count == 0 || (count as usize) > MAXIMUM_WAIT_OBJECTS || handles.is_null() {
        // SAFETY: forward invalid parameter handling to host API.
        return unsafe {
            host_wait_for_multiple_objects_ex(count, handles, wait_all, timeout_ms, alertable)
        };
    }
    // SAFETY: `handles` points to `count` valid `HANDLE` entries per Win32 contract.
    let slice = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    if slice.len() == 1 {
        return WaitForSingleObjectEx(slice[0], timeout_ms, alertable);
    }
    if !slice.iter().any(|&h| is_futex_handle(h)) {
        // SAFETY: no futex pseudo-handles in array; pass straight through to host.
        return unsafe {
            host_wait_for_multiple_objects_ex(count, handles, wait_all, timeout_ms, alertable)
        };
    }
    wait_multiple_with_futex(slice, wait_all != 0, timeout_ms, alertable != 0)
}

extern "system" fn WaitForMultipleObjects(
    count: u32,
    handles: *const HANDLE,
    wait_all: i32,
    timeout_ms: u32,
) -> u32 {
    if count == 0 || (count as usize) > MAXIMUM_WAIT_OBJECTS || handles.is_null() {
        // SAFETY: forward invalid parameter handling to host API.
        return unsafe { host_wait_for_multiple_objects(count, handles, wait_all, timeout_ms) };
    }
    // SAFETY: `handles` points to `count` valid `HANDLE` entries per Win32 contract.
    let slice = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    if slice.len() == 1 {
        return WaitForSingleObject(slice[0], timeout_ms);
    }
    if !slice.iter().any(|&h| is_futex_handle(h)) {
        // SAFETY: no futex pseudo-handles in array; pass straight through to host.
        return unsafe { host_wait_for_multiple_objects(count, handles, wait_all, timeout_ms) };
    }
    wait_multiple_with_futex(slice, wait_all != 0, timeout_ms, false)
}

extern "system" fn SignalObjectAndWait(
    object_to_signal: HANDLE,
    object_to_wait_on: HANDLE,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    let sig_futex = is_futex_handle(object_to_signal);
    let wait_futex = is_futex_handle(object_to_wait_on);
    if !sig_futex && !wait_futex {
        // SAFETY: both are real kernel handles; pass straight through to host.
        return unsafe {
            host_signal_object_and_wait(object_to_signal, object_to_wait_on, timeout_ms, alertable)
        };
    }
    if sig_futex {
        let Some(pin) = pin_handle(object_to_signal) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return WAIT_FAILED;
        };
        let ok = match pin.kind {
            FutexKind::AutoEvent | FutexKind::ManualEvent => pin.slot.set_event(pin.kind),
            FutexKind::Semaphore => {
                pin.slot
                    .release_semaphore(pin.kind, 1, std::ptr::null_mut())
            }
        };
        if !ok {
            return WAIT_FAILED;
        }
    } else {
        // Signal a real kernel event/semaphore/mutex handle before waiting on futex.
        // SAFETY: real kernel handle.
        let ok = unsafe {
            host_set_event(object_to_signal) != 0
                || host_release_semaphore(object_to_signal, 1, std::ptr::null_mut()) != 0
                || windows_sys::Win32::System::Threading::ReleaseMutex(object_to_signal) != 0
        };
        if !ok {
            return WAIT_FAILED;
        }
    }
    WaitForSingleObjectEx(object_to_wait_on, timeout_ms, alertable)
}

// ============================================================================
// Legacy Opt-in Kernel Wait Polling (`LARP_WAIT_SPIN_US`)
// ============================================================================

/// Maximum spin window accepted from the environment. Longer windows
/// have already shown diminishing returns and can steal time from workers.
const MAX_WAIT_SPIN_US: u32 = 200;

/// Poll cadence while the title's wait is in its short spin window.
const WAIT_POLL_INTERVAL: Duration = Duration::from_micros(1);

/// Parse the opt-in spin window, keeping malformed values and unset values off.
/// Parsed saturating (see [`larp_core::config::parse_saturating_u128`]) so a
/// value past `u32::MAX` -- or past `u128::MAX` -- clamps to the cap like
/// any other too-large value, instead of failing to parse and reading as
/// off. The cap is applied before narrowing to `u32`.
fn parse_wait_spin_us(raw: Option<&str>) -> u32 {
    let parsed = raw.and_then(parse_saturating_u128).unwrap_or(0);
    parsed.min(u128::from(MAX_WAIT_SPIN_US)) as u32
}

/// The spin window is fixed at module initialization, before title imports are resolved.
fn wait_spin_us() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    *SPIN_US.get_or_init(|| {
        let raw = std::env::var("LARP_WAIT_SPIN_US").ok();
        let requested = raw.as_deref().and_then(parse_saturating_u128);
        let spin_us = parse_wait_spin_us(raw.as_deref());

        if let Some(requested) = requested {
            if requested > u128::from(MAX_WAIT_SPIN_US) {
                tracing::warn!(
                    requested_us = requested.min(u128::from(u64::MAX)) as u64,
                    max_us = MAX_WAIT_SPIN_US,
                    "LARP_WAIT_SPIN_US was clamped"
                );
            }
        } else if raw.is_some() {
            tracing::warn!("invalid LARP_WAIT_SPIN_US; wait polling remains disabled");
        }

        if spin_us != 0 {
            tracing::info!(
                spin_us,
                "opt-in title wait polling enabled (non-alertable single-object waits)"
            );
        }
        spin_us
    })
}

/// Poll a waitable object briefly before making the requested blocking wait.
///
/// A zero-timeout wait is not a peek: if the object is signaled, the call
/// performs the normal acquisition/auto-reset and that result belongs to
/// the caller. Only WAIT_TIMEOUT is safe to retry. If the object is signaled
/// after the last poll, it remains signaled for the final blocking wait.
///
/// A finite timeout can be extended by the spin window plus one in-flight poll;
/// INFINITE remains infinite because internal WAIT_TIMEOUT results are never returned.
#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, mut wait: impl FnMut(u32) -> u32) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }

    let deadline = Instant::now() + Duration::from_micros(u64::from(spin_us));
    let mut first_poll = true;
    loop {
        if !first_poll && Instant::now() >= deadline {
            break;
        }
        first_poll = false;

        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }

        let now = Instant::now();
        if now >= deadline {
            break;
        }

        let next_poll = now + WAIT_POLL_INTERVAL;
        while {
            let now = Instant::now();
            now < next_poll && now < deadline
        } {
            spin_loop();
        }
    }

    wait(timeout_ms)
}

/// Alertable waits are passed straight through so APC delivery remains exactly
/// the host API's responsibility.
#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }

    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

/// The title's `WaitForSingleObject`: fast user-mode path for futex handles,
/// optional `LARP_WAIT_SPIN_US` path for real kernel handles.
extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return WAIT_FAILED;
        };
        return pin.slot.wait(pin.kind, timeout_ms, false);
    }
    let spin_us = wait_spin_us();
    if spin_us == 0 {
        // SAFETY: forwarding real kernel handle to host API.
        return unsafe { host_wait_for_single_object(handle, timeout_ms) };
    }
    wait_with_spin(timeout_ms, spin_us, |timeout| unsafe {
        host_wait_for_single_object(handle, timeout)
    })
}

/// The title's `WaitForSingleObjectEx`: fast user-mode path for futex handles,
/// alertable kernel waits pass straight through to the host API.
extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    if is_futex_handle(handle) {
        let Some(pin) = pin_handle(handle) else {
            // SAFETY: sets thread-local Win32 last error.
            unsafe { SetLastError(ERROR_INVALID_HANDLE) };
            return WAIT_FAILED;
        };
        return pin.slot.wait(pin.kind, timeout_ms, alertable != 0);
    }
    let spin_us = wait_spin_us();
    if spin_us == 0 || alertable != 0 {
        // SAFETY: forwarding real kernel handle to host API.
        return unsafe { host_wait_for_single_object_ex(handle, timeout_ms, alertable) };
    }
    wait_ex_with_spin(timeout_ms, spin_us, alertable, |timeout, alertable| unsafe {
        host_wait_for_single_object_ex(handle, timeout, alertable)
    })
}

pub(crate) fn module() -> HleModule {
    // Eagerly resolve `wait_spin_us` at module init so its startup log appears
    // before title imports are bound, matching prior behavior.
    let _ = wait_spin_us();

    HleModule {
        name: "waits",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-synch-*",
            "api-ms-win-core-handle-*",
        ],
        exports: vec![
            hle_export!(Sleep),
            hle_export!(CreateEventA),
            hle_export!(CreateSemaphoreW),
            hle_export!(CreateSemaphoreExW),
            hle_export!(SetEvent),
            hle_export!(ResetEvent),
            hle_export!(ReleaseSemaphore),
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(SignalObjectAndWait),
            hle_export!(CloseHandle),
            hle_export!(DuplicateHandle),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};
    use windows_sys::Win32::Foundation::{
        CloseHandle as win_close_handle, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, ReleaseMutex, SetEvent as win_set_event,
    };

    #[test]
    fn spin_setting_is_off_by_default_and_bounded() {
        assert_eq!(parse_wait_spin_us(None), 0);
        assert_eq!(parse_wait_spin_us(Some("0")), 0);
        assert_eq!(parse_wait_spin_us(Some(" 50 ")), 50);
        assert_eq!(parse_wait_spin_us(Some("200")), 200);
        assert_eq!(parse_wait_spin_us(Some("201")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("4294967295")), MAX_WAIT_SPIN_US);
        // Past `u32::MAX`: clamps like the valid huge value above, not off.
        assert_eq!(parse_wait_spin_us(Some("4294967296")), MAX_WAIT_SPIN_US);
        // Past `u64::MAX`: still a positive overflow, so it saturates and
        // clamps to the cap instead of reading as off (`u64::MAX + 1`).
        assert_eq!(parse_wait_spin_us(Some("18446744073709551615")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("18446744073709551616")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("99999999999999999999999999")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("not-a-number")), 0);
        assert_eq!(parse_wait_spin_us(Some("-1")), 0);
    }

    #[test]
    fn signaled_poll_result_is_returned_without_a_second_wait() {
        let mut calls = Vec::new();
        let result = wait_with_spin(100, 50, |timeout| {
            calls.push(timeout);
            WAIT_OBJECT_0
        });

        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn zero_timeout_is_not_extended_by_the_spin_window() {
        let mut calls = Vec::new();
        let result = wait_with_spin(0, 50, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn disabled_spin_uses_the_original_timeout_once() {
        let mut calls = Vec::new();
        let result = wait_with_spin(17, 0, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [17]);
    }

    #[test]
    fn final_wait_keeps_the_callers_original_timeout() {
        for original_timeout in [17, u32::MAX] {
            let mut calls = Vec::new();
            let result = wait_with_spin(original_timeout, 1, |timeout| {
                calls.push(timeout);
                if timeout == 0 {
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            });

            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(calls.first(), Some(&0));
            assert_eq!(calls.last(), Some(&original_timeout));
        }
    }

    #[test]
    fn non_timeout_statuses_are_returned_without_retrying() {
        for status in [0x80, u32::MAX] {
            let mut calls = 0;
            let result = wait_with_spin(17, 50, |_| {
                calls += 1;
                status
            });

            assert_eq!(result, status);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn alertable_waits_bypass_polling() {
        let mut calls = Vec::new();
        let result = wait_ex_with_spin(17, 50, 1, |timeout, alertable| {
            calls.push((timeout, alertable));
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [(17, 1)]);
    }

    #[test]
    fn auto_reset_event_poll_consumes_the_signal_exactly_once() {
        // SAFETY: create and close an event owned by this test.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        // SAFETY: event is valid and owned by this test.
        assert_ne!(unsafe { win_set_event(event) }, 0);

        let result = wait_ex_with_spin(u32::MAX, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);

        // The successful poll was the caller's wait and consumed the auto-reset
        // signal; it must not be consumed a second time.
        // SAFETY: event remains valid until CloseHandle below.
        assert_eq!(
            unsafe { host_wait_for_single_object(event, 0) },
            WAIT_TIMEOUT
        );
        // SAFETY: close the handle created above.
        assert_ne!(unsafe { win_close_handle(event) }, 0);
    }

    #[test]
    fn abandoned_mutex_result_is_returned_and_ownership_is_granted_once() {
        // SAFETY: create and close a mutex owned by this test.
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, std::ptr::null()) };
        assert!(!mutex.is_null());

        let mutex_handle = mutex as usize;
        let owner = std::thread::spawn(move || {
            // SAFETY: the parent keeps the mutex handle open until this thread joins.
            assert_eq!(
                unsafe { host_wait_for_single_object(mutex_handle as HANDLE, u32::MAX) },
                WAIT_OBJECT_0
            );
            // Exiting while owning the mutex deliberately makes it abandoned.
        });
        owner.join().expect("mutex owner thread");

        let mut calls = Vec::new();
        let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| {
            calls.push(timeout);
            // SAFETY: the mutex remains valid and is not owned by another thread.
            unsafe { host_wait_for_single_object_ex(mutex, timeout, alertable) }
        });

        assert_eq!(result, 0x80); // WAIT_ABANDONED_0
        assert_eq!(calls, [0]);
        // SAFETY: WAIT_ABANDONED granted ownership to this thread.
        assert_ne!(unsafe { ReleaseMutex(mutex) }, 0);
        // SAFETY: close the mutex created above.
        assert_ne!(unsafe { win_close_handle(mutex) }, 0);
    }

    #[test]
    fn signal_after_the_spin_window_is_seen_by_the_final_wait() {
        // SAFETY: create an event shared with the signaling test thread.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let signal_handle = event as usize;
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            // SAFETY: the parent keeps the event alive until this thread joins.
            assert_ne!(unsafe { win_set_event(signal_handle as HANDLE) }, 0);
        });

        let result = wait_ex_with_spin(60_000, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);
        signaler.join().expect("event signaler thread");

        // SAFETY: close the handle created above after the signaler has joined.
        assert_ne!(unsafe { win_close_handle(event) }, 0);
    }

    #[test]
    fn futex_slot_is_cache_line_aligned_and_handles_cannot_collide_with_kernel_handles() {
        assert_eq!(align_of::<FutexHot>(), 64);
        assert_eq!(size_of::<FutexHot>(), 64);
        assert_eq!(align_of::<FutexMeta>(), 64);
        assert_eq!(size_of::<FutexMeta>(), 64);
        assert_eq!(align_of::<FutexSlot>(), 128);
        assert_eq!(size_of::<FutexSlot>(), 128);
        assert_eq!(std::mem::offset_of!(FutexSlot, hot), 0);
        assert_eq!(std::mem::offset_of!(FutexSlot, ctrl), 64);
        assert!(PURE_IN_PROCESS_EVENT_RETURNS.contains(&0x0258_AE06));

        // Real Win32 handles (null, INVALID_HANDLE_VALUE, small 4-byte-aligned indices, -2..-6)
        // must never match `is_futex_handle`.
        for raw in [
            0usize,
            4,
            0x100,
            0x00FF_FFFC,
            usize::MAX,
            usize::MAX - 1,
            usize::MAX - 5,
        ] {
            assert!(!is_futex_handle(raw as HANDLE), "raw={raw:#x}");
        }

        let ev = create_futex_event(false, false).expect("futex event");
        assert!(is_futex_handle(ev));
        assert_ne!(CloseHandle(ev), 0);
    }

    #[test]
    fn futex_auto_event_signal_reset_timeout_and_multi_thread_wake() {
        let ev = create_futex_event(false, false).expect("auto event");
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);
        assert_eq!(WaitForSingleObject(ev, 2), WAIT_TIMEOUT);

        // Signal twice -> auto-reset consumes exactly once.
        assert_ne!(SetEvent(ev), 0);
        assert_ne!(SetEvent(ev), 0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);

        // Set then Reset -> unsignaled.
        assert_ne!(SetEvent(ev), 0);
        assert_ne!(ResetEvent(ev), 0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);

        // Multi-thread ping-pong across 4 waiters (tests both spin wakeup and WaitOnAddress park).
        const WAITERS: usize = 4;
        const ROUNDS: usize = 64;
        let h_raw = ev as usize;
        let woken = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(Barrier::new(WAITERS + 1));
        let mut threads = Vec::new();
        for _ in 0..WAITERS {
            let w = Arc::clone(&woken);
            let r = Arc::clone(&ready);
            threads.push(std::thread::spawn(move || {
                r.wait();
                for _ in 0..ROUNDS {
                    assert_eq!(WaitForSingleObject(h_raw as HANDLE, 5_000), WAIT_OBJECT_0);
                    w.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        ready.wait();
        for target in 1..=(WAITERS * ROUNDS) {
            assert_ne!(SetEvent(ev), 0);
            let deadline = Instant::now() + Duration::from_secs(2);
            while woken.load(Ordering::Relaxed) < target {
                assert!(Instant::now() < deadline, "lost wakeup at target={target}");
                spin_loop();
            }
        }
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(woken.load(Ordering::Relaxed), WAITERS * ROUNDS);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);
        assert_ne!(CloseHandle(ev), 0);
    }

    #[test]
    fn futex_manual_event_wakes_all_waiters_until_reset() {
        let ev = create_futex_event(true, false).expect("manual event");
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);

        const WAITERS: usize = 6;
        let h_raw = ev as usize;
        let started = Arc::new(Barrier::new(WAITERS + 1));
        let mut threads = Vec::new();
        for _ in 0..WAITERS {
            let b = Arc::clone(&started);
            threads.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(WaitForSingleObject(h_raw as HANDLE, 5_000), WAIT_OBJECT_0);
            }));
        }
        started.wait();
        // Sleep briefly so all 6 waiters exit the fast spin and park in `WaitOnAddress`.
        std::thread::sleep(Duration::from_millis(2));
        assert_ne!(SetEvent(ev), 0);
        for t in threads {
            t.join().unwrap();
        }

        // Remains signaled for subsequent waits until ResetEvent.
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_OBJECT_0);
        assert_ne!(ResetEvent(ev), 0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);
        assert_ne!(CloseHandle(ev), 0);
    }

    #[test]
    fn futex_semaphore_counts_bounds_release_timeout_and_multi_thread_wake() {
        let sem = CreateSemaphoreExW(std::ptr::null(), 2, 4, std::ptr::null(), 0, 0x100002);
        assert!(is_futex_handle(sem));

        // Initial count = 2: two immediate acquires succeed, third times out.
        assert_eq!(WaitForSingleObject(sem, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(sem, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(sem, 0), WAIT_TIMEOUT);
        assert_eq!(WaitForSingleObject(sem, 2), WAIT_TIMEOUT);

        // Release 3 -> prev = 0, count = 3. Releasing 2 more exceeds max 4 -> fails with ERROR_TOO_MANY_POSTS.
        let mut prev = -1i32;
        assert_ne!(ReleaseSemaphore(sem, 3, &mut prev), 0);
        assert_eq!(prev, 0);
        assert_eq!(ReleaseSemaphore(sem, 2, &mut prev), 0);
        assert_eq!(unsafe { GetLastError() }, ERROR_TOO_MANY_POSTS);
        assert_eq!(ReleaseSemaphore(sem, 0, &mut prev), 0);
        assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_PARAMETER);

        // Drain all 3 permits.
        for _ in 0..3 {
            assert_eq!(WaitForSingleObject(sem, 0), WAIT_OBJECT_0);
        }
        assert_eq!(WaitForSingleObject(sem, 0), WAIT_TIMEOUT);

        // Multi-thread batch wake: 4 parked waiters woken by a single ReleaseSemaphore(4).
        let h_raw = sem as usize;
        let ready = Arc::new(Barrier::new(5));
        let mut threads = Vec::new();
        for _ in 0..4 {
            let b = Arc::clone(&ready);
            threads.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(WaitForSingleObject(h_raw as HANDLE, 5_000), WAIT_OBJECT_0);
            }));
        }
        ready.wait();
        std::thread::sleep(Duration::from_millis(2));
        assert_ne!(ReleaseSemaphore(sem, 4, &mut prev), 0);
        assert_eq!(prev, 0);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(WaitForSingleObject(sem, 0), WAIT_TIMEOUT);
        assert_ne!(CloseHandle(sem), 0);
    }

    #[test]
    fn futex_generation_prevents_aba_on_recycled_slots_and_duplicate_handle_refcounts() {
        let h1 = create_futex_event(false, true).expect("first handle");
        let (gen1, _, idx1) = decode_handle(h1).unwrap();

        // DuplicateHandle increments refcount: closing one handle keeps the object alive.
        let mut dup = std::ptr::null_mut();
        assert_ne!(
            DuplicateHandle(
                unsafe { GetCurrentProcess() },
                h1,
                unsafe { GetCurrentProcess() },
                &mut dup,
                0,
                0,
                0
            ),
            0
        );
        assert_eq!(dup, h1);
        assert_ne!(CloseHandle(h1), 0);
        // Still alive via `dup`.
        assert_eq!(WaitForSingleObject(dup, 0), WAIT_OBJECT_0);
        assert_ne!(CloseHandle(dup), 0);

        // Double close must fail cleanly with ERROR_INVALID_HANDLE.
        assert_eq!(CloseHandle(h1), 0);
        assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_HANDLE);

        // Reallocate slot (LIFO free list normally reuses `idx1` with incremented
        // generation; under parallel unit tests another test may claim `idx1`
        // between close and realloc, so assert generation bump whenever `idx1`
        // returns and always assert stale `h1` is rejected as ABA).
        let h2 = create_futex_event(false, true).expect("recycled handle");
        let (gen2, _, idx2) = decode_handle(h2).unwrap();
        assert_ne!(h2, h1);
        if idx2 == idx1 {
            assert_ne!(gen2, gen1);
        }

        // Stale `h1` must NOT operate on `h2` (ABA rejected!).
        assert_eq!(WaitForSingleObject(h1, 0), WAIT_FAILED);
        assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_HANDLE);
        assert_eq!(SetEvent(h1), 0);
        assert_eq!(CloseHandle(h1), 0);

        // Live `h2` still holds its initial signal untouched!
        assert_eq!(WaitForSingleObject(h2, 0), WAIT_OBJECT_0);
        assert_ne!(CloseHandle(h2), 0);
    }

    #[test]
    fn wait_for_multiple_objects_and_signal_object_and_wait_handle_futex_and_mixed_arrays() {
        let f1 = create_futex_event(false, false).expect("f1");
        let f2 = create_futex_event(false, false).expect("f2");
        let k1 = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!k1.is_null());

        // Wait-any on mixed [futex, kernel] array: signaling futex wakes index 0.
        let arr = [f1, k1];
        assert_eq!(WaitForMultipleObjects(2, arr.as_ptr(), 0, 0), WAIT_TIMEOUT);
        assert_ne!(SetEvent(f1), 0);
        assert_eq!(WaitForMultipleObjects(2, arr.as_ptr(), 0, 100), WAIT_OBJECT_0);

        // Signaling kernel handle wakes index 1.
        assert_ne!(unsafe { win_set_event(k1) }, 0);
        assert_eq!(
            WaitForMultipleObjects(2, arr.as_ptr(), 0, 100),
            WAIT_OBJECT_0 + 1
        );

        // Wait-all on pure futex array with zero timeout does not consume partial signal.
        assert_ne!(SetEvent(f1), 0);
        let farr = [f1, f2];
        assert_eq!(WaitForMultipleObjects(2, farr.as_ptr(), 1, 0), WAIT_TIMEOUT);
        assert_ne!(SetEvent(f2), 0);
        assert_eq!(WaitForMultipleObjects(2, farr.as_ptr(), 1, 100), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(f1, 0), WAIT_TIMEOUT);
        assert_eq!(WaitForSingleObject(f2, 0), WAIT_TIMEOUT);

        // SignalObjectAndWait across futex -> futex.
        assert_ne!(SetEvent(f2), 0);
        assert_eq!(SignalObjectAndWait(f1, f2, 100, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(f1, 0), WAIT_OBJECT_0);

        assert_ne!(CloseHandle(f1), 0);
        assert_ne!(CloseHandle(f2), 0);
        assert_ne!(unsafe { win_close_handle(k1) }, 0);
    }

    #[test]
    fn futex_auto_event_coalesced_set_event_never_loses_wakeups() {
        let ev = create_futex_event(false, false).expect("auto event");
        let h_raw = ev as usize;

        // Repeated SetEvent while already signaled coalesces cleanly into a single token.
        for _ in 0..8 {
            assert_ne!(SetEvent(ev), 0);
        }
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);

        // Concurrent signalers hammering SetEvent while a waiter parks repeatedly:
        // verifies coalesced `swap(1, SeqCst) == 0` never loses a wakeup.
        const ROUNDS: usize = 128;
        let done = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(Barrier::new(2));
        let waiter_done = Arc::clone(&done);
        let waiter_ready = Arc::clone(&ready);
        let waiter = std::thread::spawn(move || {
            waiter_ready.wait();
            for _ in 0..ROUNDS {
                assert_eq!(WaitForSingleObject(h_raw as HANDLE, 5_000), WAIT_OBJECT_0);
                waiter_done.fetch_add(1, Ordering::Release);
            }
        });

        ready.wait();
        for target in 1..=ROUNDS {
            // Double-signal to exercise both `0 -> 1` wake and `1 -> 1` coalescing.
            assert_ne!(SetEvent(ev), 0);
            assert_ne!(SetEvent(ev), 0);
            let deadline = Instant::now() + Duration::from_secs(2);
            while done.load(Ordering::Acquire) < target {
                assert!(Instant::now() < deadline, "lost wakeup at target={target}");
                spin_loop();
            }
        }
        waiter.join().unwrap();
        assert_eq!(done.load(Ordering::Acquire), ROUNDS);
        assert_ne!(CloseHandle(ev), 0);
    }

    #[test]
    fn futex_semaphore_bounded_wake_policy_and_partial_release() {
        assert_eq!(choose_semaphore_wake(1, 0), SemaphoreWake::None);
        assert_eq!(choose_semaphore_wake(0, 4), SemaphoreWake::None);
        assert_eq!(choose_semaphore_wake(1, 8), SemaphoreWake::Single(1));
        assert_eq!(choose_semaphore_wake(2, 8), SemaphoreWake::Single(2));
        assert_eq!(
            choose_semaphore_wake(MAX_SEMAPHORE_SINGLE_WAKES, MAX_SEMAPHORE_SINGLE_WAKES + 1),
            SemaphoreWake::Single(MAX_SEMAPHORE_SINGLE_WAKES)
        );
        assert_eq!(
            choose_semaphore_wake(MAX_SEMAPHORE_SINGLE_WAKES + 1, MAX_SEMAPHORE_SINGLE_WAKES + 4),
            SemaphoreWake::All
        );
        assert_eq!(choose_semaphore_wake(4, 4), SemaphoreWake::All);
        assert_eq!(choose_semaphore_wake(5, 4), SemaphoreWake::All);

        // Partial release of 2 permits to 4 parked waiters wakes exactly 2,
        // and the subsequent release of 2 wakes the remaining 2.
        let sem = CreateSemaphoreW(std::ptr::null(), 0, 8, std::ptr::null());
        assert!(is_futex_handle(sem));
        let h_raw = sem as usize;
        let woken = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(Barrier::new(5));
        let mut threads = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&woken);
            let r = Arc::clone(&ready);
            threads.push(std::thread::spawn(move || {
                r.wait();
                assert_eq!(WaitForSingleObject(h_raw as HANDLE, 5_000), WAIT_OBJECT_0);
                w.fetch_add(1, Ordering::Release);
            }));
        }
        ready.wait();
        std::thread::sleep(Duration::from_millis(2));
        assert_ne!(ReleaseSemaphore(sem, 2, std::ptr::null_mut()), 0);
        let deadline = Instant::now() + Duration::from_secs(2);
        while woken.load(Ordering::Acquire) < 2 {
            assert!(Instant::now() < deadline, "partial semaphore release stalled");
            spin_loop();
        }
        assert_eq!(woken.load(Ordering::Acquire), 2);
        assert_ne!(ReleaseSemaphore(sem, 2, std::ptr::null_mut()), 0);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(woken.load(Ordering::Acquire), 4);
        assert_ne!(CloseHandle(sem), 0);
    }

    #[test]
    fn mixed_wait_any_skips_spin_loop_and_handles_timeout_and_host_signal() {
        // Pure-futex arrays may spin; any array containing kernel handles must not.
        assert!(should_spin_wait_any(0));
        assert!(!should_spin_wait_any(1));
        assert!(!should_spin_wait_any(63));

        let futex_ev = CreateSemaphoreW(std::ptr::null(), 0, 1, std::ptr::null());
        assert!(is_futex_handle(futex_ev));
        // SAFETY: anonymous unsignaled manual-reset host event.
        let host_ev = unsafe { host_create_event_a(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!host_ev.is_null());

        let handles = [futex_ev, host_ev];
        assert_eq!(WaitForMultipleObjects(2, handles.as_ptr(), 0, 1), WAIT_TIMEOUT);
        // SAFETY: valid host event.
        assert_ne!(unsafe { host_set_event(host_ev) }, 0);
        assert_eq!(WaitForMultipleObjects(2, handles.as_ptr(), 0, 100), WAIT_OBJECT_0 + 1);

        assert_ne!(CloseHandle(futex_ev), 0);
        // SAFETY: valid host event.
        assert_ne!(unsafe { host_close_handle(host_ev) }, 0);
    }

    #[test]
    fn futex_fast_spins_stays_compact_to_avoid_spin_burn() {
        assert_eq!(futex_fast_spins(), 64);
    }

    #[test]
    fn pacer_busy_percent_handles_zero_wall_thresholds_and_large_deltas() {
        assert_eq!(pacer_busy_percent(1_000, 0), None);
        assert_eq!(pacer_busy_percent(0, 1_000), Some(0));
        assert_eq!(pacer_busy_percent(299, 1_000), Some(29));
        assert_eq!(pacer_busy_percent(300, 1_000), Some(30));
        assert_eq!(pacer_busy_percent(u64::MAX / 2, u64::MAX), Some(49));
        assert_eq!(pacer_busy_percent(u64::MAX, 1), Some(u64::MAX));
    }

    #[test]
    fn try_claim_pacer_slot_caps_concurrently_at_limit_and_allows_rollback() {
        let counter = AtomicU32::new(0);
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(!try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert_eq!(counter.load(Ordering::Acquire), MAX_PACER_THREADS);

        counter.fetch_sub(1, Ordering::AcqRel);
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(!try_claim_pacer_slot(&counter, MAX_PACER_THREADS));

        let concurrent = std::sync::Arc::new(AtomicU32::new(0));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let mut wins = 0u32;
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = std::sync::Arc::clone(&concurrent);
                let b = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    u32::from(try_claim_pacer_slot(&c, MAX_PACER_THREADS))
                })
            })
            .collect();
        for h in handles {
            wins += h.join().expect("pacer slot claim thread panicked");
        }
        assert_eq!(wins, MAX_PACER_THREADS);
        assert_eq!(concurrent.load(Ordering::Acquire), MAX_PACER_THREADS);
    }
}
