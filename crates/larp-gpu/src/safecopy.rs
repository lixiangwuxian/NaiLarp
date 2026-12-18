//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied in place with unrolled leaf SIMD loops
//! (64B-unrolled SSE2 baseline, 128B-unrolled 32B-aligned-dst AVX2 when
//! available, 256B-unrolled 64B-aligned-dst AVX-512F when available), only
//! where the source is known readable from our own notes, decided before the
//! copy (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error within the copy routine's load/store range sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    ".seh_endprologue",
    "test r8, r8",
    "jz 9f",
    ".globl larp_read_in_place_fast_start",
    "larp_read_in_place_fast_start:",
    "cmp r8, 64",
    "jb 3f",
    "mov r9, r8",
    "lea r10, [rdx + r8 - 64]",
    "lea r11, [rcx + r8 - 64]",
    "sub r9, 64",
    "jz 2f",
    "1:",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmm1, xmmword ptr [rdx + 16]",
    "movdqu xmm2, xmmword ptr [rdx + 32]",
    "movdqu xmm3, xmmword ptr [rdx + 48]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + 16], xmm1",
    "movdqu xmmword ptr [rcx + 32], xmm2",
    "movdqu xmmword ptr [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r9, 64",
    "ja 1b",
    "2:",
    "movdqu xmm0, xmmword ptr [r10]",
    "movdqu xmm1, xmmword ptr [r10 + 16]",
    "movdqu xmm2, xmmword ptr [r10 + 32]",
    "movdqu xmm3, xmmword ptr [r10 + 48]",
    "movdqu xmmword ptr [r11], xmm0",
    "movdqu xmmword ptr [r11 + 16], xmm1",
    "movdqu xmmword ptr [r11 + 32], xmm2",
    "movdqu xmmword ptr [r11 + 48], xmm3",
    "xor eax, eax",
    "ret",
    "3:",
    "cmp r8, 32",
    "jb 4f",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmm1, xmmword ptr [rdx + 16]",
    "movdqu xmm2, xmmword ptr [rdx + r8 - 32]",
    "movdqu xmm3, xmmword ptr [rdx + r8 - 16]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + 16], xmm1",
    "movdqu xmmword ptr [rcx + r8 - 32], xmm2",
    "movdqu xmmword ptr [rcx + r8 - 16], xmm3",
    "xor eax, eax",
    "ret",
    "4:",
    "cmp r8, 16",
    "jb 5f",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmm1, xmmword ptr [rdx + r8 - 16]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + r8 - 16], xmm1",
    "xor eax, eax",
    "ret",
    "5:",
    "cmp r8, 8",
    "jb 6f",
    "mov rax, qword ptr [rdx]",
    "mov r9, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], rax",
    "mov qword ptr [rcx + r8 - 8], r9",
    "xor eax, eax",
    "ret",
    "6:",
    "cmp r8, 4",
    "jb 7f",
    "mov eax, dword ptr [rdx]",
    "mov r9d, dword ptr [rdx + r8 - 4]",
    "mov dword ptr [rcx], eax",
    "mov dword ptr [rcx + r8 - 4], r9d",
    "xor eax, eax",
    "ret",
    "7:",
    "cmp r8, 2",
    "jb 8f",
    "movzx eax, word ptr [rdx]",
    "movzx r9d, word ptr [rdx + r8 - 2]",
    "mov word ptr [rcx], ax",
    "mov word ptr [rcx + r8 - 2], r9w",
    "xor eax, eax",
    "ret",
    "8:",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    ".globl larp_read_in_place_fast_end",
    "larp_read_in_place_fast_end:",
    "9:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_fast_fault",
    "larp_read_in_place_fast_fault:",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_in_place_avx2",
    ".def larp_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2",
    "larp_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx2_start",
    "larp_read_in_place_avx2_start:",
    "lea r10, [rdx + r8 - 128]",
    "lea r11, [rcx + r8 - 128]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "mov rax, rcx",
    "and eax, 31",
    "mov r9d, 32",
    "sub r9, rax",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    "cmp r8, 128",
    "jbe 2f",
    "sub r8, 128",
    "1:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "ja 1b",
    "2:",
    "vmovdqu ymm0, ymmword ptr [r10]",
    "vmovdqu ymm1, ymmword ptr [r10 + 32]",
    "vmovdqu ymm2, ymmword ptr [r10 + 64]",
    "vmovdqu ymm3, ymmword ptr [r10 + 96]",
    "vmovdqu ymmword ptr [r11], ymm0",
    "vmovdqu ymmword ptr [r11 + 32], ymm1",
    "vmovdqu ymmword ptr [r11 + 64], ymm2",
    "vmovdqu ymmword ptr [r11 + 96], ymm3",
    ".globl larp_read_in_place_avx2_end",
    "larp_read_in_place_avx2_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_fault",
    "larp_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_in_place_avx512",
    ".def larp_read_in_place_avx512; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx512",
    "larp_read_in_place_avx512:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx512_start",
    "larp_read_in_place_avx512_start:",
    "lea r10, [rdx + r8 - 256]",
    "lea r11, [rcx + r8 - 256]",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "mov rax, rcx",
    "and eax, 63",
    "mov r9d, 64",
    "sub r9, rax",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    "cmp r8, 256",
    "jbe 2f",
    "sub r8, 256",
    "1:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "ja 1b",
    "2:",
    "vmovdqu64 zmm0, zmmword ptr [r10]",
    "vmovdqu64 zmm1, zmmword ptr [r10 + 64]",
    "vmovdqu64 zmm2, zmmword ptr [r10 + 128]",
    "vmovdqu64 zmm3, zmmword ptr [r10 + 192]",
    "vmovdqu64 zmmword ptr [r11], zmm0",
    "vmovdqu64 zmmword ptr [r11 + 64], zmm1",
    "vmovdqu64 zmmword ptr [r11 + 128], zmm2",
    "vmovdqu64 zmmword ptr [r11 + 192], zmm3",
    ".globl larp_read_in_place_avx512_end",
    "larp_read_in_place_avx512_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx512_fault",
    "larp_read_in_place_avx512_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Copies `len` bytes forward from `src` to `dst` using SSE2/register ops;
    /// 0 if done, 1 if a page faulted (part of `dst` may be written). `src`
    /// and `dst` must not overlap (forward copy, not `memmove`-safe).
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Copies `len >= 128` bytes forward from `src` to `dst` using a
    /// 128B-unrolled 32B-aligned-dst AVX2 loop; 0 if done, 1 if a page faulted.
    fn larp_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Copies `len >= 256` bytes forward from `src` to `dst` using a
    /// 256B-unrolled 64B-aligned-dst AVX-512F loop; 0 if done, 1 if a page faulted.
    fn larp_read_in_place_avx512(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// The SSE2/register copy range, and where a fault in it goes on.
    static larp_read_in_place_fast_start: u8;
    static larp_read_in_place_fast_end: u8;
    static larp_read_in_place_fast_fault: u8;
    /// The AVX2 bulk copy range, and where a fault in it goes on.
    static larp_read_in_place_avx2_start: u8;
    static larp_read_in_place_avx2_end: u8;
    static larp_read_in_place_avx2_fault: u8;
    /// The AVX-512F bulk copy range, and where a fault in it goes on.
    static larp_read_in_place_avx512_start: u8;
    static larp_read_in_place_avx512_end: u8;
    static larp_read_in_place_avx512_fault: u8;
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static AVX2: AtomicU8 = AtomicU8::new(0);
    match AVX2.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::arch::is_x86_feature_detected!("avx2");
            AVX2.store(if detected { 2 } else { 1 }, Relaxed);
            detected
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512f() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static AVX512F: AtomicU8 = AtomicU8::new(0);
    match AVX512F.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::arch::is_x86_feature_detected!("avx512f");
            AVX512F.store(if detected { 2 } else { 1 }, Relaxed);
            detected
        }
    }
}

/// Dispatches `len >= 256` copies to the 256B-unrolled 64B-aligned-dst AVX-512F
/// loop when supported (exact cache-line stores to Write-Combined D3D12 upload
/// buffers), `len >= 128` copies to the 128B-unrolled 32B-aligned-dst AVX2 loop
/// when supported, and falls back to the 64B-unrolled SSE2/register routine
/// otherwise.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    if len >= 256 && has_avx512f() {
        // SAFETY: caller guarantees `dst` is valid writable memory of `len`
        // bytes, `len >= 256`, AVX-512F (with OS ZMM state) is available, and
        // the VEH is installed.
        unsafe { larp_read_in_place_avx512(dst, src, len) }
    } else if len >= 128 && has_avx2() {
        // SAFETY: caller guarantees `dst` is valid writable memory of `len`
        // bytes, `len >= 128`, AVX2 is available, and the VEH is installed.
        unsafe { larp_read_in_place_avx2(dst, src, len) }
    } else {
        // SAFETY: caller guarantees `dst` is valid writable memory of `len`
        // bytes and the VEH is installed.
        unsafe { larp_read_in_place(dst, src, len) }
    }
}

#[cfg(target_arch = "x86_64")]
static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
#[inline]
fn install() {
    if INSTALLED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    install_slow();
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn install_slow() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let fast_start = std::ptr::addr_of!(larp_read_in_place_fast_start) as usize;
            let fast_end = std::ptr::addr_of!(larp_read_in_place_fast_end) as usize;
            if rip >= fast_start && rip < fast_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_fast_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let avx2_start = std::ptr::addr_of!(larp_read_in_place_avx2_start) as usize;
            let avx2_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
            if rip >= avx2_start && rip < avx2_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let avx512_start = std::ptr::addr_of!(larp_read_in_place_avx512_start) as usize;
            let avx512_end = std::ptr::addr_of!(larp_read_in_place_avx512_end) as usize;
            if rip >= avx512_start && rip < avx512_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_avx512_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted within our copy routines to that routine's failure return.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
    INSTALLED.store(true, std::sync::atomic::Ordering::Release);
}

/// Returns `true` when `rip` lies inside the in-place copy routines whose
/// page faults are intentionally caught and redirected by [`on_fault`].
#[cfg(target_arch = "x86_64")]
pub(crate) fn is_fault_rip(rip: usize) -> bool {
    let fast_start = std::ptr::addr_of!(larp_read_in_place_fast_start) as usize;
    let fast_end = std::ptr::addr_of!(larp_read_in_place_fast_end) as usize;
    let avx2_start = std::ptr::addr_of!(larp_read_in_place_avx2_start) as usize;
    let avx2_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
    let avx512_start = std::ptr::addr_of!(larp_read_in_place_avx512_start) as usize;
    let avx512_end = std::ptr::addr_of!(larp_read_in_place_avx512_end) as usize;
    (fast_start..fast_end).contains(&rip)
        || (avx2_start..avx2_end).contains(&rip)
        || (avx512_start..avx512_end).contains(&rip)
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn is_fault_rip(_rip: usize) -> bool {
    false
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    #[cfg(feature = "diagnostics")]
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
#[cfg(feature = "diagnostics")]
const NOT_STEP: u8 = u8::MAX;

#[cfg(feature = "diagnostics")]
thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Step {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
#[inline]
pub(crate) fn step() -> Step {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
#[inline]
pub(crate) fn step_read(how: u8) {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = how;
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Outcome of an in-place title memory read ([`read_checked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadOutcome {
    /// Source bytes were copied in place and verified live across the copy.
    Copied,
    /// Source overlapped a streaming-arena warm-pool / released page (or
    /// suffered a concurrent release/ABA mid-copy); caller MUST treat the read
    /// as failed without falling back to the kernel.
    DeadWarm,
    /// Source could not be read in place (outside fast paths, remapping in
    /// progress, or non-arena fault); caller should fall back to the kernel.
    FallbackKernel,
}

/// Copies `len` bytes of title memory at `src` to `dst` with the in-place
/// copy routine and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written) or if a streaming-arena page was warm-released / reallocated
/// across the copy (`crate::pager::warm_read_before` / `warm_read_after`):
/// the caller then reads through the kernel or gives up. `dst` is mapped
/// writable memory of ours of `len` bytes that does not overlap
/// `[src, src + len)` (forward copy, not `memmove`-safe).
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let guard = crate::pager::warm_read_before(src as usize, len);
        if guard.is_dead() {
            return false;
        }
        install();
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        let ok = unsafe { copy_in_place(dst, src, len) == 0 };
        ok && crate::pager::warm_read_after(src as usize, len, &guard)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place, distinguishing
/// [`ReadOutcome::Copied`], [`ReadOutcome::DeadWarm`] (streaming-arena warm-pool
/// release or mid-copy ABA — must NOT fall back to `ReadProcessMemory`), and
/// [`ReadOutcome::FallbackKernel`]. `dst` is mapped writable memory of ours of
/// `len` bytes that does not overlap `[src, src + len)` (forward copy, not
/// `memmove`-safe).
/// Like [`read_checked`], reusing an already-captured streaming-arena
/// [`crate::pager::WarmReadGuard`] so an in-place attempt and any subsequent
/// kernel fallback share the exact same pre-read generation snapshot.
pub(crate) fn read_checked_with_guard(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    guard: &crate::pager::WarmReadGuard,
) -> ReadOutcome {
    if guard.is_dead() {
        return ReadOutcome::DeadWarm;
    }
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // A heap the title committed at its reservation: no view of the
        // runtime's, so nothing there is remapped or guarded and neither is
        // asked.
        if crate::regions::in_committed_heap(src as usize, len) {
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; the source is committed readable memory of the
            // title's for the run (a fault goes to the failure return).
            let done = crate::vmcalls::timed(
                || unsafe { copy_in_place(dst, src, len) } == 0,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            if !crate::pager::warm_read_after(src as usize, len, guard) {
                return ReadOutcome::DeadWarm;
            }
            if done {
                step_read(how::HEAPS);
                return ReadOutcome::Copied;
            }
            step_read(how::FAULTED);
            return ReadOutcome::FallbackKernel;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return ReadOutcome::FallbackKernel;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return ReadOutcome::FallbackKernel;
            }
            how::GUARDS
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        let done = crate::vmcalls::timed(
            || unsafe { copy_in_place(dst, src, len) } == 0,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        if !crate::pager::warm_read_after(src as usize, len, guard) {
            return ReadOutcome::DeadWarm;
        }
        if done {
            step_read(taken);
            ReadOutcome::Copied
        } else {
            step_read(how::FAULTED);
            ReadOutcome::FallbackKernel
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        ReadOutcome::FallbackKernel
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place, returning
/// [`ReadOutcome::Copied`], [`ReadOutcome::DeadWarm`] (streaming-arena warm-pool
/// release or mid-copy ABA — must NOT fall back to `ReadProcessMemory`), and
/// [`ReadOutcome::FallbackKernel`]. `dst` is mapped writable memory of ours of
/// `len` bytes.
#[cfg(test)]
pub(crate) fn read_checked(src: *const u8, dst: *mut u8, len: usize) -> ReadOutcome {
    let guard = crate::pager::warm_read_before(src as usize, len);
    read_checked_with_guard(src, dst, len, &guard)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{copy_known, has_avx512f, install, larp_read_in_place, larp_read_in_place_avx512};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };

    #[test]
    fn copy_known_matches_every_small_medium_and_bulk_size_and_alignment() {
        let mut src = vec![0u8; 8192 + 64];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(13) ^ (i >> 5)) as u8;
        }
        let mut dst = vec![0xAAu8; 8192 + 64];
        let mut sizes: Vec<usize> = (0..=165).collect();
        sizes.extend([
            191, 192, 193, 255, 256, 257, 287, 288, 289, 511, 512, 1024, 2047, 2048, 2049, 4096, 8192,
        ]);
        for &len in &sizes {
            for dst_align in [0usize, 1, 3, 7, 15, 16, 31] {
                let src_align = (dst_align * 5 + 3) % 32;
                dst.fill(0xAA);
                let ok = copy_known(
                    unsafe { src.as_ptr().add(src_align) },
                    unsafe { dst.as_mut_ptr().add(dst_align) },
                    len,
                );
                assert!(ok, "copy_known failed for len={len} src_align={src_align} dst_align={dst_align}");
                assert_eq!(&dst[..dst_align], &vec![0xAA; dst_align][..], "underflow len={len} dst_align={dst_align}");
                assert_eq!(
                    &dst[dst_align..dst_align + len],
                    &src[src_align..src_align + len],
                    "mismatch len={len} src_align={src_align} dst_align={dst_align}"
                );
                assert_eq!(
                    dst[dst_align + len], 0xAA,
                    "overflow len={len} dst_align={dst_align}"
                );
            }
        }
    }

    #[test]
    fn sse2_bulk_path_matches_and_recovers_from_faults_above_2048() {
        install();
        const PAGE: usize = 4096;
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE * 3, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        let mut old = 0u32;
        unsafe {
            assert_ne!(VirtualProtect(base.cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
            assert_ne!(VirtualProtect(base.add(PAGE * 2).cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
        }
        let mid = unsafe { base.add(PAGE) };
        let mid_slice = unsafe { std::slice::from_raw_parts_mut(mid, PAGE) };
        for (i, b) in mid_slice.iter_mut().enumerate() {
            *b = (i.wrapping_mul(29).wrapping_add(7)) as u8;
        }
        let mut dst = vec![0x55u8; PAGE * 2 + 64];

        for len in [64usize, 128, 129, 256, 2048, 2049, 3072, PAGE] {
            for dst_align in [0usize, 1, 15, 31] {
                dst.fill(0x55);
                let ok = unsafe { larp_read_in_place(dst.as_mut_ptr().add(dst_align), mid, len) == 0 };
                assert!(ok, "sse2 copy failed len={len} dst_align={dst_align}");
                assert_eq!(&dst[dst_align..dst_align + len], &mid_slice[..len]);
                assert_eq!(dst[dst_align + len], 0x55);
            }
        }
        let bad = unsafe { base.add(PAGE * 2) };
        for len in [128usize, 2048, 2049, PAGE] {
            assert_ne!(unsafe { larp_read_in_place(dst.as_mut_ptr(), bad, len) }, 0, "expected fault on NOACCESS len={len}");
            let straddle = unsafe { bad.sub(len / 2) };
            assert_ne!(unsafe { larp_read_in_place(dst.as_mut_ptr(), straddle, len) }, 0, "expected fault straddling len={len}");
        }
        unsafe {
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn copy_known_bounds_and_fault_recovery_across_fast_and_rep_paths() {
        const PAGE: usize = 4096;
        // Allocate 3 pages: [NOACCESS | READWRITE | NOACCESS] so any 1-byte
        // out-of-bounds read traps, and crossing into the trailing page tests
        // fault recovery across every fast-path size tier and `rep movsb`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE * 3, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        let mut old = 0u32;
        unsafe {
            assert_ne!(VirtualProtect(base.cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
            assert_ne!(VirtualProtect(base.add(PAGE * 2).cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
        }
        let mid = unsafe { base.add(PAGE) };
        let mid_slice = unsafe { std::slice::from_raw_parts_mut(mid, PAGE) };
        for (i, b) in mid_slice.iter_mut().enumerate() {
            *b = (i.wrapping_mul(17).wrapping_add(5)) as u8;
        }
        let mut dst = vec![0u8; PAGE * 2];

        // Valid reads flush against both page boundaries must succeed without faulting.
        for len in [1usize, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 128, 2048, 2049, PAGE] {
            assert!(copy_known(mid, dst.as_mut_ptr(), len), "start boundary failed len={len}");
            assert_eq!(&dst[..len], &mid_slice[..len]);
            let tail_src = unsafe { mid.add(PAGE - len) };
            assert!(copy_known(tail_src, dst.as_mut_ptr(), len), "end boundary failed len={len}");
            assert_eq!(&dst[..len], &mid_slice[PAGE - len..]);
        }

        // Faulting reads on NOACCESS memory must cleanly return false for every tier.
        let bad = unsafe { base.add(PAGE * 2) };
        for len in [1usize, 2, 4, 8, 16, 32, 64, 128, 2048, 2049, 4096] {
            assert!(!copy_known(bad, dst.as_mut_ptr(), len), "expected fault on NOACCESS len={len}");
        }
        // Straddling readable -> NOACCESS must also cleanly return false.
        for len in [2usize, 4, 8, 16, 32, 64, 128, 256, 320, 512, 2048, 2049] {
            let straddle = unsafe { bad.sub(len / 2) };
            assert!(!copy_known(straddle, dst.as_mut_ptr(), len), "expected fault straddling len={len}");
        }

        unsafe {
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn avx512_bulk_path_matches_all_alignments_and_recovers_from_faults() {
        if !has_avx512f() {
            return;
        }
        install();
        const PAGE: usize = 4096;
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE * 3, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        let mut old = 0u32;
        unsafe {
            assert_ne!(VirtualProtect(base.cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
            assert_ne!(VirtualProtect(base.add(PAGE * 2).cast(), PAGE, PAGE_NOACCESS, &mut old), 0);
        }
        let mid = unsafe { base.add(PAGE) };
        let mid_slice = unsafe { std::slice::from_raw_parts_mut(mid, PAGE) };
        for (i, b) in mid_slice.iter_mut().enumerate() {
            *b = (i.wrapping_mul(43).wrapping_add(19) ^ (i >> 3)) as u8;
        }
        let mut dst = vec![0xCCu8; PAGE * 2 + 128];

        for len in [256usize, 257, 319, 320, 321, 511, 512, 513, 575, 576, 577, 1024, 2049, PAGE] {
            for dst_align in [0usize, 1, 7, 31, 32, 63] {
                dst.fill(0xCC);
                let ok = unsafe { larp_read_in_place_avx512(dst.as_mut_ptr().add(dst_align), mid, len) == 0 };
                assert!(ok, "avx512 copy failed len={len} dst_align={dst_align}");
                assert_eq!(&dst[..dst_align], &vec![0xCC; dst_align][..], "underflow len={len} dst_align={dst_align}");
                assert_eq!(
                    &dst[dst_align..dst_align + len],
                    &mid_slice[..len],
                    "mismatch len={len} dst_align={dst_align}"
                );
                assert_eq!(dst[dst_align + len], 0xCC, "overflow len={len} dst_align={dst_align}");
            }
        }
        let bad = unsafe { base.add(PAGE * 2) };
        for len in [256usize, 320, 512, 2048, PAGE] {
            assert_ne!(
                unsafe { larp_read_in_place_avx512(dst.as_mut_ptr(), bad, len) },
                0,
                "expected fault on NOACCESS len={len}"
            );
            let straddle = unsafe { bad.sub(len / 2) };
            assert_ne!(
                unsafe { larp_read_in_place_avx512(dst.as_mut_ptr(), straddle, len) },
                0,
                "expected fault straddling len={len}"
            );
        }
        unsafe {
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn small_and_large_copy_recover_cleanly_from_null_and_page_boundary_faults() {
        let mut dst = vec![0u8; 1024 + 128];
        for len in [1, 2, 4, 8, 15, 16, 32, 64, 128, 256, 1024, 1088] {
            assert!(!copy_known(std::ptr::null(), dst.as_mut_ptr(), len));
        }
        // SAFETY: allocating two pages for this test and freeing them before return.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let mut old = 0u32;
        // SAFETY: second page lies within the 8192-byte allocation.
        let ok = unsafe { VirtualProtect((base as *mut u8).add(4096).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_ne!(ok, 0);
        for back in [1usize, 4, 8, 16, 32, 64, 100, 128, 200] {
            // SAFETY: `base + 4096 - back` starts inside the readable page and crosses into PAGE_NOACCESS.
            let src = unsafe { (base as *const u8).add(4096 - back) };
            let len = back + 32;
            assert!(!copy_known(src, dst.as_mut_ptr(), len));
            // SAFETY: VEH is installed by `copy_known` above; `dst` is writable for `len` bytes.
            assert_ne!(unsafe { larp_read_in_place(dst.as_mut_ptr(), src, len) }, 0);
        }
        // SAFETY: `base + 4096 - 64` crosses into PAGE_NOACCESS.
        let src_large = unsafe { (base as *const u8).add(4096 - 64) };
        assert!(!copy_known(src_large, dst.as_mut_ptr(), 1024 + 64));
        // SAFETY: matches the VirtualAlloc above.
        unsafe {
            VirtualFree(base, 0, MEM_RELEASE);
        }
    }
}
