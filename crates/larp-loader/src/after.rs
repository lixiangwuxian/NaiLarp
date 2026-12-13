//! Something of ours done right after one call in the title's code returns,
//! whatever the function called takes and returns.
//!
//! The call (`E8 rel32`) is aimed at a stub that names the site and jumps
//! to a thunk. The thunk keeps the return address aside, puts its own
//! second half in its place and jumps to the function the title called,
//! which so runs with the argument registers (rcx, rdx, r8, r9, r10, xmm0
//! to xmm3) and the stack exactly as the title set them. When it returns, the thunk calls what was asked for, with the
//! first argument (rcx) the function was called with, and returns to the
//! title with the function's rax and xmm0. While the function runs, a walk
//! of the thread's stack is wrong above it: the address it returns to is
//! no function's.

use std::cell::RefCell;

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::detour::{DetourError, call_site};

/// A site: the function its call named, and what runs after it (with the
/// call's rcx and the site's cookie).
#[derive(Clone, Copy)]
struct Site {
    callee: usize,
    after: fn(usize, usize),
    cookie: usize,
}

thread_local! {
    /// The calls under way on this thread: site pointer, return address, rcx.
    static UNDER_WAY: RefCell<Vec<(usize, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

extern "C" fn enter(site: *const Site, back: usize, first: usize) -> usize {
    UNDER_WAY.with_borrow_mut(|calls| calls.push((site as usize, back, first)));
    // SAFETY: `site` was leaked by `call_after` before patching the call site
    // and is immutable for the rest of the process lifetime.
    unsafe { (*site).callee }
}

extern "C" fn leave() -> usize {
    let (site, back, first) = UNDER_WAY.with_borrow_mut(|calls| calls.pop()).expect("a call that was entered");
    // SAFETY: `site` was leaked by `call_after` and lives for `'static`.
    let site = unsafe { &*(site as *const Site) };
    (site.after)(first, site.cookie);
    back
}

unsafe extern "C" {
    fn larp_after_thunk();
}

std::arch::global_asm!(
    "
    .globl larp_after_thunk
    .def larp_after_thunk; .scl 2; .type 32; .endef
larp_after_thunk:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x68
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    mov [rsp + 0x60], r10
    mov r8, rcx
    mov rdx, [rsp + 0x88]
    mov rcx, r11
    call {enter}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    mov r10, [rsp + 0x60]
    add rsp, 0x68
    pop r9
    pop r8
    pop rdx
    pop rcx
    lea r11, [rip + 2f]
    mov [rsp], r11
    jmp rax
2:
    sub rsp, 0x40
    mov [rsp + 0x20], rax
    movups [rsp + 0x28], xmm0
    call {leave}
    mov r11, rax
    mov rax, [rsp + 0x20]
    movups xmm0, [rsp + 0x28]
    add rsp, 0x40
    jmp r11
    ",
    enter = sym enter,
    leave = sym leave,
);

/// Makes the stub page executable, saying whether it could.
#[cfg(not(test))]
unsafe fn make_stub_executable(stub: usize, size: usize) -> bool {
    let mut was = 0u32;
    // SAFETY: a page of ours, just allocated.
    unsafe { VirtualProtect(stub as *const _, size, PAGE_EXECUTE_READ, &mut was) != 0 }
}

// Tests ask this to fail the stub's protect, to check the error path.
#[cfg(test)]
thread_local! {
    static FAIL_STUB_PROTECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As above; on a thread that asked for it, fails without touching the page.
#[cfg(test)]
fn make_stub_executable(stub: usize, size: usize) -> bool {
    if FAIL_STUB_PROTECT.with(|fail| fail.get()) {
        return false;
    }
    let mut was = 0u32;
    // SAFETY: a page of ours, just allocated.
    unsafe { VirtualProtect(stub as *const _, size, PAGE_EXECUTE_READ, &mut was) != 0 }
}

/// Makes the call at `target` (the bytes `old`, `E8 rel32`) run `after`
/// when the function it names has returned, with the rcx that function
/// was called with and `cookie`.
///
/// # Safety
/// `target` is a call instruction of mapped title code with the bytes
/// `old`; the function it names returns to its caller (no jump out past
/// it, no exception through it); no title code runs yet.
pub unsafe fn call_after(target: usize, old: &[u8; 5], after: fn(usize, usize), cookie: usize) -> Result<(), DetourError> {
    const STUB: usize = 24;
    let callee = (target + 5).wrapping_add_signed(i32::from_le_bytes([old[1], old[2], old[3], old[4]]) as isize);
    let site = Box::into_raw(Box::new(Site { callee, after, cookie }));
    // `mov r11, site; mov rax, thunk; jmp rax`, in a page of its own.
    let mut code = [0xCCu8; STUB];
    code[..2].copy_from_slice(&[0x49, 0xBB]);
    code[2..10].copy_from_slice(&(site as usize as u64).to_le_bytes());
    code[10..12].copy_from_slice(&[0x48, 0xB8]);
    code[12..20].copy_from_slice(&(larp_after_thunk as *const () as u64).to_le_bytes());
    code[20..22].copy_from_slice(&[0xFF, 0xE0]);
    // SAFETY: a fresh allocation of ours, written and then made executable;
    // the call is replaced as `call_site` requires, by contract.
    unsafe {
        let stub = VirtualAlloc(std::ptr::null(), STUB, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
        if stub == 0 {
            drop(Box::from_raw(site));
            return Err(DetourError::NoRoom(target));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, STUB);
        // The stub is published to the call site next: an executable page it
        // must be, or the first call through it faults.
        if !make_stub_executable(stub, STUB) {
            drop(Box::from_raw(site));
            return Err(DetourError::Protect(stub));
        }
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, STUB);
        let result = call_site(target, old, stub);
        if result.is_err() {
            drop(Box::from_raw(site));
        }
        result
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

    /// The stub the call site is patched to reach: `mov r11, site; mov rax,
    /// thunk; jmp rax`, 24 bytes.
    fn read_stub(stub: usize) -> [u8; 24] {
        // SAFETY: our own allocation, still mapped.
        unsafe { std::slice::from_raw_parts(stub as *const u8, 24) }.try_into().expect("24 bytes")
    }

    fn after(_first: usize, _cookie: usize) {}

    #[test]
    fn call_after_patches_call_site_to_stub() {
        // SAFETY: a page of ours, written and made executable, holding a call
        // and a ret; `call_after` patches it as its contract requires.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);
            let rel = 0x10i32;
            let mut old = [0xE8u8; 5];
            old[1..].copy_from_slice(&rel.to_le_bytes());
            std::ptr::copy_nonoverlapping(old.as_ptr(), page as *mut u8, 5);
            *(page as *mut u8).add(5) = 0xC3;
            let mut was = 0u32;
            assert_ne!(VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut was), 0);

            call_after(page, &old, after, 0).expect("a healthy page must protect");
            let bytes = std::slice::from_raw_parts(page as *const u8, 5);
            assert_eq!(bytes[0], 0xE8, "the call site is still a call");
            let stub = (page + 5).wrapping_add_signed(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as isize);
            let code = read_stub(stub);
            assert_eq!(&code[..2], &[0x49, 0xBB]);
            assert_eq!(&code[10..12], &[0x48, 0xB8]);
            assert_eq!(&code[20..22], &[0xFF, 0xE0]);
            assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn call_after_returns_protect_and_leaves_call_site_unchanged() {
        // SAFETY: as above; the stub's protect is made to fail on this thread.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);
            let rel = 0x10i32;
            let mut old = [0xE8u8; 5];
            old[1..].copy_from_slice(&rel.to_le_bytes());
            std::ptr::copy_nonoverlapping(old.as_ptr(), page as *mut u8, 5);
            *(page as *mut u8).add(5) = 0xC3;
            let mut was = 0u32;
            assert_ne!(VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut was), 0);

            FAIL_STUB_PROTECT.with(|fail| fail.set(true));
            let result = std::panic::catch_unwind(|| call_after(page, &old, after, 0));
            FAIL_STUB_PROTECT.with(|fail| fail.set(false));
            let err: DetourError = result
                .expect("the failed protect must be returned, not panicked on")
                .expect_err("a failed stub protect is an error");
            assert!(matches!(err, DetourError::Protect(_)), "unexpected error: {err:?}");
            assert_eq!(
                std::slice::from_raw_parts(page as *const u8, 5),
                &old,
                "the call site must be as it was"
            );
            assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn call_after_executes_callee_and_callback_lock_free_across_threads() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static LAST_FIRST: AtomicUsize = AtomicUsize::new(0);
        static LAST_COOKIE: AtomicUsize = AtomicUsize::new(0);
        static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

        fn record(first: usize, cookie: usize) {
            LAST_FIRST.store(first, Ordering::Relaxed);
            LAST_COOKIE.store(cookie, Ordering::Relaxed);
            CALL_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: allocates an executable page containing a tiny caller and callee,
        // patches the `call rel32` with `call_after`, invokes it concurrently from
        // multiple threads, and frees the page afterwards.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);

            // Caller at page + 0x00:
            //   sub rsp, 0x28       (48 83 EC 28)
            //   call +0x17          (E8 17 00 00 00) -> page + 0x20
            //   add rsp, 0x28       (48 83 C4 28)
            //   ret                 (C3)
            let call_at = page + 4;
            let rel = (0x20i32) - (4 + 5);
            let mut old = [0xE8u8; 5];
            old[1..].copy_from_slice(&rel.to_le_bytes());

            let p = page as *mut u8;
            std::ptr::copy_nonoverlapping([0x48, 0x83, 0xEC, 0x28].as_ptr(), p, 4);
            std::ptr::copy_nonoverlapping(old.as_ptr(), p.add(4), 5);
            std::ptr::copy_nonoverlapping([0x48, 0x83, 0xC4, 0x28, 0xC3].as_ptr(), p.add(9), 5);

            // Callee at page + 0x20:
            //   lea rax, [rcx + rdx]  (48 8D 04 11)
            //   ret                   (C3)
            std::ptr::copy_nonoverlapping([0x48, 0x8D, 0x04, 0x11, 0xC3].as_ptr(), p.add(0x20), 5);

            let mut was = 0u32;
            assert_ne!(VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut was), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x1000);

            const COOKIE: usize = 0xCAFE_BABE_1234;
            call_after(call_at, &old, record, COOKIE).expect("call_after must succeed");

            let caller: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
            let mut threads = Vec::new();
            for t in 0..4usize {
                threads.push(std::thread::spawn(move || {
                    for i in 0..100usize {
                        let a = 0x1000 + t * 0x100 + i;
                        let b = 0x55 + i;
                        assert_eq!(caller(a, b), a + b);
                    }
                }));
            }
            for th in threads {
                th.join().unwrap();
            }
            assert_eq!(CALL_COUNT.load(Ordering::Relaxed), 400);
            assert_eq!(LAST_COOKIE.load(Ordering::Relaxed), COOKIE);
            assert!(LAST_FIRST.load(Ordering::Relaxed) >= 0x1000);

            assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
        }
    }
}
