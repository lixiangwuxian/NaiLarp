//! A memory dump of the process when an exception nobody handles is about
//! to end it, next to the crash log, so a crash can be studied in a
//! debugger (WinDbg, Visual Studio) and not from its registers alone.
//!
//! `LARP_CRASH_DUMP`:
//! - unset or `small` (the default): threads and their stacks, the memory
//!   their registers and stacks point at, the modules' data sections (the
//!   title's globals among them) and the address space's layout. About
//!   250 MB on 1.0.2.1 in the world.
//! - `full`: all of the process's memory, as large as the process (often
//!   over 10 GB).
//! - `0`: none.
//!
//! The dump is written by a thread of its own, `larp-crash-dump`, made when
//! the crash log is set up ([`prepare`]) and parked until a crash wakes it:
//! at crash time no thread is started, so no `DllMain` runs under the
//! loader lock and the faulting thread allocates nothing, and the dump gets
//! a fresh stack (the faulting thread may have none left). That stack is
//! committed as the thread starts ([`precommit_stack`]): a crash at the
//! system's commit limit could not grow it page by page. The faulting
//! thread waits for it a bounded time ([`Kind::wait_ms`]) and then goes on to
//! the title's filter either way, so a crash that left a lock held ends the
//! process, perhaps without a dump, rather than hanging it. That thread is
//! in the dump too, as one more thread, in `MiniDumpWriteDump`; the
//! exception's thread is the one that faulted. It is written as `….dmp.part` and named `….dmp` only once it is whole,
//! so a process ended while writing (the title's watchdog, during a long
//! `full` dump) leaves no cut-off file that looks like a dump. The newest
//! [`KEEP`] completed dumps are kept. Interrupted writes can leave parts behind.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};

use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD, MINIDUMP_EXCEPTION_INFORMATION, MINIDUMP_TYPE, MiniDumpWithDataSegs,
    MiniDumpWithFullMemory, MiniDumpWithFullMemoryInfo, MiniDumpWithHandleData,
    MiniDumpWithIndirectlyReferencedMemory, MiniDumpWithThreadInfo, MiniDumpWithUnloadedModules,
    MiniDumpWriteDump,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, INFINITE, SetEvent,
    SetThreadStackGuarantee, WaitForSingleObject,
};

/// Dumps kept in the folder; the oldest beyond these are deleted.
const KEEP: usize = 3;
/// The file names' start, to find our dumps among other files.
const PREFIX: &str = "crash-";
/// A dump being written, until it is whole.
const PART: &str = ".part";
/// The dump thread's stack.
const STACK: usize = 1 << 20;
/// The dump thread's stack committed as it starts, well inside [`STACK`]:
/// what `MiniDumpWriteDump` and the file calls around it use, with room.
const PRECOMMIT_STACK: usize = 512 << 10;
/// The host's page: the step [`precommit_stack`] touches the stack in.
const STACK_PAGE: usize = 4096;
/// The stack kept for the dump thread's own stack-overflow handling.
const STACK_GUARANTEE: u32 = 64 << 10;

/// What `LARP_CRASH_DUMP` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Off,
    Small,
    Full,
}

impl Kind {
    /// From the variable's value; anything unknown is the default.
    pub(crate) fn parse(value: Option<&str>) -> Kind {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "off" | "none") => Kind::Off,
            Some("full") => Kind::Full,
            _ => Kind::Small,
        }
    }

    /// How long the faulting thread waits for the dump: a `small` one took
    /// seconds on a real crash, a `full` one of a large process minutes; a
    /// lock the crash left held is never freed, so neither waits forever.
    fn wait_ms(self) -> u32 {
        match self {
            Kind::Full => 20 * 60 * 1000,
            _ => 2 * 60 * 1000,
        }
    }

    fn from_env() -> Kind {
        Kind::parse(std::env::var("LARP_CRASH_DUMP").ok().as_deref())
    }

    fn flags(self) -> MINIDUMP_TYPE {
        let common = MiniDumpWithThreadInfo
            | MiniDumpWithUnloadedModules
            | MiniDumpWithHandleData
            | MiniDumpWithFullMemoryInfo;
        match self {
            Kind::Full => common | MiniDumpWithFullMemory,
            _ => common | MiniDumpWithDataSegs | MiniDumpWithIndirectlyReferencedMemory,
        }
    }
}

/// A Win32 event, auto-reset; never closed (it lives for the process).
#[derive(Clone, Copy)]
struct Event(HANDLE);
// SAFETY: an event handle may be used from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Event {
    fn new() -> Result<Event, String> {
        // SAFETY: no name, no security attributes: a fresh unnamed event.
        let handle = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if handle.is_null() {
            return Err(format!("CreateEventW: {}", std::io::Error::last_os_error()));
        }
        Ok(Event(handle))
    }

    fn set(self) {
        // SAFETY: our own live event.
        unsafe { SetEvent(self.0) };
    }

    /// Whether it was set within `ms`.
    fn wait(self, ms: u32) -> bool {
        // SAFETY: as above.
        unsafe { WaitForSingleObject(self.0, ms) == WAIT_OBJECT_0 }
    }
}

/// The filter may return before the worker runs. Keep only the primary
/// exception and fixed-size context, never pointers into the filter's stack.
#[derive(Default)]
struct Snapshot {
    thread: u32,
    present: bool,
    record: EXCEPTION_RECORD,
    context: CONTEXT,
}

// SAFETY: the chain is detached before publication. ExceptionAddress is
// diagnostic data only. No raw pointer is dereferenced across threads.
unsafe impl Send for Snapshot {}

/// The parked dump thread and what passes between it and the faulting one.
struct Worker {
    kind: Kind,
    /// Set by the faulting thread: write the dump.
    ask: Event,
    /// Set by the dump thread: written, or not.
    done: Event,
    request: Mutex<Snapshot>,
    result: Mutex<Option<Result<(PathBuf, u64), String>>>,
}

impl Worker {
    fn new(kind: Kind) -> Result<Self, String> {
        Ok(Self {
            kind,
            ask: Event::new()?,
            done: Event::new()?,
            request: Mutex::default(),
            result: Mutex::new(None),
        })
    }

    /// Makes the dump thread for `folder`, parked until [`Worker::dump`].
    /// Never freed: it lives for the process.
    fn start(folder: PathBuf, kind: Kind) -> Result<&'static Worker, String> {
        let worker: &'static Worker = Box::leak(Box::new(Worker::new(kind)?));
        std::thread::Builder::new()
            .name("larp-crash-dump".into())
            .stack_size(STACK)
            .spawn(move || {
                guarantee_stack();
                precommit_stack();
                loop {
                    if !worker.ask.wait(INFINITE) {
                        return;
                    }
                    let mut saved = worker.take_request();
                    let pointers = EXCEPTION_POINTERS {
                        ExceptionRecord: &mut saved.record,
                        ContextRecord: &mut saved.context,
                    };
                    let info = if saved.present { &raw const pointers } else { std::ptr::null() };
                    // SAFETY: both records and the pointer pair live on this
                    // worker's stack until the synchronous dump call returns.
                    let result = unsafe { write_to(&folder, worker.kind, saved.thread, info) };
                    *worker.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                    worker.done.set();
                }
            })
            .map_err(|e| format!("no thread for the dump: {e}"))?;
        Ok(worker)
    }

    fn take_request(&self) -> Snapshot {
        std::mem::take(&mut *self.request.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Outcome of one dump attempt: written, timed out (the worker is still
    /// running and left to finish if it can), or failed outright.
    ///
    /// # Safety
    /// `info` and both records are null or readable until this returns.
    unsafe fn dump_outcome(&self, thread: u32, info: *const EXCEPTION_POINTERS, wait_ms: u32) -> DumpOutcome {
        {
            let Ok(mut saved) = self.request.try_lock() else {
                return DumpOutcome::Failed("dump request busy".into());
            };
            saved.thread = thread;
            // SAFETY: the caller keeps the exception and records readable
            // during this copy. No borrowed data survives the lock release.
            if let Some(pair) = unsafe { info.as_ref() }
                && !pair.ExceptionRecord.is_null() && !pair.ContextRecord.is_null()
            {
                // SAFETY: both non-null records are valid by the contract above.
                unsafe {
                    saved.record = *pair.ExceptionRecord;
                    saved.context = *pair.ContextRecord;
                }
                saved.record.ExceptionRecord = std::ptr::null_mut();
                // The optional x64 XSTATE area follows CONTEXT and was not copied.
                #[cfg(target_arch = "x86_64")]
                { saved.context.ContextFlags &= !0x40; }
                saved.present = true;
            }
        }
        self.ask.set();
        if !self.done.wait(wait_ms) {
            return DumpOutcome::TimedOut(format!(
                "the dump was not written within {} s (a lock the crash left held?); left to finish if it can",
                wait_ms / 1000
            ));
        }
        match self.result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            Some(Ok((path, size))) => DumpOutcome::Written(path, size),
            Some(Err(why)) => DumpOutcome::Failed(why),
            None => DumpOutcome::Failed("the dump's thread gave no result".into()),
        }
    }

    /// Has the dump thread write the dump of exception `info` on thread
    /// `thread`, and waits for it at most `wait_ms`.
    ///
    /// # Safety
    /// `info` and both records are null or readable until this returns.
    #[cfg(test)]
    unsafe fn dump(&self, thread: u32, info: *const EXCEPTION_POINTERS, wait_ms: u32) -> Result<(PathBuf, u64), String> {
        // SAFETY: forwarded from the caller.
        match unsafe { self.dump_outcome(thread, info, wait_ms) } {
            DumpOutcome::Written(path, size) => Ok((path, size)),
            DumpOutcome::TimedOut(why) | DumpOutcome::Failed(why) => Err(why),
        }
    }
}

/// What [`Worker::dump_outcome`] ended in.
enum DumpOutcome {
    Written(PathBuf, u64),
    /// The wait ended while the worker was still running; keep the gate in
    /// progress so a second fault does not call it failed.
    TimedOut(String),
    Failed(String),
}

/// Raises the stack this thread keeps for its own stack-overflow handling
/// to [`STACK_GUARANTEE`]. Best effort: without it the dump is still tried.
fn guarantee_stack() {
    let mut guarantee = STACK_GUARANTEE;
    // SAFETY: the calling thread's own guarantee, through a writable u32.
    if unsafe { SetThreadStackGuarantee(&mut guarantee) } == 0 {
        tracing::warn!(
            guarantee_kib = STACK_GUARANTEE >> 10,
            error = %std::io::Error::last_os_error(),
            "crash dump: the dump thread's stack guarantee could not be raised; a dump is still tried"
        );
    }
}

/// Commits [`PRECOMMIT_STACK`] bytes of the calling thread's stack below
/// the caller's frame. A thread's stack is committed a page at a time as it
/// grows, through its guard page; at the system's commit limit that growth
/// fails, and the thread dies of a stack overflow. Touched once while commit
/// is plentiful, the pages stay committed for the thread's life.
///
/// One frame of [`STACK_PAGE`] bytes a call, each touched before the next
/// call goes deeper, so no page is skipped past the guard page whatever the
/// compiler's stack probes do.
#[inline(never)]
fn precommit_stack() {
    touch_stack(PRECOMMIT_STACK / STACK_PAGE);
}

#[inline(never)]
fn touch_stack(pages: usize) {
    let mut page = [0u8; STACK_PAGE];
    std::hint::black_box(&mut page);
    if pages > 1 {
        touch_stack(pages - 1);
    }
    // Read after the call, so the frame is live across it and the call is
    // not made a jump.
    std::hint::black_box(&page);
}

/// Whether a dump was tried, and how it ended: once per process.
struct DumpGate(AtomicU8);

impl DumpGate {
    const IDLE: u8 = 0;
    const ATTEMPTING: u8 = 1;
    const WRITTEN: u8 = 2;
    const FAILED: u8 = 3;

    const fn new() -> DumpGate {
        DumpGate(AtomicU8::new(Self::IDLE))
    }

    /// Takes the one attempt, or says why there is none: one is under way
    /// (perhaps on a thread that faulted again), or one ended.
    fn try_begin(&self) -> Result<(), &'static str> {
        // AcqRel on success: pairs with the Release in `finish` and in
        // another taker's success; Acquire on failure, to read how the
        // other attempt ended.
        match self.0.compare_exchange(Self::IDLE, Self::ATTEMPTING, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(()),
            Err(Self::ATTEMPTING) => Err("a dump attempt is already in progress (the dump thread may have failed)"),
            Err(Self::WRITTEN) => Err("one already written by this process"),
            Err(_) => Err("a previous dump attempt by this process failed"),
        }
    }

    /// Ends the attempt [`DumpGate::try_begin`] took: written if `ok`.
    fn finish(&self, ok: bool) {
        // Release: pairs with the Acquire of a later `try_begin`.
        self.0.store(if ok { Self::WRITTEN } else { Self::FAILED }, Ordering::Release);
    }
}

/// The dump thread, or why there is none.
static WORKER: OnceLock<Result<&'static Worker, String>> = OnceLock::new();

/// Makes the dump thread, parked, for dumps into `folder`, as
/// `LARP_CRASH_DUMP` says; call once, before title code runs.
pub(crate) fn prepare(folder: &Path) {
    WORKER.get_or_init(|| match Kind::from_env() {
        Kind::Off => Err("off (LARP_CRASH_DUMP=0)".into()),
        kind => Worker::start(folder.to_path_buf(), kind),
    });
}

/// Writes a dump for the exception `info` on the thread [`prepare`] made,
/// once per process (a second fault while dumping, or the title's filter
/// after ours, writes none). Returns the file and its size, or why there is
/// none.
///
/// # Safety
/// `info` is null or comes from the system, for an exception being
/// dispatched on this thread.
pub(crate) unsafe fn write(info: *const EXCEPTION_POINTERS) -> Result<(PathBuf, u64), String> {
    static GATE: DumpGate = DumpGate::new();
    let worker = match WORKER.get() {
        Some(Ok(worker)) => *worker,
        Some(Err(why)) => return Err(why.clone()),
        None => return Err("no crash log set up".into()),
    };
    GATE.try_begin()?;
    // The dump names the faulting thread: this one.
    // SAFETY: no arguments.
    let thread = unsafe { GetCurrentThreadId() };
    // SAFETY: forwarded from the caller; the exception is being dispatched
    // on this thread, which waits in `dump_outcome`.
    match unsafe { worker.dump_outcome(thread, info, worker.kind.wait_ms()) } {
        DumpOutcome::Written(path, size) => {
            GATE.finish(true);
            Ok((path, size))
        }
        DumpOutcome::TimedOut(why) => {
            // Worker is still running; leave the gate in ATTEMPTING so a
            // second fault sees "in progress" rather than "failed".
            Err(why)
        }
        DumpOutcome::Failed(why) => {
            GATE.finish(false);
            Err(why)
        }
    }
}

/// Writes the dump of exception `info` on thread `thread` into `folder`.
///
/// # Safety
/// See [`write`]; `info`, if not null, stays valid while this runs.
unsafe fn write_to(
    folder: &Path,
    kind: Kind,
    thread: u32,
    info: *const EXCEPTION_POINTERS,
) -> Result<(PathBuf, u64), String> {
    use std::os::windows::io::AsRawHandle;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // SAFETY: no arguments.
    let pid = unsafe { GetCurrentProcessId() };
    let path = folder.join(format!("{PREFIX}{now}-{pid}.dmp"));
    let part = folder.join(format!("{PREFIX}{now}-{pid}.dmp{PART}"));
    let file = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let exception = MINIDUMP_EXCEPTION_INFORMATION {
        ThreadId: thread,
        ExceptionPointers: info.cast_mut(),
        ClientPointers: 0,
    };
    // SAFETY: our own process and an open file; the exception's pointers
    // are in this process (ClientPointers 0) and live while this runs.
    let ok = unsafe {
        MiniDumpWriteDump(
            GetCurrentProcess(),
            pid,
            file.as_raw_handle(),
            kind.flags(),
            if info.is_null() { std::ptr::null() } else { &exception },
            std::ptr::null(),
            std::ptr::null(),
        )
    } != 0;
    if !ok {
        let error = std::io::Error::last_os_error();
        drop(file);
        let _ = std::fs::remove_file(&part);
        return Err(format!("MiniDumpWriteDump: {error}"));
    }
    let size = file.metadata().map_or(0, |m| m.len());
    drop(file);
    std::fs::rename(&part, &path).map_err(|e| format!("{} to {}: {e}", part.display(), path.display()))?;
    prune(folder, KEEP);
    Ok((path, size))
}

/// Deletes all but the newest `keep` of our dumps in `folder` (by name,
/// which starts with the time). Another process may still be writing a part.
fn prune(folder: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    let mut dumps: Vec<(u64, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let stem = name.strip_prefix(PREFIX)?;
            let (time, pid) = stem.strip_suffix(".dmp")?.split_once('-')?;
            let time = time.parse::<u64>().ok()?;
            pid.parse::<u32>().ok()?;
            Some((time, e.path()))
        })
        .collect();
    dumps.sort();
    let excess = dumps.len().saturating_sub(keep);
    for (_, path) in dumps.into_iter().take(excess) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A lock around DbgHelp cannot stop other tests from unmapping memory
    // while MiniDumpWriteDump reads it (ERROR_PARTIAL_COPY). Give each real
    // dump its own process with only the selected test running.
    fn ran_in_child() -> bool {
        const CHILD: &str = "DUMP_TEST_CHILD";
        let thread = std::thread::current();
        let name = thread.name().expect("named test thread");
        if std::env::var(CHILD).as_deref() == Ok(name) {
            return false;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--test-threads=1"])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{name}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    #[test]
    fn the_gate_takes_one_attempt_and_says_how_the_last_ended() {
        let gate = DumpGate::new();
        assert_eq!(gate.try_begin(), Ok(()));
        // Under way: never said as written.
        let busy = gate.try_begin().unwrap_err();
        assert!(busy.contains("already in progress"), "{busy}");
        assert!(!busy.contains("written"), "{busy}");
        gate.finish(true);
        assert_eq!(gate.try_begin(), Err("one already written by this process"));
        // Asked again, still written: the state does not move.
        assert_eq!(gate.try_begin(), Err("one already written by this process"));
    }

    #[test]
    fn a_failed_attempt_is_never_said_as_written() {
        let gate = DumpGate::new();
        assert_eq!(gate.try_begin(), Ok(()));
        gate.finish(false);
        let why = gate.try_begin().unwrap_err();
        assert_eq!(why, "a previous dump attempt by this process failed");
        assert!(!why.contains("written"), "{why}");
    }

    /// Whether every page from `depth` bytes below `top` (a local's address
    /// in the caller's frame) up to `top` is committed.
    fn committed_below(top: usize, depth: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut at = (top - depth) & !(STACK_PAGE - 1);
        while at < top {
            // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: reads the address space's bookkeeping, not `at`.
            if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != MEM_COMMIT {
                return false;
            }
            at = info.BaseAddress as usize + info.RegionSize;
        }
        true
    }

    #[test]
    fn a_fresh_thread_has_its_stack_committed_after_precommit() {
        // 384 KiB: inside the 512 KiB touched, with room for the frames
        // between this one and the first page touched.
        const DEPTH: usize = 384 << 10;
        let committed = |precommit: bool| {
            std::thread::Builder::new()
                .stack_size(STACK)
                .spawn(move || {
                    if precommit {
                        precommit_stack();
                    }
                    let top = 0u8;
                    committed_below(std::hint::black_box(&raw const top) as usize, DEPTH)
                })
                .unwrap()
                .join()
                .unwrap()
        };
        // Precondition: on native Windows a fresh thread commits its stack as
        // it grows, so that far below is reserved only. Platforms that commit
        // the whole stack up front (such as Wine) cannot exercise precommit.
        if committed(false) {
            eprintln!("skipping precommit_stack control: host commits fresh thread stacks up front");
            return;
        }
        assert!(committed(true), "precommit_stack left the stack below uncommitted");
    }

    #[test]
    fn kinds() {
        assert_eq!(Kind::parse(None), Kind::Small);
        assert_eq!(Kind::parse(Some("small")), Kind::Small);
        assert_eq!(Kind::parse(Some(" FULL ")), Kind::Full);
        assert_eq!(Kind::parse(Some("0")), Kind::Off);
        assert_eq!(Kind::parse(Some("off")), Kind::Off);
        assert_eq!(Kind::parse(Some("what")), Kind::Small);
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-dump-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A small dump of this test process, with no exception: a real
    /// minidump file ("MDMP").
    #[test]
    fn writes_a_minidump() {
        if ran_in_child() {
            return;
        }
        let dir = folder("write");
        // SAFETY: no exception pointers.
        let (path, size) = unsafe { write_to(&dir, Kind::Small, GetCurrentThreadId(), std::ptr::null()) }.unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], b"MDMP");
        assert_eq!(size, bytes.len() as u64);
        assert_eq!(path.extension().unwrap(), "dmp");
        // Named whole: no part left.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// On the parked thread, naming this one, as often as asked.
    #[test]
    fn writes_on_its_own_thread() {
        if ran_in_child() {
            return;
        }
        let dir = folder("thread");
        let worker = Worker::start(dir.clone(), Kind::Small).unwrap();
        for _ in 0..2 {
            // SAFETY: no exception pointers.
            let (path, _) = unsafe { worker.dump(GetCurrentThreadId(), std::ptr::null(), 60_000) }.unwrap();
            assert_eq!(&std::fs::read(&path).unwrap()[..4], b"MDMP");
            std::fs::remove_file(path).unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delayed_worker_owns_exception_after_timeout() {
        let worker = Worker::new(Kind::Small).unwrap();
        {
            let mut nested = EXCEPTION_RECORD::default();
            let mut record = EXCEPTION_RECORD {
                ExceptionCode: -42,
                ExceptionRecord: &mut nested,
                ..Default::default()
            };
            let mut context = CONTEXT { Rip: 123, ContextFlags: 0x100041, ..Default::default() };
            let info = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: &mut context };
            // SAFETY: the pair and both records are live until dump returns.
            assert!(unsafe { worker.dump(7, &info, 0) }.unwrap_err().contains("not written within"));
        }
        // Start the reader only after all of the filter's locals are gone.
        std::thread::spawn(move || {
            assert!(worker.ask.wait(0));
            let saved = worker.take_request();
            assert!(saved.present);
            assert_eq!(saved.thread, 7);
            assert_eq!(saved.record.ExceptionCode, -42);
            assert!(saved.record.ExceptionRecord.is_null());
            assert_eq!(saved.context.Rip, 123);
            assert_eq!(saved.context.ContextFlags, 0x100001);
        }).join().unwrap();
    }

    /// A dump not done in time: the faulting thread goes on, and the dump
    /// thread still finishes and names its file.
    #[test]
    fn waits_a_bounded_time() {
        if ran_in_child() {
            return;
        }
        let dir = folder("bounded");
        let worker = Worker::start(dir.clone(), Kind::Small).unwrap();
        // The worker must publish its result before signaling done.
        let gate = worker.result.lock().unwrap();
        // SAFETY: no exception pointers.
        let waited = unsafe { worker.dump(GetCurrentThreadId(), std::ptr::null(), 0) };
        assert!(waited.unwrap_err().contains("not written within 0 s"));
        drop(gate);
        assert!(worker.done.wait(60_000));
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert!(names.len() == 1 && names[0].ends_with(".dmp"), "{names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_preserves_live_writer_part() {
        const PARENT: &str = "DUMP_TEST_PARENT_PID";
        if let Ok(pid) = std::env::var(PARENT) {
            let pid = pid.parse::<u32>().unwrap();
            prune(&std::env::temp_dir().join(format!("larp-dump-test-active-{pid}")), 0);
            return;
        }

        let dir = folder("active");
        let pid = std::process::id();
        let part = dir.join(format!("{PREFIX}10-{pid}.dmp{PART}"));
        let writer = std::fs::File::create(&part).unwrap();
        let old = dir.join(format!("{PREFIX}5-{pid}.dmp"));
        std::fs::write(&old, b"x").unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "crash_dump::tests::prune_preserves_live_writer_part"])
            .env(PARENT, pid.to_string())
            .status()
            .unwrap();
        assert!(status.success());
        assert!(!old.exists(), "child did not prune the completed dump");
        drop(writer);
        std::fs::rename(part, dir.join(format!("{PREFIX}10-{pid}.dmp"))).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn keeps_the_newest() {
        let dir = folder("prune");
        for t in [10, 30, 20, 40] {
            std::fs::write(dir.join(format!("{PREFIX}{t}-1.dmp")), b"x").unwrap();
        }
        std::fs::write(dir.join("other.dmp"), b"x").unwrap();
        std::fs::write(dir.join("crash-notes.part"), b"x").unwrap();
        prune(&dir, 2);
        let mut left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["crash-30-1.dmp", "crash-40-1.dmp", "crash-notes.part", "other.dmp"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
