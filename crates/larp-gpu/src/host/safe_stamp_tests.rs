use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::execute_own_retirement_tests::{FlagOnDrop, StateGuard, wait_for_flag};
use super::*;

struct LineGuard;

impl LineGuard {
    fn clear() {
        let mut g = line();
        g.line.clear();
        g.written.clear();
        g.by_copy.clear();
        g.lists = 0;
        g.settling = false;
        g.poke = false;
        g.landed.clear();
        g.in_hand.clear();
    }

    fn enter() -> Self {
        Self::clear();
        Self
    }
}

impl Drop for LineGuard {
    fn drop(&mut self) {
        Self::clear();
    }
}

fn assert_window_idle() {
    assert_eq!(registering_count(), 0);
    let win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    assert!(win.active.is_empty());
    assert!(win.pending_retired.is_empty());
    assert!(win.pending_release.is_empty());
}

mod mock_host {
    use std::ffi::c_void;
    use std::mem::{ManuallyDrop, offset_of, size_of};
    use std::ops::Deref;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{CloseHandle, E_FAIL, E_NOINTERFACE, E_POINTER, HANDLE, S_OK};
    use windows::Win32::System::Threading::SetEvent;
    use windows::core::{GUID, HRESULT, IUnknown, Interface};

    use super::super::*;

    /// Recorded mock queue operation:
    /// - `Execute(lists, guard_active, started, submitted_locked)`
    /// - `Signal(fence, value, guard_active, started, submitted_locked)`
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) enum QueueOp {
        Execute(Vec<usize>, bool, u64, bool),
        Signal(usize, u64, bool, u64, bool),
    }

    pub(super) struct ExecutePause {
        target_list: usize,
        entered: (Mutex<bool>, Condvar),
        release: (Mutex<bool>, Condvar),
        timed_out: AtomicBool,
    }

    impl ExecutePause {
        pub(super) fn new(target_list: usize) -> Arc<Self> {
            Arc::new(Self {
                target_list,
                entered: (Mutex::new(false), Condvar::new()),
                release: (Mutex::new(false), Condvar::new()),
                timed_out: AtomicBool::new(false),
            })
        }

        fn wait_flag((lock, cv): &(Mutex<bool>, Condvar), deadline: Instant) -> bool {
            let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*flag {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return false;
                }
                flag = cv.wait_timeout(flag, left).unwrap_or_else(|e| e.into_inner()).0;
            }
            true
        }

        pub(super) fn wait_entered(&self) {
            assert!(
                Self::wait_flag(&self.entered, Instant::now() + Duration::from_secs(2)),
                "timed out waiting for ExecuteCommandLists entry"
            );
        }

        pub(super) fn allow_proceed(&self) {
            *self.release.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.release.1.notify_all();
        }

        fn block_until_released(&self, deadline: Instant) {
            *self.entered.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.entered.1.notify_all();
            // The COM callback must return normally even if the observer stalls.
            if !Self::wait_flag(&self.release, deadline) {
                self.timed_out.store(true, Ordering::Relaxed);
            }
        }

        pub(super) fn assert_released(&self) {
            assert!(
                !self.timed_out.load(Ordering::Relaxed),
                "timed out waiting for ExecutePause release"
            );
        }
    }

    #[test]
    fn execute_pause_records_expired_wait_and_accepts_release() {
        let expired = ExecutePause::new(0);
        expired.block_until_released(Instant::now());
        assert!(expired.timed_out.load(Ordering::Relaxed));

        let released = ExecutePause::new(0);
        released.allow_proceed();
        released.block_until_released(Instant::now() + Duration::from_secs(2));
        released.assert_released();
    }

    #[derive(Default)]
    pub(super) struct QueueState {
        pub(super) ops: Vec<QueueOp>,
        waits: Vec<(usize, u64)>,
        fences: Vec<usize>,
        submitted_ptr: usize,
        pause: Option<Arc<ExecutePause>>,
        defer_signal: bool,
        fail_signal_fence: Option<usize>,
    }

    impl QueueState {
        fn is_submitted_locked(&self) -> bool {
            self.submitted_ptr != 0
                && matches!(
                    // SAFETY: `MockHostGuard` pins boxed `Host` and zeroes `submitted_ptr` in `Drop`.
                    unsafe { &*(self.submitted_ptr as *const Mutex<[u64; 2]>) }.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                )
        }
    }

    #[repr(C)]
    struct SyncVtbl<const N: usize>([*const (); N]);
    // SAFETY: table holds only static function pointers.
    unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

    #[repr(C)]
    struct ComHeader {
        #[allow(dead_code)]
        vtbl: *const *const (),
        refs: AtomicU32,
    }

    #[repr(C)]
    struct MockCom<T> {
        header: ComHeader,
        data: T,
    }

    struct MockFenceData {
        completed: AtomicU64,
        waiters: Mutex<Vec<(u64, usize)>>,
    }

    impl MockFenceData {
        fn complete_to(&self, value: u64) {
            self.completed.fetch_max(value, Ordering::SeqCst);
            let done = self.completed.load(Ordering::SeqCst);
            let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < waiters.len() {
                if waiters[i].0 <= done {
                    let (_, ev_raw) = waiters.swap_remove(i);
                    if ev_raw != 0 {
                        // SAFETY: `SetEventOnCompletion` caller passed a live Win32 event handle.
                        let _ = unsafe { SetEvent(HANDLE(ev_raw as *mut c_void)) };
                    }
                } else {
                    i += 1;
                }
            }
        }
    }

    type MockDevice = MockCom<()>;
    type MockQueue = MockCom<Arc<Mutex<QueueState>>>;
    type MockFence = MockCom<MockFenceData>;
    type MockGraphicsList = MockCom<()>;

    const KIND_DEVICE: u8 = 0;
    const KIND_QUEUE: u8 = 1;
    const KIND_FENCE: u8 = 2;
    const KIND_LIST: u8 = 3;
    const KIND_NON_CMD_LIST: u8 = 4;

    static UNEXPECTED_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn com_add_ref(this: *mut c_void) -> u32 {
        // SAFETY: every mock COM object starts with `#[repr(C)] ComHeader`.
        unsafe { &*this.cast::<ComHeader>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn com_query<const KIND: u8>(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        let ok = !iid.is_null() && {
            // SAFETY: caller supplied a non-null `iid`.
            let g = unsafe { &*iid };
            let base = *g == IUnknown::IID || *g == ID3D12Object::IID;
            match KIND {
                KIND_DEVICE => base || *g == ID3D12Device::IID,
                KIND_QUEUE => base || *g == ID3D12DeviceChild::IID || *g == ID3D12Pageable::IID || *g == ID3D12CommandQueue::IID,
                KIND_FENCE => base || *g == ID3D12DeviceChild::IID || *g == ID3D12Pageable::IID || *g == ID3D12Fence::IID,
                KIND_LIST => base || *g == ID3D12DeviceChild::IID || *g == ID3D12CommandList::IID || *g == ID3D12GraphicsCommandList::IID,
                _ => base || *g == ID3D12DeviceChild::IID || *g == ID3D12GraphicsCommandList::IID,
            }
        };
        if ok {
            // SAFETY: `this` is a live mock COM object.
            unsafe {
                com_add_ref(this);
                *out = this;
            }
            S_OK
        } else {
            // SAFETY: `out` checked non-null above.
            unsafe { *out = std::ptr::null_mut() };
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn com_release<T>(this: *mut c_void) -> u32 {
        // SAFETY: `this` was allocated via `Box::into_raw(Box<T>)` with `ComHeader` at offset 0.
        let prev = unsafe { &*this.cast::<ComHeader>() }.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this.cast::<T>()) });
        }
        prev - 1
    }

    unsafe extern "system" fn mock_unexpected() -> HRESULT {
        UNEXPECTED_CALLS.fetch_add(1, Ordering::SeqCst);
        E_FAIL
    }

    // The optional card clock probes this once per process. The mock
    // implements only submission fences, independent of which test runs first.
    unsafe extern "system" fn no_clock_fence(
        _this: *mut c_void, _value: u64, _flags: D3D12_FENCE_FLAGS,
        _iid: *const GUID, _out: *mut *mut c_void,
    ) -> HRESULT {
        E_FAIL
    }

    unsafe extern "system" fn queue_wait(this: *mut c_void, fence: *mut c_void, value: u64) -> HRESULT {
        // SAFETY: `this` is a live `MockQueue`.
        let obj = unsafe { &*this.cast::<MockQueue>() };
        obj.data.lock().unwrap_or_else(|e| e.into_inner()).waits.push((fence as usize, value));
        S_OK
    }

    unsafe extern "system" fn ok_hr(_this: *mut c_void) -> HRESULT {
        S_OK
    }

    unsafe extern "system" fn queue_execute(this: *mut c_void, num: u32, pp_lists: *const *mut c_void) {
        // SAFETY: `this` is a live `MockQueue`.
        let obj = unsafe { &*this.cast::<MockQueue>() };
        let lists = if num > 0 && !pp_lists.is_null() {
            // SAFETY: caller passed `num` command list pointers.
            unsafe { std::slice::from_raw_parts(pp_lists, num as usize) }.iter().map(|&p| p as usize).collect()
        } else {
            Vec::new()
        };
        let pause = {
            let mut s = obj.data.lock().unwrap_or_else(|e| e.into_inner());
            let locked = s.is_submitted_locked();
            s.ops.push(QueueOp::Execute(lists.clone(), registering_count() > 0, STARTED.load(Ordering::SeqCst), locked));
            s.pause.as_ref().filter(|p| lists.contains(&p.target_list)).cloned()
        };
        if let Some(pause) = pause {
            pause.block_until_released(Instant::now() + Duration::from_secs(2));
        }
    }

    unsafe extern "system" fn queue_signal(this: *mut c_void, fence: *mut c_void, value: u64) -> HRESULT {
        // SAFETY: `this` is a live `MockQueue`.
        let obj = unsafe { &*this.cast::<MockQueue>() };
        let (known, defer, fail_this) = {
            let mut s = obj.data.lock().unwrap_or_else(|e| e.into_inner());
            let locked = s.is_submitted_locked();
            s.ops.push(QueueOp::Signal(fence as usize, value, registering_count() > 0, STARTED.load(Ordering::SeqCst), locked));
            let fail_once = s.fail_signal_fence == Some(fence as usize);
            if fail_once {
                s.fail_signal_fence = None;
            }
            (s.fences.contains(&(fence as usize)), s.defer_signal, fail_once)
        };
        if fail_this {
            return E_FAIL;
        }
        if known && !defer && !fence.is_null() {
            // SAFETY: registered in `s.fences`, so `fence` points to a live `MockFence`.
            unsafe { &*fence.cast::<MockFence>() }.data.complete_to(value);
        }
        S_OK
    }

    unsafe extern "system" fn fence_completed(this: *mut c_void) -> u64 {
        // SAFETY: `this` is a live `MockFence`.
        unsafe { &*this.cast::<MockFence>() }.data.completed.load(Ordering::SeqCst)
    }

    unsafe extern "system" fn fence_set_event(this: *mut c_void, value: u64, event: HANDLE) -> HRESULT {
        // SAFETY: `this` is a live `MockFence`.
        let obj = unsafe { &*this.cast::<MockFence>() };
        let mut waiters = obj.data.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if obj.data.completed.load(Ordering::SeqCst) >= value {
            drop(waiters);
            if !event.0.is_null() {
                // SAFETY: caller supplied a valid Win32 event handle.
                let _ = unsafe { SetEvent(event) };
            }
        } else {
            waiters.push((value, event.0 as usize));
        }
        S_OK
    }

    unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
        // SAFETY: `this` is a live `MockFence`.
        unsafe { &*this.cast::<MockFence>() }.data.complete_to(value);
        S_OK
    }

    const DEVICE_SLOTS: usize = size_of::<ID3D12Device_Vtbl>() / size_of::<*const ()>();
    const QUEUE_SLOTS: usize = size_of::<ID3D12CommandQueue_Vtbl>() / size_of::<*const ()>();
    const FENCE_SLOTS: usize = size_of::<ID3D12Fence_Vtbl>() / size_of::<*const ()>();
    const LIST_SLOTS: usize = size_of::<ID3D12GraphicsCommandList_Vtbl>() / size_of::<*const ()>();

    static DEVICE_VTBL: SyncVtbl<DEVICE_SLOTS> = SyncVtbl(const {
        let mut t = [mock_unexpected as *const (); DEVICE_SLOTS];
        t[0] = com_query::<KIND_DEVICE> as *const ();
        t[1] = com_add_ref as *const ();
        t[2] = com_release::<MockDevice> as *const ();
        t[offset_of!(ID3D12Device_Vtbl, CreateFence) / size_of::<*const ()>()] = no_clock_fence as *const ();
        t[offset_of!(ID3D12Device_Vtbl, GetDeviceRemovedReason) / size_of::<*const ()>()] = ok_hr as *const ();
        t
    });
    static QUEUE_VTBL: SyncVtbl<QUEUE_SLOTS> = SyncVtbl(const {
        let mut t = [mock_unexpected as *const (); QUEUE_SLOTS];
        t[0] = com_query::<KIND_QUEUE> as *const ();
        t[1] = com_add_ref as *const ();
        t[2] = com_release::<MockQueue> as *const ();
        t[offset_of!(ID3D12CommandQueue_Vtbl, ExecuteCommandLists) / size_of::<*const ()>()] = queue_execute as *const ();
        t[offset_of!(ID3D12CommandQueue_Vtbl, Signal) / size_of::<*const ()>()] = queue_signal as *const ();
        t[offset_of!(ID3D12CommandQueue_Vtbl, Wait) / size_of::<*const ()>()] = queue_wait as *const ();
        t
    });
    static FENCE_VTBL: SyncVtbl<FENCE_SLOTS> = SyncVtbl(const {
        let mut t = [mock_unexpected as *const (); FENCE_SLOTS];
        t[0] = com_query::<KIND_FENCE> as *const ();
        t[1] = com_add_ref as *const ();
        t[2] = com_release::<MockFence> as *const ();
        t[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / size_of::<*const ()>()] = fence_completed as *const ();
        t[offset_of!(ID3D12Fence_Vtbl, SetEventOnCompletion) / size_of::<*const ()>()] = fence_set_event as *const ();
        t[offset_of!(ID3D12Fence_Vtbl, Signal) / size_of::<*const ()>()] = fence_signal as *const ();
        t
    });
    static LIST_VTBL: SyncVtbl<LIST_SLOTS> = SyncVtbl(const {
        let mut t = [mock_unexpected as *const (); LIST_SLOTS];
        t[0] = com_query::<KIND_LIST> as *const ();
        t[1] = com_add_ref as *const ();
        t[2] = com_release::<MockGraphicsList> as *const ();
        t
    });
    static NON_CMD_LIST_VTBL: SyncVtbl<LIST_SLOTS> = SyncVtbl(const {
        let mut t = [mock_unexpected as *const (); LIST_SLOTS];
        t[0] = com_query::<KIND_NON_CMD_LIST> as *const ();
        t[1] = com_add_ref as *const ();
        t[2] = com_release::<MockGraphicsList> as *const ();
        t
    });

    fn into_com<T, I: Interface>(vtbl: *const *const (), data: T) -> I {
        let raw = Box::into_raw(Box::new(MockCom {
            header: ComHeader { vtbl, refs: AtomicU32::new(1) },
            data,
        }));
        // SAFETY: `MockCom<T>` begins with vtable matching `I` and refcount 1.
        unsafe { I::from_raw(raw.cast()) }
    }

    pub(super) fn new_mock_fence(state: Option<&Arc<Mutex<QueueState>>>) -> ID3D12Fence {
        let fence: ID3D12Fence = into_com(
            FENCE_VTBL.0.as_ptr(),
            MockFenceData { completed: AtomicU64::new(0), waiters: Mutex::new(Vec::new()) },
        );
        if let Some(state) = state {
            state.lock().unwrap_or_else(|e| e.into_inner()).fences.push(fence.as_raw() as usize);
        }
        fence
    }

    pub(super) fn new_mock_graphics_list() -> ID3D12GraphicsCommandList {
        into_com(LIST_VTBL.0.as_ptr(), ())
    }

    pub(super) fn new_mock_non_command_list() -> ID3D12GraphicsCommandList {
        into_com(NON_CMD_LIST_VTBL.0.as_ptr(), ())
    }

    pub(super) struct MockHostGuard {
        host: ManuallyDrop<Box<Host>>,
        pub(super) graphics_state: Arc<Mutex<QueueState>>,
        pub(super) compute_state: Arc<Mutex<QueueState>>,
    }

    impl MockHostGuard {
        pub(super) fn new() -> Self {
            UNEXPECTED_CALLS.store(0, Ordering::SeqCst);
            let graphics_state: Arc<Mutex<QueueState>> = Arc::default();
            let compute_state: Arc<Mutex<QueueState>> = Arc::default();
            // SAFETY: plain auto-reset event creation.
            let event = unsafe { CreateEventW(None, false, false, None) }.expect("create host test event");
            let host = Box::new(Host {
                device: into_com(DEVICE_VTBL.0.as_ptr(), ()),
                queues: [
                    into_com(QUEUE_VTBL.0.as_ptr(), Arc::clone(&graphics_state)),
                    into_com(QUEUE_VTBL.0.as_ptr(), Arc::clone(&compute_state)),
                ],
                fences: [
                    new_mock_fence(Some(&graphics_state)),
                    new_mock_fence(Some(&compute_state)),
                ],
                submitted: Mutex::new([0; 2]),
                capture: Mutex::new(()),
                graphics_turn: GraphicsTurn::default(),
                graphics_queues: Err("mock has no Vulkan queue information".into()),
                signalled: [const { AtomicU64::new(0) }; 2],
                waited: Mutex::new([0; 2]),
                ordered: [const { AtomicU64::new(0) }; 2],
                sends_made: std::sync::atomic::AtomicBool::new(false),
                sends_at: AtomicU64::new(0),
                copy_queue: into_com::<Arc<Mutex<QueueState>>, _>(QUEUE_VTBL.0.as_ptr(), Arc::default()),
                copy_fence: new_mock_fence(None),
                copy_sent: AtomicU64::new(0),
                copy_waited: Mutex::new([0; 2]),
                tiles_fence: new_mock_fence(None),
                tiles_sent: AtomicU64::new(0),
                tiles_waited: AtomicU64::new(0),
                event,
                rtv_size: 32,
                rtv_pool: Mutex::new(CpuViewPool::new(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 32)),
                dsv_pool: Mutex::new(CpuViewPool::new(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 32)),
                messages: None,
                presenter: Mutex::new(None),
                pix_queue_events: [Mutex::default(), Mutex::default()],
                adapter: None,
                // This fixture does not submit copy work; keep the AMD-sensitive path disabled.
                copy_enhanced_barrier: false,
                nvidia_driver: false,
                uma: Some(false),
                cache_coherent_uma: false,
            });
            let submitted_ptr = (&raw const host.submitted) as usize;
            graphics_state.lock().unwrap_or_else(|e| e.into_inner()).submitted_ptr = submitted_ptr;
            compute_state.lock().unwrap_or_else(|e| e.into_inner()).submitted_ptr = submitted_ptr;
            Self { host: ManuallyDrop::new(host), graphics_state, compute_state }
        }

        pub(super) fn set_pause(&self, pause: Option<Arc<ExecutePause>>) {
            self.graphics_state.lock().unwrap_or_else(|e| e.into_inner()).pause = pause;
        }

        pub(super) fn set_graphics_defer_signal(&self, defer: bool) {
            self.graphics_state.lock().unwrap_or_else(|e| e.into_inner()).defer_signal = defer;
        }

        pub(super) fn set_fail_signal_fence(&self, fence: Option<usize>) {
            self.graphics_state.lock().unwrap_or_else(|e| e.into_inner()).fail_signal_fence = fence;
        }

        pub(super) fn take_ops(&self) -> Vec<QueueOp> {
            std::mem::take(&mut self.graphics_state.lock().unwrap_or_else(|e| e.into_inner()).ops)
        }

        pub(super) fn take_compute_ops(&self) -> Vec<QueueOp> {
            std::mem::take(&mut self.compute_state.lock().unwrap_or_else(|e| e.into_inner()).ops)
        }

        pub(super) fn take_compute_waits(&self) -> Vec<(usize, u64)> {
            std::mem::take(&mut self.compute_state.lock().unwrap_or_else(|e| e.into_inner()).waits)
        }

        pub(super) fn assert_no_unexpected_calls(&self) {
            assert_eq!(UNEXPECTED_CALLS.load(Ordering::SeqCst), 0, "unexpected D3D12 COM vtable call");
        }
    }

    impl Deref for MockHostGuard {
        type Target = Host;
        fn deref(&self) -> &Self::Target {
            &self.host
        }
    }

    impl Drop for MockHostGuard {
        fn drop(&mut self) {
            self.graphics_state.lock().unwrap_or_else(|e| e.into_inner()).submitted_ptr = 0;
            self.compute_state.lock().unwrap_or_else(|e| e.into_inner()).submitted_ptr = 0;
            let event = self.host.event;
            // SAFETY: `self.host` is dropped once here before closing `event`.
            unsafe {
                ManuallyDrop::drop(&mut self.host);
                let _ = CloseHandle(event);
            }
        }
    }
}

// Drive the same queue path without spawning a real-device relay.
fn send(host: &Host, list: &ID3D12GraphicsCommandList, caller: &ID3D12Fence) -> windows::core::Result<()> {
    host.send_frame(list.cast()?, caller, 1, true)
}

fn land_ready(host: &Host) -> usize {
    // SAFETY: the mock owns both fences through the query.
    let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
    let items = {
        let mut line = line();
        let fences: Vec<_> = line.line.iter().map(|item| match item {
            Late::Run(f) => Some((f.queue, f.fence)),
            _ => None,
        }).collect();
        let n = landable(&fences, completed);
        if n == 0 {
            return 0;
        }
        line.settling = true;
        line.line.drain(..n).collect::<Vec<_>>()
    };
    let n = items.len();
    host.relay_land(items, &mut None);
    n
}

#[test]
fn run_own_retires_during_and_after_execution_without_another_submit() {
    let _state = StateGuard::enter(10, 10);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    host.set_graphics_defer_signal(true);
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    let pause = mock_host::ExecutePause::new(list.as_raw() as usize);
    host.set_pause(Some(Arc::clone(&pause)));
    let during = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        let thread = s.spawn(|| send(&host, &list, &caller));
        pause.wait_entered();
        let submitted_free = host.submitted.try_lock().is_ok();
        let reserved = host.graphics_turn.busy.try_lock().map(|busy| *busy).unwrap_or(false);
        retire(FlagOnDrop(Arc::clone(&during)));
        pause.allow_proceed();
        thread.join().unwrap().unwrap();
        pause.assert_released();
        assert!(submitted_free && reserved, "queue turn must not hold either mutex in Execute");
    });
    let after = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(Arc::clone(&after)));
    assert_window_idle();
    assert_eq!(submissions(), (11, 10));
    assert!(try_enter_idle_retire_gate().is_none());
    assert_eq!(land_ready(&host), 0);
    assert!(!during.load(Ordering::SeqCst) && !after.load(Ordering::SeqCst));
    // SAFETY: complete the mock flight after both retirements.
    unsafe { host.fences[crate::queues::GRAPHICS].Signal(1) }.unwrap();
    assert_eq!(land_ready(&host), 1);
    assert_eq!(submissions(), (11, 11));
    assert!(wait_for_flag(&during) && wait_for_flag(&after));
    assert_eq!(retired_waiting(), 0);
    host.assert_no_unexpected_calls();
}

fn compute_flight(host: &Host) {
    let (submitted, sent) = host.submit(&[], true, false, crate::queues::COMPUTE, [0; 2]).unwrap();
    let flight = Flight {
        number: sent.number,
        queue: sent.queue,
        fence: sent.fence,
        lists: Vec::new(),
        order: Vec::new(),
        card: sent.card,
        back: sent.back,
        closed: sent.closed,
        backs: sent.backs,
        texture_backs: Vec::new(),
        readback_backs: Vec::new(),
        touch: sent.touch,
        layers: sent.layers,
        sent_at: sent.sent_at,
    };
    line().line.push(Late::Run(flight));
    drop(submitted);
}

#[test]
fn earlier_and_later_compute_cannot_bury_a_pending_graphics_flight() {
    let _state = StateGuard::enter(30, 30);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    host.set_graphics_defer_signal(true);
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    compute_flight(&host);
    send(&host, &list, &caller).unwrap();
    let after = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(Arc::clone(&after)));
    compute_flight(&host);
    assert_eq!(host.take_compute_ops().len(), 2);
    assert_eq!(land_ready(&host), 1);
    assert_eq!(submissions(), (33, 31));
    assert!(!after.load(Ordering::SeqCst));
    assert_eq!(land_ready(&host), 0);
    // SAFETY: only the mock graphics fence is still pending.
    unsafe { host.fences[crate::queues::GRAPHICS].Signal(1) }.unwrap();
    assert_eq!(land_ready(&host), 2);
    assert_eq!(submissions(), (33, 33));
    assert!(wait_for_flag(&after));
    host.assert_no_unexpected_calls();
}

#[test]
fn run_own_registers_before_waiting_for_submission_order() {
    let _state = StateGuard::enter(40, 40);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    let held = host.submitted.lock().unwrap();
    let registered = Arc::new(AtomicBool::new(false));
    let released = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        let observed = Arc::clone(&registered);
        let thread = s.spawn(|| {
            ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                slot.set(Some((GuardHookStage::AfterActivePush,
                    Box::new(move || observed.store(true, Ordering::SeqCst)))));
            });
            send(&host, &list, &caller)
        });
        let entered = wait_for_flag(&registered);
        let ops = host.take_ops();
        retire_release(1, FlagOnDrop(Arc::clone(&released)));
        drop(held);
        thread.join().unwrap().unwrap();
        assert!(entered && ops.is_empty());
    });
    assert!(!released.load(Ordering::SeqCst));
    assert_eq!(land_ready(&host), 1);
    assert!(wait_for_flag(&released));
    assert_window_idle();
}

#[test]
fn run_own_respects_idle_gate_and_an_aborting_guard() {
    let _state = StateGuard::enter(20, 20);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    let gate = try_enter_idle_retire_gate().unwrap();
    let blocked = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        let observed = Arc::clone(&blocked);
        let thread = s.spawn(|| {
            ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                slot.set(Some((GuardHookStage::BlockedOnRetireGate,
                    Box::new(move || observed.store(true, Ordering::SeqCst)))));
            });
            send(&host, &list, &caller)
        });
        let entered = wait_for_flag(&blocked);
        let ops = host.take_ops();
        drop(gate);
        thread.join().unwrap().unwrap();
        assert!(entered && ops.is_empty());
    });
    let guard = enter_submit_guard();
    let flag = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(Arc::clone(&flag)));
    drop(guard);
    assert!(!flag.load(Ordering::SeqCst));
    assert_eq!(land_ready(&host), 1);
    assert!(wait_for_flag(&flag));
    assert_window_idle();
}

#[test]
fn run_own_cast_failure_and_synchronous_timing_leave_no_flight() {
    let _state = StateGuard::enter(55, 55);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    assert!(host.run_own(&mock_host::new_mock_non_command_list(), &caller, 1).is_err());
    assert!(host.take_ops().is_empty());
    let list = mock_host::new_mock_graphics_list();
    host.send_frame(list.cast().unwrap(), &caller, 1, false).unwrap();
    assert!(line().line.is_empty());
    assert_eq!(submissions(), (55, 55));
    assert_window_idle();
    host.assert_no_unexpected_calls();
}

#[test]
fn run_own_caller_signal_failure_stops_before_allocator_reuse() {
    // Isolate the process-wide, write-once failure reporter.
    const CHILD: &str = "RUN_OWN_CALLER_FAILURE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .status()
            .unwrap();
        // A distinct exit code also catches a filter that matched no tests.
        assert_eq!(status.code(), Some(42));
        return;
    }

    on_failure(|message| std::panic::panic_any(message.to_owned()));
    let _state = StateGuard::enter(60, 60);
    let host = mock_host::MockHostGuard::new();
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    host.set_graphics_defer_signal(true);
    host.set_fail_signal_fence(Some(caller.as_raw() as usize));
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        send(&host, &list, &caller)
    }))
    .expect_err("neither Ok nor Err may return to the allocator pool");
    assert!(failure.downcast_ref::<String>().unwrap().contains("caller fence signal failed after execution"));
    let graphics = crate::queues::GRAPHICS;
    assert_eq!(host.signalled[graphics].load(Ordering::Acquire), 1);
    // SAFETY: both mock fences are live and neither has completed.
    unsafe {
        assert_eq!(caller.GetCompletedValue(), 0);
        assert_eq!(host.fences[graphics].GetCompletedValue(), 0);
    }
    assert_window_idle();
    host.assert_no_unexpected_calls();
    std::process::exit(42);
}

#[test]
fn run_own_retries_host_mark_when_caller_fence_is_pending() {
    let _state = StateGuard::enter(80, 80);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    host.set_graphics_defer_signal(true);
    host.set_fail_signal_fence(Some(host.fences[crate::queues::GRAPHICS].as_raw() as usize));
    send(&host, &list, &caller).unwrap();
    assert_eq!(host.take_ops().len(), 4);
    assert_eq!(host.signalled[crate::queues::GRAPHICS].load(Ordering::Acquire), 1);
    assert_window_idle();
    host.assert_no_unexpected_calls();
}

#[test]
fn late_compute_waits_for_fg_flight_while_execute_is_paused() {
    let _state = StateGuard::enter(20, 20);
    let _line = LineGuard::enter();
    let host = mock_host::MockHostGuard::new();
    host.set_graphics_defer_signal(true);
    let list = mock_host::new_mock_graphics_list();
    let caller = mock_host::new_mock_fence(Some(&host.graphics_state));
    let pause = mock_host::ExecutePause::new(list.as_raw() as usize);
    host.set_pause(Some(Arc::clone(&pause)));
    std::thread::scope(|s| {
        let thread = s.spawn(|| send(&host, &list, &caller));
        pause.wait_entered();
        compute_flight(&host);
        let waits = host.take_compute_waits();
        pause.allow_proceed();
        thread.join().unwrap().unwrap();
        pause.assert_released();
        assert_eq!(
            waits,
            vec![(host.fences[crate::queues::GRAPHICS].as_raw() as usize, 1)],
            "late COMPUTE submitted while FG is paused in ExecuteCommandLists must wait on the FG graphics fence mark"
        );
    });
    // SAFETY: complete the mock graphics fence so relay_land drains both flights cleanly.
    unsafe { host.fences[crate::queues::GRAPHICS].Signal(1) }.unwrap();
    assert_eq!(land_ready(&host), 2);
    assert_window_idle();
    host.assert_no_unexpected_calls();
}
