//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The title's submit thread begins a frame at the origin event
//!   ([`crate::frame`]), but the submission begins at the first work of the
//!   frame sent to the card ([`submit_started`]), behind the waits for the
//!   card ahead of it: a wait inside the submission would be counted as the
//!   application's submitting time, which the driver paces by. It ends after
//!   the final list is sent. Present markers bracket the swap chain call.
//!   With generation the first picture sent for this frame carries its
//!   number, not a later picture shown by the pacer.
//!
//! A frame's number is given at its tick, behind the driver's sleep (through
//! Streamline before it: its sleep takes the number), and has to stand on its
//! present, which another thread makes a tick or two later. It goes there
//! with the frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order. With no number waiting (a
//!   frame no tick built: the loading screen) the queue gets 0, a frame
//!   without markers; through Streamline, whose frame generation needs a
//!   number on every present, a new one.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`): the driver's own on Windows, and
//! under Proton dxvk-nvapi's, which hands them to vkd3d-proton's low latency
//! device (`VK_NV_low_latency2`). dxvk-nvapi numbers the frames anew in the
//! order it first sees each; vkd3d-proton takes the number 0 as none,
//! expects the presents' numbers to rise, and gives each submission the
//! lowest number of a simulation start above the last present's end. Numbers
//! from one counter that only ticks draw on, first marked at their ticks and
//! presented in the ticks' order, meet all of it, also where frames of ticks
//! and frames of none mix (into and out of the loading screen). Through
//! Streamline a present can come out of order there.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so NVAPI is first called where
//! the host device is sure to be there, and is not loaded at all while the
//! mode stays off.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use windows::core::Interface;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;
const GET_LATENCY: u32 = 0x1A58_7F9C;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// NVAPI's `NV_LATENCY_RESULT_PARAMS_V1` and its inline FrameReport.
#[repr(C)]
struct NvLatencyResult {
    version: u32,
    frame_report: [NvFrameReport; crate::slfg::abi::REFLEX_FRAME_REPORT_COUNT],
    reserved: [u8; 32],
}

#[repr(C)]
struct NvFrameReport {
    timing: FrameTiming,
    gpu_active_render_time_us: u32,
    gpu_frame_time_us: u32,
    camera_constructed_time: u64,
    cross_adapter_copy_time_us: u32,
    ai_frame_time_us: u32,
    reserved: [u8; 104],
}

type GetLatency = unsafe extern "C" fn(*mut c_void, *mut NvLatencyResult) -> i32;

const _: () = {
    assert!(size_of::<FrameTiming>() == 112);
    assert!(offset_of!(FrameTiming, frame_id) == 0);
    assert!(offset_of!(FrameTiming, input) == 8);
    assert!(offset_of!(FrameTiming, sim) == 16);
    assert!(offset_of!(FrameTiming, submit) == 32);
    assert!(offset_of!(FrameTiming, present) == 48);
    assert!(offset_of!(FrameTiming, driver) == 64);
    assert!(offset_of!(FrameTiming, os_queue) == 80);
    assert!(offset_of!(FrameTiming, gpu) == 96);
    assert!(size_of::<NvFrameReport>() == 240);
    assert!(offset_of!(NvFrameReport, timing) == 0);
    assert!(offset_of!(NvFrameReport, gpu_active_render_time_us) == 112);
    assert!(offset_of!(NvFrameReport, gpu_frame_time_us) == 116);
    assert!(offset_of!(NvFrameReport, camera_constructed_time) == 120);
    assert!(offset_of!(NvFrameReport, cross_adapter_copy_time_us) == 128);
    assert!(offset_of!(NvFrameReport, ai_frame_time_us) == 132);
    assert!(offset_of!(NvFrameReport, reserved) == 136);
    assert!(size_of::<NvLatencyResult>() == 15_400);
    assert!(offset_of!(NvLatencyResult, version) == 0);
    assert!(offset_of!(NvLatencyResult, frame_report) == 8);
    assert!(offset_of!(NvLatencyResult, reserved) == 15_368);
};

/// A structure's version word: its size, and version 1 above it.
const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

struct Api {
    /// Through Streamline (`crate::slfg`, whose frame generation needs its
    /// Reflex): the NVAPI fields are not used.
    streamline: bool,
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
    get_latency: Option<GetLatency>,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first).
static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
/// Last frame invalidated by a mode change. Serialize only mode changes
/// and marker calls, never sleep, frame recording or DXGI Present.
static GIVING: Mutex<u64> = Mutex::new(0);
const NONE: u8 = u8::MAX;

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        return larp_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    match API.get() {
        Some(Err(why)) if wanted != Mode::Off as u8 => larp_core::i18n::format("status.not_there", &[why]),
        _ if wanted != Mode::Off as u8 && !submitting().active => {
            larp_core::i18n::text("status.reflex_refused").to_owned()
        }
        _ => String::new(),
    }
}

/// The mode asked for; at least on while Streamline generates frames,
/// which needs Reflex.
fn wanted_now() -> u8 {
    let wanted = WANTED.load(Relaxed);
    if wanted == Mode::Off as u8 && crate::slfg::live() && crate::dlssfg::asked_count() != 0 { Mode::On as u8 } else { wanted }
}

fn apply_mode() {
    if GIVEN.load(Relaxed) != wanted_now() {
        give();
    }
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give() {
    let mut invalid_through = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) == wanted {
        return;
    }
    // Order: GIVING then SUBMITTING. Invalidate before changing the driver,
    // including On <-> Boost and refused changes. No frame lock across NVAPI.
    // If Sleep or Present is using the current mode, leave GIVEN unchanged
    // so the next apply_mode retries without waiting for the driver.
    let Some(last) = SUBMITTING.reset() else { return };
    *invalid_through = last;
    let on = wanted != Mode::Off as u8;
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let mut mode = SleepMode {
                version: version::<SleepMode>(),
                low_latency: u8::from(on),
                boost: u8::from(boost),
                minimum_interval_us: 0,
                use_markers: 1,
                use_min_queue_time: 0,
                reserved: [0; 30],
            };
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = if api.streamline {
                crate::slfg::reflex_set(u32::from(on) + u32::from(boost))
            } else {
                unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) }
            };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on {
                tracing::info!(
                    boost,
                    "Reflex: low latency mode on; the update thread sleeps before each game tick for as long as the driver says"
                );
                true
            } else {
                tracing::info!("Reflex: low latency mode off");
                false
            }
        }
    };
    {
        let mut frames = submitting();
        frames.active = active;
        frames.every_frame = matches!(api, Some(Ok(api)) if api.streamline);
    }
    GIVEN.store(wanted, Relaxed);
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let host = crate::host::host().ok_or("no host device")?;
    if crate::slfg::reflex_ready() {
        unsafe extern "C" fn unused_mode(_: *mut c_void, _: *mut SleepMode) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_sleep(_: *mut c_void) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_marker(_: *mut c_void, _: *mut Marker) -> i32 {
            -1
        }
        tracing::info!("Reflex: through Streamline (its frame generation needs Streamline's Reflex and PCL markers)");
        return Ok(Api {
            streamline: true,
            device: 0,
            set_sleep_mode: unused_mode,
            sleep: unused_sleep,
            marker: unused_marker,
            get_latency: None,
        });
    }
    let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // SAFETY: a terminated name.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    if module.is_null() {
        return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
    }
    // SAFETY: a loaded module and a terminated name.
    let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
        .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
    // SAFETY: NVAPI's one export, which takes a function's number and
    // returns the function or null.
    let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32, name: &str| {
        // SAFETY: as above.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (initialize, set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(find(INITIALIZE, "NvAPI_Initialize")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    // SAFETY: NVAPI's initialisation, which takes nothing.
    let status = unsafe { initialize() };
    if status != 0 {
        return Err(format!("NvAPI_Initialize: status {status}"));
    }
    let get_latency = find(GET_LATENCY, "NvAPI_D3D_GetLatency").ok().map(|f| {
        // SAFETY: find returned the non-null NVAPI entry with this header signature.
        unsafe { std::mem::transmute::<*mut c_void, GetLatency>(f) }
    });
    Ok(Api { streamline: false, device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker, get_latency })
}

/// A frame's number (0: none, the frame goes without markers), and whether a
/// tick gave it.
type Frame = (u64, bool);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    active: bool,
    /// Frames no tick built get a number too: Streamline's frame generation
    /// needs one on every present. Without it they get 0, so that the ticks'
    /// numbers have no gaps and none is passed by a present of such a frame.
    every_frame: bool,
    last: u64,
    // Token users reserve the mode, not the mutex, across driver calls.
    users: usize,
    tick: u64,
    flipped: u64,
    built: u64,
    posted: VecDeque<Frame>,
    current: Option<Frame>,
    /// The number of the frame the submit thread began whose submission has
    /// not started yet ([`submit_started`]); 0: none.
    unstarted: u64,
    /// The number of the frame whose `SubmitStart` has been claimed and is
    /// still being delivered outside the frame lock; 0: none. Competing
    /// submitters wait on [`State::start_done`] until delivery finishes so no
    /// queue execution or `SubmitEnd` can overtake `SubmitStart`.
    starting: u64,
    #[cfg(test)]
    waiters: usize,
    presenting: u64,
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

struct State {
    frames: Mutex<Submitting>,
    start_done: Condvar,
}

impl State {
    const fn new(frames: Submitting) -> Self {
        Self { frames: Mutex::new(frames), start_done: Condvar::new() }
    }

    fn default() -> Self {
        Self::new(Submitting::default())
    }

    fn lock(&self) -> MutexGuard<'_, Submitting> {
        self.frames.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    fn try_lock(&self) -> Result<MutexGuard<'_, Submitting>, std::sync::TryLockError<MutexGuard<'_, Submitting>>> {
        self.frames.try_lock()
    }

    fn wait_start<'a>(&self, guard: MutexGuard<'a, Submitting>) -> MutexGuard<'a, Submitting> {
        #[cfg(test)]
        {
            let mut guard = guard;
            guard.waiters += 1;
            let mut guard = self.start_done.wait(guard).unwrap_or_else(PoisonError::into_inner);
            guard.waiters -= 1;
            guard
        }
        #[cfg(not(test))]
        self.start_done.wait(guard).unwrap_or_else(PoisonError::into_inner)
    }

    /// Clears an in-flight start claim for `frame` and wakes competing
    /// submitters. Returns whether `frame` is still the active presentation.
    fn finish_start(&self, frame: u64) -> bool {
        let mut frames = self.lock();
        if frames.starting == frame {
            frames.starting = 0;
            self.start_done.notify_all();
        }
        frames.presenting == frame
    }

    fn reset(&self) -> Option<u64> {
        let mut frames = self.lock();
        let had_starting = frames.starting != 0;
        let last = frames.reset()?;
        if had_starting {
            self.start_done.notify_all();
        }
        Some(last)
    }
}

/// Clears [`Submitting::starting`] and notifies waiters once a claimed
/// `SubmitStart` callback returns or unwinds.
struct FinishStart<'a> {
    state: &'a State,
    frame: u64,
}

impl FinishStart<'_> {
    fn finish_presenting(mut self) -> bool {
        let frame = std::mem::take(&mut self.frame);
        self.state.finish_start(frame)
    }
}

impl Drop for FinishStart<'_> {
    fn drop(&mut self) {
        if self.frame != 0 {
            let _ = self.state.finish_start(self.frame);
        }
    }
}

static SUBMITTING: LazyLock<State> = LazyLock::new(State::default);

fn submitting() -> MutexGuard<'static, Submitting> {
    SUBMITTING.lock()
}

/// Read a token and exclude a mode reset in the same critical section.
/// Sleep and Present can overlap, including on different frames.
struct Token<'a> {
    state: &'a State,
    frame: u64,
}

impl<'a> Token<'a> {
    fn acquire(state: &'a State, select: impl FnOnce(&mut Submitting) -> u64) -> Option<Self> {
        let mut frames = state.lock();
        let frame = select(&mut frames);
        if frame == 0 {
            return None;
        }
        frames.users += 1;
        Some(Self { state, frame })
    }

    /// The driver's sleep before a game tick (`sleep`, given the number if
    /// it takes one), then the tick's number. The mode is held from before
    /// the sleep until the token drops. The number is drawn behind the sleep,
    /// next to its first marker, except through Streamline, whose sleep takes
    /// it. None while the mode is off.
    fn tick(state: &'a State, sleep: impl FnOnce(u64)) -> Option<Self> {
        let mut token = {
            let mut frames = state.lock();
            if !frames.active {
                return None;
            }
            frames.users += 1;
            let frame = if frames.every_frame { frames.begin_tick() } else { 0 };
            Self { state, frame }
        };
        sleep(token.frame);
        if token.frame == 0 {
            token.frame = state.lock().begin_tick();
        }
        Some(token)
    }
}

impl Drop for Token<'_> {
    fn drop(&mut self) {
        self.state.lock().users -= 1;
    }
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own (through
/// Streamline only: elsewhere such a present has none); built frames the
/// render thread did not begin and posted ones the submit thread did not;
/// calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn mark(frame: u64, kind: Kind) {
    // A caller may have obtained the number just before a mode switch.
    // Recheck under the mode lock so it cannot change until the marker returns.
    let invalid_through = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if frame <= *invalid_through {
        return;
    }
    let Some(Ok(api)) = API.get() else { return };
    if api.streamline {
        if crate::slfg::pcl_marker(frame, kind as u32) != 0 {
            REFUSED.fetch_add(1, Relaxed);
        }
        return;
    }
    let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
    // SAFETY: the host device and a structure of the version it names.
    if unsafe { (api.marker)(api.device as *mut c_void, &mut marker) } != 0 {
        REFUSED.fetch_add(1, Relaxed);
    }
}

fn parse_sleep_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether [`tick_begin`] invokes the driver's pre-tick sleep (`LARP_REFLEX_SLEEP`,
/// default `1`). Setting `LARP_REFLEX_SLEEP=0` keeps Reflex initialized and all
/// Streamline PCL frame markers active (required by DLSS Frame Generation) while
/// allowing one queued frame ahead so copy-queue work can overlap with graphics
/// work instead of waiting behind the pre-tick sleep.
fn sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sleep_enabled(std::env::var("LARP_REFLEX_SLEEP").ok().as_deref());
        if !on {
            tracing::info!(
                "Reflex: pre-tick CPU sleep disabled (LARP_REFLEX_SLEEP=0); Streamline Reflex & PCL markers remain active for frame generation"
            );
        }
        on
    })
}

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
pub fn tick_begin() {
    apply_mode();
    // (The token holds the mode until the marker is out.)
    let Some(token) = Token::tick(&SUBMITTING, driver_sleep) else { return };
    mark(token.frame, Kind::SimulationStart);
}

/// The driver's sleep, unless it is turned off; `frame`: the tick's number,
/// which Streamline's takes.
fn driver_sleep(frame: u64) {
    if sleep_enabled() && let Some(Ok(api)) = API.get() {
        let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        let refused = if api.streamline {
            crate::slfg::reflex_sleep(frame) != 0
        } else {
            // SAFETY: the host device.
            unsafe { (api.sleep)(api.device as *mut c_void) != 0 }
        };
        if refused {
            REFUSED.fetch_add(1, Relaxed);
        }
        slept(before.elapsed().as_micros() as u64);
    }
}

/// Counts a sleep before a game tick of `us` microseconds, for [`line`].
fn slept(us: u64) {
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(us, Relaxed);
    LONGEST_US.fetch_max(us, Relaxed);
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    apply_mode();
    let frame = std::mem::take(&mut submitting().tick);
    if frame != 0 {
        mark(frame, Kind::SimulationEnd);
    }
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    let mut frames = submitting();
    let frame = frames.tick;
    if frame == 0 || frames.flipped == frame {
        return;
    }
    frames.flipped = frame;
    if std::mem::replace(&mut frames.built, frame) != 0 {
        NOT_BEGUN.fetch_add(1, Relaxed);
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own, or none
/// ([`Submitting::own_number`]).
pub fn frame_posted(token: u64) {
    let mut submitting = submitting();
    let built = std::mem::take(&mut submitting.built);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !submitting.active {
        return;
    }
    // (A frame without a number joins the queue too: it has an item.)
    let frame = if built != 0 { (built, true) } else { (submitting.own_number(), false) };
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own. Its submission starts
/// with its first work ([`submit_started`]).
pub(crate) fn submit_begin() {
    apply_mode();
    submitting().begin_submission();
}

/// The frame the submit thread is in sends its first work to the card: the
/// start of its submission is marked. Called ahead of every submission that
/// may be the first, behind the waits for the card before it; only the first
/// call of a frame marks. Any thread, with the host's submission lock held or
/// not (order: that lock, then the frame lock, then the mode's).
pub(crate) fn submit_started() {
    start_submission(&SUBMITTING, &mark);
}

fn start_submission(state: &State, marker: &dyn Fn(u64, Kind)) {
    // The frame lock is let go before the marker takes `GIVING`. Retain the
    // pending start observed on entry so a waiter woken after a later origin
    // cannot steal the next frame's start.
    let frame = {
        let mut frames = state.lock();
        let wait_starting = frames.starting;
        let observed = frames.unstarted;
        loop {
            if frames.starting != 0
                && (frames.starting == wait_starting
                    || (observed != 0 && (frames.starting == observed || frames.unstarted == observed)))
            {
                frames = state.wait_start(frames);
                continue;
            }
            if observed != 0 && frames.unstarted == observed {
                frames.unstarted = 0;
                frames.starting = observed;
                break observed;
            }
            break 0;
        }
    };
    if frame != 0 {
        let _finish = FinishStart { state, frame };
        marker(frame, Kind::SubmitStart);
    }
}

impl Submitting {
    /// The frame's number, 0 for one that goes without markers. A frame
    /// before it that sent nothing is dropped from `unstarted` unmarked.
    fn begin_submission(&mut self) -> u64 {
        if !self.active {
            return 0;
        }
        let frame = self.posted.pop_front().unwrap_or_else(|| (self.own_number(), false));
        self.current = Some(frame);
        self.unstarted = frame.0;
        frame.0
    }

    /// The number of the tick that begins now.
    fn begin_tick(&mut self) -> u64 {
        self.tick = self.number();
        self.tick
    }

    /// The number of a frame no tick built: a new one where every frame
    /// needs one, else none.
    fn own_number(&mut self) -> u64 {
        if self.every_frame { self.number() } else { 0 }
    }

    fn number(&mut self) -> u64 {
        self.last += 1;
        self.last
    }

    fn reset(&mut self) -> Option<u64> {
        if self.users != 0 {
            return None;
        }
        // Never reuse a number, including after a refused mode change.
        *self = Self {
            last: self.last,
            #[cfg(test)]
            waiters: self.waiters,
            ..Self::default()
        };
        Some(self.last)
    }

    fn take_frame(&mut self) -> Frame {
        if !self.active {
            return (0, false);
        }
        let frame = self.current.take().unwrap_or_else(|| (self.own_number(), false));
        self.presenting = frame.0;
        frame
    }
}

/// How a host own-list submission (`Host::run_own`) marks the current frame's
/// submission: `Start` marks only submission start before preparation work
/// executes (leaving `SubmitEnd` to the later display list), while `Finish`
/// marks start if unstarted before execution and `SubmitEnd` after signalling.
/// Pacer lists pass `None` and emit no markers.
pub(crate) enum FrameWork<'a, 'frame> {
    Start(&'a Presentation<'frame>),
    Finish(&'a mut Presentation<'frame>),
}

impl<'a, 'frame> FrameWork<'a, 'frame> {
    pub(crate) fn start(&self) {
        match self {
            Self::Start(frame) => frame.start(),
            Self::Finish(frame) => frame.start(),
        }
    }

    pub(crate) fn into_finish(self) -> Option<&'a mut Presentation<'frame>> {
        match self {
            Self::Start(_) => None,
            Self::Finish(frame) => Some(frame),
        }
    }
}

/// The title frame reserved for composition, Streamline tags and one DXGI call.
pub(crate) struct Presentation<'a> {
    frame: u64,
    token: Option<Token<'a>>,
    state: &'a State,
    marker: &'a dyn Fn(u64, Kind),
    submitted: bool,
}

impl<'a> Presentation<'a> {
    fn begin(state: &'a State, marker: &'a dyn Fn(u64, Kind)) -> Self {
        let (frame, ticked) = state.lock().take_frame();
        if frame != 0 {
            if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
        }
        Self { frame, token: None, state, marker, submitted: false }
    }

    #[cfg(test)]
    fn id(&self) -> u64 {
        if self.frame != 0 && self.state.lock().presenting == self.frame {
            self.frame
        } else {
            0
        }
    }

    /// Pins the mode from Streamline tagging through PresentEnd. A reset
    /// before tagging leaves both the tags and the markers without a token.
    pub(crate) fn pin(&mut self) -> u64 {
        if self.token.is_none() && self.frame != 0 {
            self.token = Token::acquire(self.state, |frames| {
                if frames.presenting == self.frame { self.frame } else { 0 }
            });
        }
        self.token.as_ref().map_or(0, |token| token.frame)
    }

    /// Waits for any in-flight start claim to finish delivery, claims and
    /// delivers `SubmitStart` if this frame is still unstarted, and reports
    /// whether this presentation is still active.
    fn ensure_started(&self) -> bool {
        if self.frame == 0 {
            return false;
        }
        // Release the frame lock before `marker` takes `GIVING`.
        let claimed = {
            let mut state = self.state.lock();
            let wait_starting = state.starting;
            loop {
                if state.presenting != self.frame {
                    return false;
                }
                if state.starting != 0
                    && (state.starting == wait_starting
                        || state.starting == self.frame
                        || state.unstarted == self.frame)
                {
                    state = self.state.wait_start(state);
                    continue;
                }
                if state.unstarted == self.frame {
                    state.unstarted = 0;
                    state.starting = self.frame;
                    break true;
                }
                break false;
            }
        };
        if claimed {
            let finish = FinishStart { state: self.state, frame: self.frame };
            (self.marker)(self.frame, Kind::SubmitStart);
            return finish.finish_presenting();
        }
        true
    }

    /// Marks the frame's submission start before its own GPU work executes,
    /// waiting for any competing submitter's in-flight `SubmitStart` to finish
    /// delivery first.
    pub(crate) fn start(&self) {
        let _ = self.ensure_started();
    }

    /// Ends submission after the last composition list has been sent.
    pub(crate) fn submitted(&mut self) {
        // Order: Host::submitted (for a copy), then the frame lock. Release
        // the frame lock before mark takes GIVING and rechecks the number.
        if !self.submitted && self.ensure_started() {
            (self.marker)(self.frame, Kind::SubmitEnd);
        }
        self.submitted = true;
    }

    /// Brackets only the swap chain call, even on a failed HRESULT.
    pub(crate) fn present<R>(&mut self, call: impl FnOnce() -> R) -> R {
        if self.pin() == 0 {
            self.clear();
            return call();
        }
        (self.marker)(self.frame, Kind::PresentStart);
        let result = call();
        (self.marker)(self.frame, Kind::PresentEnd);
        self.clear();
        result
    }

    fn clear(&mut self) {
        if self.frame != 0 {
            let mut state = self.state.lock();
            if state.presenting == self.frame {
                state.presenting = 0;
            }
            if state.unstarted == self.frame {
                state.unstarted = 0;
            }
            self.frame = 0;
        }
        self.token = None;
    }
}

impl Drop for Presentation<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Reserves the submit thread's frame without ending its submission.
pub(crate) fn presentation() -> Presentation<'static> {
    apply_mode();
    Presentation::begin(&SUBMITTING, &mark)
}

/// Mark a final list only after its signal succeeds, before registering the fence wait.
pub(crate) fn before_fence<T, E>(
    signal: Result<T, E>,
    reflex: Option<&mut Presentation<'_>>,
    register: impl FnOnce(T) -> Result<(), E>,
) -> Result<(), E> {
    let value = signal?;
    if let Some(frame) = reflex {
        frame.submitted();
    }
    register(value)
}

/// Catch-up and paced pictures have no frame of their own to mark.
pub(crate) fn present<R>(frame: Option<&mut Presentation<'_>>, call: impl FnOnce() -> R) -> R {
    match frame {
        Some(frame) => frame.present(call),
        None => call(),
    }
}

/// The timestamp prefix of NVAPI's FrameReport, in microseconds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FrameTiming {
    frame_id: u64,
    input: u64,
    sim: [u64; 2],
    submit: [u64; 2],
    present: [u64; 2],
    driver: [u64; 2],
    os_queue: [u64; 2],
    gpu: [u64; 2],
}

impl From<&crate::slfg::abi::ReflexReport> for FrameTiming {
    fn from(r: &crate::slfg::abi::ReflexReport) -> Self {
        Self {
            frame_id: r.frame_id,
            input: r.input_sample_time,
            sim: [r.sim_start_time, r.sim_end_time],
            submit: [r.render_submit_start_time, r.render_submit_end_time],
            present: [r.present_start_time, r.present_end_time],
            driver: [r.driver_start_time, r.driver_end_time],
            os_queue: [r.os_render_queue_start_time, r.os_render_queue_end_time],
            gpu: [r.gpu_render_start_time, r.gpu_render_end_time],
        }
    }
}

impl NvLatencyResult {
    fn new() -> Box<Self> {
        // SAFETY: this layout contains only integers. Allocate the whole
        // result directly on the heap even in a debug build.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }

    fn reports(&mut self, query: impl FnOnce(&mut Self) -> i32) -> Option<Vec<FrameTiming>> {
        // SAFETY: exclusive access to an integer-only output buffer. Clear
        // stale rows and reserved fields before restoring the version word.
        unsafe { std::ptr::write_bytes(self, 0, 1) };
        self.version = version::<Self>();
        (query(self) == 0).then(|| self.frame_report.iter().map(|r| r.timing).collect())
    }
}

fn latency_reports(api: &Api) -> Option<Vec<FrameTiming>> {
    if api.streamline {
        return crate::slfg::reflex_latency_reports();
    }
    static BUFFER: LazyLock<Mutex<Box<NvLatencyResult>>> = LazyLock::new(|| Mutex::new(NvLatencyResult::new()));
    let get = api.get_latency?;
    BUFFER.try_lock().ok()?.reports(|result| {
        // SAFETY: the process-lifetime host device and exclusive v1 output
        // storage are valid for the duration of this synchronous call.
        unsafe { get(api.device as *mut c_void, result) }
    })
}

#[derive(Default)]
struct Stage {
    count: usize,
    sum_us: u128,
    max_us: u64,
}

impl Stage {
    // Each stage needs its own nonzero, strictly increasing timestamps.
    fn add(&mut self, [start, end]: [u64; 2]) -> bool {
        let us = end.saturating_sub(start);
        if start == 0 || us == 0 {
            return false;
        }
        self.count += 1;
        self.sum_us += u128::from(us);
        self.max_us = self.max_us.max(us);
        true
    }

    fn millis(&self) -> Option<(usize, f64, f64)> {
        (self.count != 0).then(|| {
            (self.count, self.sum_us as f64 / self.count as f64 / 1e3, self.max_us as f64 / 1e3)
        })
    }
}

#[derive(Default)]
struct Latency {
    frames: usize,
    sim: Stage,
    submit: Stage,
    driver_present: Stage,
    queue: Stage,
    gpu: Stage,
    total: Stage,
}

// The meter can miss frames between snapshots. Count only the new rows
// the driver actually returned, even if the ring wrapped or repeated a row.
fn latency(reports: &mut [FrameTiming], last_frame_id: &mut u64) -> Option<Latency> {
    reports.sort_unstable_by_key(|r| r.frame_id);
    let mut stats = Latency::default();
    for r in reports {
        if r.frame_id <= *last_frame_id {
            continue;
        }
        let mut valid = stats.sim.add(r.sim);
        valid |= stats.submit.add(r.submit);
        // One interval per frame: driver start to end when valid, otherwise
        // Present start to end. These intervals can overlap; never sum them.
        valid |= stats.driver_present.add(r.driver) || stats.driver_present.add(r.present);
        valid |= stats.queue.add(r.os_queue);
        valid |= stats.gpu.add(r.gpu);
        // gpuActiveRenderTimeUs is a duration excluding idle time. Only
        // gpuRenderEndTime is an endpoint on the input sample's clock.
        valid |= stats.total.add([r.input, r.gpu[1]]);
        if valid {
            stats.frames += 1;
            *last_frame_id = r.frame_id;
        }
    }
    (stats.frames != 0).then_some(stats)
}

impl std::fmt::Display for Latency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frames={}", self.frames)?;
        for (name, stage) in [
            ("sim", &self.sim),
            ("submit", &self.submit),
            ("driver_present", &self.driver_present),
            ("queue", &self.queue),
            ("gpu", &self.gpu),
            ("total", &self.total),
        ] {
            if let Some((count, avg, max)) = stage.millis() {
                write!(f, ", {name} n={count} avg={avg:.2} ms max={max:.2} ms")?;
            }
        }
        Ok(())
    }
}

/// Format a supplied snapshot with the meter's aggregation and frame cursor.
#[cfg(test)]
pub(crate) fn latency_line_for_test(reports: &mut [FrameTiming], last: &mut u64) -> Option<String> {
    latency(reports, last).map(|stats| stats.to_string())
}

fn latency_since_line() -> Option<Latency> {
    static LAST: Mutex<u64> = Mutex::new(0);
    let mut reports = latency_reports(API.get()?.as_ref().ok()?)?;
    latency(&mut reports, &mut LAST.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The log's lines of what was counted since the last, while the mode is
/// on, right after the frame line (`crate::host`'s meter): the sleeps for a
/// release build too, indented as that line's continuation, where there
/// were any (none with `LARP_REFLEX_SLEEP=0` or without a game tick).
/// New driver samples get a separate latency line even without sleeps.
pub(crate) fn line() {
    // Taken while the mode is off too: sleeps from before it went off are
    // not of the time since the last line once it is on again.
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    let longest = LONGEST_US.swap(0, Relaxed);
    if !submitting().active {
        return;
    }
    if sleeps != 0 {
        tracing::info!(
            "  Reflex: {} sleeps before a game tick since the last line, {:.1} ms on average, the longest {:.1} ms",
            sleeps,
            slept as f64 / 1e3 / sleeps as f64,
            longest as f64 / 1e3,
        );
    }
    if let Some(stats) = latency_since_line() {
        tracing::info!("  Reflex latency: {stats}");
    }
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        longest as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
}

/// For tests of [`line`] through the frame meter (`crate::host`'s
/// `meter_tests`, under their lock: the mode and the counts are
/// process-wide).
#[cfg(test)]
pub(crate) mod testing {
    use super::{LONGEST_US, Relaxed, SLEEPS, SLEPT_US, submitting};

    /// Counts a private frame's submission end markers through cleanup.
    pub(crate) fn with_frame(run: impl FnOnce(&mut super::Presentation<'_>, &std::cell::Cell<usize>)) -> usize {
        let state = super::State::new(super::Submitting { active: true, every_frame: true, ..Default::default() });
        let ends = std::cell::Cell::new(0);
        let mark = |id, kind| {
            assert_eq!((id, kind), (1, super::Kind::SubmitEnd));
            ends.set(ends.get() + 1);
        };
        let mut frame = super::Presentation::begin(&state, &mark);
        run(&mut frame, &ends);
        drop(frame);
        assert_eq!(state.lock().presenting, 0);
        ends.get()
    }

    /// Runs `run` with an unstarted begun tick frame (ID 1) and invokes `on_mark`
    /// with `(frame_id, is_start)` for each submission marker emitted.
    pub(crate) fn with_unstarted_frame(
        on_mark: impl Fn(u64, bool),
        run: impl FnOnce(&mut super::Presentation<'_>),
    ) {
        let state = super::State::new(super::Submitting {
            active: true,
            posted: super::VecDeque::from([(1, true)]),
            last: 1,
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 1);
        let mark = |id, kind| match kind {
            super::Kind::SubmitStart => on_mark(id, true),
            super::Kind::SubmitEnd => on_mark(id, false),
            other => panic!("unexpected marker in send_frame test: ({id}, {other:?})"),
        };
        let mut frame = super::Presentation::begin(&state, &mark);
        run(&mut frame);
        drop(frame);
        let locked = state.lock();
        assert_eq!((locked.presenting, locked.unstarted, locked.starting), (0, 0, 0));
    }

    /// Runs `run` with an unstarted begun tick frame (ID 1), a `Presentation`
    /// for `Host::send_frame`, and a `Sync` `submit_started` closure sharing the
    /// same state so two submitter threads can race through a gated callback.
    pub(crate) fn with_competing_submitter(
        on_mark: &(dyn Fn(u64, bool) + Sync),
        run: impl FnOnce(&mut super::Presentation<'_>, &(dyn Fn() + Sync)),
    ) {
        let state = super::State::new(super::Submitting {
            active: true,
            posted: super::VecDeque::from([(1, true)]),
            last: 1,
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 1);
        let mark = |id, kind| {
            assert!(
                state.try_lock().is_ok(),
                "frame lock must not be held across a marker callback"
            );
            match kind {
                super::Kind::SubmitStart => on_mark(id, true),
                super::Kind::SubmitEnd => on_mark(id, false),
                other => panic!("unexpected marker in competing-submitter test: ({id}, {other:?})"),
            }
        };
        let other_start = || super::start_submission(&state, &mark);
        let mut frame = super::Presentation::begin(&state, &mark);
        run(&mut frame, &other_start);
        drop(frame);
        let locked = state.lock();
        assert_eq!((locked.presenting, locked.unstarted, locked.starting), (0, 0, 0));
    }

    /// The mode on, as if the driver had taken it, until dropped; then off
    /// with no sleeps counted.
    pub(crate) struct On;

    impl On {
        pub(crate) fn new() -> Self {
            submitting().active = true;
            On
        }
    }

    impl Drop for On {
        fn drop(&mut self) {
            submitting().active = false;
            for count in [&SLEEPS, &SLEPT_US, &LONGEST_US] {
                count.store(0, Relaxed);
            }
        }
    }

    /// A sleep before a game tick of `us` microseconds, counted as
    /// `tick_begin` counts the driver's.
    pub(crate) fn slept(us: u64) {
        super::slept(us);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn nvapi_latency_v1_resets_previous_results_and_ignores_failed_queries() {
        assert_eq!(size_of::<NvLatencyResult>(), 15_400);
        assert_eq!(offset_of!(NvLatencyResult, frame_report), 8);
        assert_eq!(offset_of!(NvLatencyResult, reserved), 15_368);
        assert_eq!(size_of::<NvFrameReport>(), 240);
        assert_eq!(offset_of!(NvFrameReport, gpu_active_render_time_us), 112);
        let mut result = NvLatencyResult::new();
        let rejected = result.reports(|out| {
            assert_eq!(out.version, 0x0001_3c28);
            out.frame_report[63].timing.frame_id = 90;
            out.frame_report[63].timing.gpu = [1_000, 1_500];
            out.reserved.fill(255);
            -1
        });
        assert!(rejected.is_none());
        let mut reports = result.reports(|out| {
            assert_eq!(out.frame_report[63].timing.frame_id, 0);
            assert_eq!(out.reserved, [0; 32]);
            out.frame_report[0].timing.frame_id = 91;
            out.frame_report[0].timing.gpu = [3_000, 4_250];
            0
        }).unwrap();
        let mut last = 0;
        let summary = latency(&mut reports, &mut last).unwrap();
        assert_eq!(last, 91);
        assert_eq!(summary.gpu.millis(), Some((1, 1.25, 1.25)));
    }

    fn nvapi_reports(rows: &[FrameTiming]) -> Vec<FrameTiming> {
        NvLatencyResult::new().reports(|out| {
            for (report, row) in out.frame_report.iter_mut().zip(rows) {
                report.timing = *row;
            }
            0
        }).expect("successful NVAPI query")
    }

    fn streamline_reports(rows: &[FrameTiming]) -> Vec<FrameTiming> {
        rows.iter().map(|row| FrameTiming::from(&crate::slfg::abi::ReflexReport {
            frame_id: row.frame_id,
            os_render_queue_start_time: row.os_queue[0],
            os_render_queue_end_time: row.os_queue[1],
            gpu_render_start_time: row.gpu[0],
            gpu_render_end_time: row.gpu[1],
            ..Default::default()
        })).collect()
    }

    fn check_queue_only(convert: fn(&[FrameTiming]) -> Vec<FrameTiming>) {
        let mut last = 0;
        let mut invalid = convert(&[[0, 7_500], [5_000, 5_000], [7_500, 5_000]].map(|os_queue| {
            FrameTiming { frame_id: 1, os_queue, ..Default::default() }
        }));
        assert!(latency_line_for_test(&mut invalid, &mut last).is_none());
        assert_eq!(last, 0);

        let frame = FrameTiming { frame_id: 1, os_queue: [5_000, 7_500], ..Default::default() };
        let mut reports = convert(&[frame, frame]);
        let line = latency_line_for_test(&mut reports, &mut last);
        assert_eq!(line.as_deref(), Some("frames=1, queue n=1 avg=2.50 ms max=2.50 ms"));
        assert_eq!(last, 1);
        assert!(latency_line_for_test(&mut reports, &mut last).is_none());
    }

    fn check_mixed_queue(convert: fn(&[FrameTiming]) -> Vec<FrameTiming>) {
        let frame = |frame_id, os_queue| FrameTiming {
            frame_id,
            os_queue,
            gpu: [8_000, 9_000],
            ..Default::default()
        };
        let mut reports = convert(&[frame(1, [5_000, 7_500]), frame(2, [6_000, 7_500]), frame(3, [0, 7_500])]);
        let mut last = 0;
        let line = latency_line_for_test(&mut reports, &mut last);
        assert_eq!(
            line.as_deref(),
            Some("frames=3, queue n=2 avg=2.00 ms max=2.50 ms, gpu n=3 avg=1.00 ms max=1.00 ms")
        );
        assert_eq!(last, 3);
    }

    #[test]
    fn nvapi_queue_only() {
        check_queue_only(nvapi_reports);
    }

    #[test]
    fn streamline_queue_only() {
        check_queue_only(streamline_reports);
    }

    #[test]
    fn nvapi_mixed_queue() {
        check_mixed_queue(nvapi_reports);
    }

    #[test]
    fn streamline_mixed_queue() {
        check_mixed_queue(streamline_reports);
    }

    #[test]
    fn latency_snapshots_count_only_new_frames_in_any_ring_order() {
        let frame = |id| FrameTiming {
            frame_id: id,
            gpu: [1_000, 2_000],
            ..Default::default()
        };
        let mut last = 0;
        let mut first: [_; 64] = std::array::from_fn(|i| frame(64 - i as u64));
        let mut next: [_; 64] = std::array::from_fn(|i| frame(33 + i as u64));
        next.rotate_right(12);
        assert_eq!(latency(&mut first, &mut last).unwrap().frames, 64);
        assert_eq!(last, 64);
        let summary = latency(&mut next, &mut last).unwrap();
        assert_eq!((summary.frames, last), (32, 96));
        assert_eq!(summary.gpu.millis(), Some((32, 1.0, 1.0)));
        assert!(latency(&mut next, &mut last).is_none());
        assert!(latency(&mut first, &mut last).is_none());
        assert_eq!(last, 96);
    }

    #[test]
    fn latency_uses_only_valid_pairs_and_each_stages_own_count() {
        let mut reports = [
            FrameTiming {
                frame_id: 7,
                input: 500,
                sim: [1_000, 2_500],
                submit: [3_000, 4_000],
                present: [5_000, 5_250],
                gpu: [6_000, 9_000],
                ..Default::default()
            },
            FrameTiming {
                frame_id: 8,
                input: 0,
                sim: [3_500, 7_000],
                submit: [0, u64::MAX],
                driver: [8_000, 8_750],
                gpu: [9_000, 10_000],
                ..Default::default()
            },
            FrameTiming {
                frame_id: 9,
                input: u64::MAX,
                sim: [1, 1],
                submit: [4, 3],
                present: [5, 0],
                gpu: [10, 9],
                ..Default::default()
            },
        ];
        let mut last = 0;
        let summary = latency(&mut reports, &mut last).unwrap();
        assert_eq!((summary.frames, last), (2, 8));
        assert_eq!(summary.sim.millis(), Some((2, 2.5, 3.5)));
        assert_eq!(summary.submit.millis(), Some((1, 1.0, 1.0)));
        assert_eq!(summary.driver_present.millis(), Some((2, 0.5, 0.75)));
        assert_eq!(summary.gpu.millis(), Some((2, 2.0, 3.0)));
        assert_eq!(summary.total.millis(), Some((1, 8.5, 8.5)));
        assert!(latency(&mut reports, &mut last).is_none());
    }

    #[test]
    fn latency_line_needs_a_valid_new_sample() {
        let mut last = 0;
        let mut reports = [FrameTiming::default(); 64];
        reports[1].frame_id = 1;
        reports[2].gpu = [1, 21];
        assert!(latency(&mut reports, &mut last).is_none());
        assert_eq!(last, 0);
        let completed = FrameTiming { frame_id: 1, gpu: [1, 21], ..Default::default() };
        let mut reports = [completed, completed];
        let summary = latency(&mut reports, &mut last).unwrap();
        assert_eq!(summary.frames, 1);
        assert_eq!(summary.gpu.millis(), Some((1, 0.02, 0.02)));
        assert_eq!(summary.total.millis(), None);
        assert_eq!(summary.to_string(), "frames=1, gpu n=1 avg=0.02 ms max=0.02 ms");
        assert!(latency(&mut reports, &mut last).is_none());
    }

    #[test]
    fn streamline_latency_uses_timestamps_only_and_prefers_the_driver_pair() {
        let report = crate::slfg::abi::ReflexReport {
            frame_id: 5,
            input_sample_time: 1_000,
            sim_start_time: 2_000,
            sim_end_time: 3_000,
            render_submit_start_time: 3_000,
            render_submit_end_time: 5_000,
            present_start_time: 5_000,
            present_end_time: 5_125,
            driver_start_time: 6_000,
            driver_end_time: 9_000,
            gpu_render_start_time: 10_000,
            gpu_render_end_time: 14_000,
            gpu_active_render_time_us: 2_500,
            ..Default::default()
        };
        let mut last = 0;
        let stats = latency(&mut [FrameTiming::from(&report)], &mut last).unwrap();
        assert_eq!(last, 5);
        assert_eq!(stats.sim.millis(), Some((1, 1.0, 1.0)));
        assert_eq!(stats.submit.millis(), Some((1, 2.0, 2.0)));
        assert_eq!(stats.driver_present.millis(), Some((1, 3.0, 3.0)));
        assert_eq!(stats.gpu.millis(), Some((1, 4.0, 4.0)));
        assert_eq!(stats.total.millis(), Some((1, 13.0, 13.0)));
    }

    #[test]
    fn reflex_markers_bracket_present_after_submission_with_one_fg_token() {
        let state = State::new(Submitting {
            active: true,
            last: 42,
            posted: VecDeque::from([(41, true), (42, false)]),
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 41);
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        start_submission(&state, &mark);
        assert_eq!(events.take(), [(41, Kind::SubmitStart)]);
        let mut present = Presentation::begin(&state, &mark);
        assert!(events.borrow().is_empty(), "copy list still recording: {events:?}");
        present.submitted();
        assert_eq!(*events.borrow(), [(41, Kind::SubmitEnd)]);
        assert_eq!(present.pin(), 41, "Streamline needs the same token before Present");
        let result = present.present(|| {
            assert_eq!(*events.borrow(), [(41, Kind::SubmitEnd), (41, Kind::PresentStart)]);
            assert_eq!(state.lock().presenting, 41);
            -1
        });
        assert_eq!(result, -1);
        assert_eq!(present.id(), 0);
        assert_eq!(*events.borrow(), [(41, Kind::SubmitEnd), (41, Kind::PresentStart), (41, Kind::PresentEnd)]);
        assert_eq!(state.lock().begin_submission(), 42);
    }

    #[test]
    fn reflex_mode_change_discards_posted_current_and_presenting_frames() {
        let state = State::new(Submitting {
            active: true,
            last: 46,
            tick: 46,
            flipped: 45,
            built: 45,
            posted: VecDeque::from([(43, true), (44, false)]),
            current: Some((41, true)),
            ..Default::default()
        });
        let old = Presentation::begin(&state, &|_, _| {});
        assert_eq!(old.id(), 41);
        {
            let mut frames = state.lock();
            frames.current = Some((42, false));
            assert_eq!(frames.reset(), Some(46));
            assert_eq!(frames.take_frame(), (0, false), "inactive frames have no token");
            frames.active = true;
            assert!(frames.posted.is_empty(), "old tokens survived Off -> On: {:?}", frames.posted);
            assert_eq!(frames.current, None);
            assert_eq!((frames.tick, frames.flipped, frames.built, frames.presenting), (0, 0, 0, 0));
            frames.every_frame = true;
            assert_eq!(frames.begin_submission(), 47, "first new submission must get a fresh number");
        }
        let fresh = Presentation::begin(&state, &|_, _| {});
        assert_eq!(old.id(), 0);
        drop(old);
        assert_eq!(fresh.id(), 47);
    }

    #[test]
    fn reflex_mode_reset_cannot_split_sleep_tags_and_present_from_their_tokens() {
        let state = State::new(Submitting { active: true, last: 61, current: Some((61, true)), ..Default::default() });
        let reset = || {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| state.try_lock().expect("no frame mutex across a driver call").reset())
                    .join()
                    .unwrap()
            })
        };
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        let mut present = Presentation::begin(&state, &mark);
        present.submitted();
        let sleep = Token::tick(&state, |_| assert_eq!(reset(), None, "during the driver's sleep")).expect("active tick");
        assert_eq!(reset(), None, "between the sleep and the simulation's marker");
        assert_eq!(sleep.frame, 62);
        let tag = present.pin();
        drop(sleep);
        assert_eq!(reset(), None, "between reading the token and tagging");
        assert_eq!(tag, 61);
        present.present(|| {
            assert_eq!(reset(), None, "during DXGI Present");
        });
        assert_eq!(*events.borrow(), [(61, Kind::SubmitEnd), (tag, Kind::PresentStart), (tag, Kind::PresentEnd)]);
        state.lock().current = Some((62, true));
        let mut stale = Presentation::begin(&state, &mark);
        assert_eq!(reset(), Some(62), "reset must make progress after both calls");
        assert!(Token::tick(&state, |_| panic!("no sleep while the mode is off")).is_none());
        assert_eq!(stale.pin(), 0, "reset before tagging");
        assert_eq!(stale.present(|| 17), 17);
        assert_eq!(stale.frame, 0, "clear immediately, before Drop");
        assert_eq!(events.borrow().len(), 3);
    }

    #[test]
    fn reflex_submit_end_precedes_synchronous_fence_wait_only_on_success() {
        let state = State::new(Submitting { active: true, every_frame: true, ..Default::default() });
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        let mut present = Presentation::begin(&state, &mark);
        let failed = before_fence(Err("signal"), Some(&mut present), |()| panic!("wait after failed signal"));
        assert_eq!(failed, Err("signal"));
        assert!(events.borrow().is_empty());
        before_fence(
            Ok::<_, ()>(19),
            Some(&mut present),
            |value| {
                assert_eq!(value, 19);
                assert_eq!(*events.borrow(), [(1, Kind::SubmitEnd)], "before fence wait registration");
                Ok(())
            },
        )
        .unwrap();
        present.present(|| ());
        assert_eq!(*events.borrow(), [(1, Kind::SubmitEnd), (1, Kind::PresentStart), (1, Kind::PresentEnd)]);
    }

    #[test]
    fn reflex_manual_generation_skips_catch_up_and_keeps_fallback_token() {
        let state = State::new(Submitting { active: true, every_frame: true, last: 70, ..Default::default() });
        let events = RefCell::new(Vec::new());
        let mark = |id, kind| events.borrow_mut().push((id, kind));
        let mut frame = Presentation::begin(&state, &mark);
        before_fence(Ok::<_, ()>(()), None, |()| Ok(())).unwrap();
        present(None, || ());
        assert!(events.borrow().is_empty(), "previous picture consumed this frame: {events:?}");
        before_fence(Ok::<_, ()>(()), None, |()| Ok(())).unwrap();
        assert_eq!(frame.id(), 71);
        assert!(events.borrow().is_empty(), "generation is not the display list");
        before_fence(Ok::<_, ()>(()), Some(&mut frame), |()| {
            assert_eq!(*events.borrow(), [(71, Kind::SubmitEnd)], "before fence wait and the Present turn");
            Ok(())
        })
        .unwrap();
        present(Some(&mut frame), || {
            assert_eq!(*events.borrow(), [(71, Kind::SubmitEnd), (71, Kind::PresentStart)]);
        });
        present(None, || ());
        assert_eq!(*events.borrow(), [(71, Kind::SubmitEnd), (71, Kind::PresentStart), (71, Kind::PresentEnd)]);
        let fallback = Presentation::begin(&state, &mark);
        assert_eq!(fallback.id(), 72);
        drop(fallback);
        assert_eq!(events.borrow().len(), 3, "failed composition has no final signal");
        assert_eq!(state.lock().presenting, 0);
    }

    #[test]
    fn reflex_abort_after_generation_wait_has_no_submit_end() {
        let state = State::new(Submitting { active: true, every_frame: true, ..Default::default() });
        let events = RefCell::new(Vec::new());
        let mark = |id, kind| events.borrow_mut().push((id, kind));
        let mut frame = Presentation::begin(&state, &mark);
        assert_eq!(frame.id(), 1);
        before_fence(Ok::<_, ()>(()), None, |()| {
            assert!(events.borrow().is_empty(), "preparation wait");
            Ok(())
        })
        .unwrap();
        // GetBuffer can fail before the display list runs. A failed
        // signal for that list must leave the same cleanup to Drop.
        let failed = before_fence(Err("signal"), Some(&mut frame), |()| panic!("wait after failed signal"));
        assert_eq!(failed, Err("signal"));
        drop(frame);
        assert!(events.borrow().is_empty(), "aborted frame: {events:?}");
        assert_eq!(state.lock().presenting, 0);
        let mut next = Presentation::begin(&state, &mark);
        before_fence(Ok::<_, ()>(()), Some(&mut next), |()| Ok(())).unwrap();
        assert_eq!(*events.borrow(), [(2, Kind::SubmitEnd)]);
    }

    /// What `frame_posted` does for a frame: one a tick built, or none did.
    fn post(frames: &mut Submitting, built: Option<u64>) {
        let frame = built.map_or_else(|| (frames.own_number(), false), |n| (n, true));
        frames.posted.push_back(frame);
    }

    #[test]
    fn reflex_tickless_frames_take_a_number_only_where_every_frame_needs_one() {
        // Loading frames (no tick) between the frames of ticks: posted and
        // presented behind two ticks that have begun.
        let run = |every_frame: bool| {
            let mut frames = Submitting { active: true, every_frame, ..Default::default() };
            let mut ticks = vec![frames.begin_tick()];
            post(&mut frames, None);
            post(&mut frames, Some(ticks[0]));
            ticks.push(frames.begin_tick());
            post(&mut frames, None);
            post(&mut frames, Some(ticks[1]));
            ticks.push(frames.begin_tick());
            let mut presents = Vec::new();
            for _ in 0..4 {
                let begun = frames.begin_submission();
                let (number, ticked) = frames.take_frame();
                assert_eq!(number, begun, "the present is of the frame its item began");
                presents.push((number, ticked));
            }
            // Nothing posted, and a present with no origin event at all.
            frames.begin_submission();
            presents.push(frames.take_frame());
            presents.push(frames.take_frame());
            ticks.push(frames.begin_tick());
            (ticks, presents)
        };
        // NVAPI: none, at its place in the queue; the ticks' numbers have no
        // gap and the numbers that reach presents rise.
        assert_eq!(
            run(false),
            (vec![1, 2, 3, 4], vec![(0, false), (1, true), (0, false), (2, true), (0, false), (0, false)])
        );
        // Streamline: a number for each, from the one counter.
        assert_eq!(
            run(true),
            (vec![1, 3, 5, 8], vec![(2, false), (1, true), (4, false), (3, true), (6, false), (7, false)])
        );
    }

    #[test]
    fn reflex_tickless_presents_hide_no_ticks_latency_sample() {
        // The meter samples after every present: a loading frame's, then the
        // frame of a tick that had begun before the loading frame was posted.
        let mut frames = Submitting { active: true, ..Default::default() };
        let tick = frames.begin_tick();
        post(&mut frames, None);
        post(&mut frames, Some(tick));
        let (mut reports, mut last, mut sampled) = (Vec::new(), 0, Vec::new());
        for _ in 0..2 {
            frames.begin_submission();
            let (frame_id, _) = frames.take_frame();
            // The driver reports the frames it was given markers for.
            if frame_id != 0 {
                reports.push(FrameTiming { frame_id, gpu: [1_000, 2_000], ..Default::default() });
            }
            sampled.push(latency(&mut reports, &mut last).map_or(0, |stats| stats.frames));
        }
        assert_eq!((sampled, last), (vec![0, 1], tick), "new frames per sample, and the meter's last frame");
    }

    #[test]
    fn reflex_a_frame_without_a_number_presents_without_markers() {
        let state = State::new(Submitting { active: true, last: 9, ..Default::default() });
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        state.lock().begin_submission();
        start_submission(&state, &mark);
        let mut present = Presentation::begin(&state, &mark);
        present.submitted();
        assert_eq!(present.pin(), 0);
        assert_eq!(present.present(|| 5), 5);
        drop(present);
        assert!(events.borrow().is_empty(), "marked: {events:?}");
        let frames = state.lock();
        assert_eq!((frames.last, frames.users, frames.presenting), (9, 0, 0));
    }

    #[test]
    fn reflex_a_tick_is_numbered_behind_nvapis_sleep_and_before_streamlines() {
        for every_frame in [false, true] {
            let state = State::new(Submitting { active: true, every_frame, last: 20, ..Default::default() });
            let token = Token::tick(&state, |frame| {
                let frames = state.try_lock().expect("no frame lock across the driver's sleep");
                let at_sleep = if every_frame { 21 } else { 0 };
                assert_eq!((frame, frames.tick, frames.users), (at_sleep, at_sleep, 1));
                assert_eq!(frames.last, if every_frame { 21 } else { 20 });
            })
            .expect("the mode is on");
            assert_eq!(token.frame, 21);
            assert_eq!(state.lock().tick, 21);
            drop(token);
            assert_eq!(state.lock().users, 0);
        }
    }

    #[test]
    fn reflex_submission_starts_once_a_frame_at_its_first_work() {
        let state = State::new(Submitting {
            active: true,
            last: 32,
            posted: VecDeque::from([(31, true), (32, true)]),
            ..Default::default()
        });
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        start_submission(&state, &mark);
        assert!(events.borrow().is_empty(), "no frame has begun");
        assert_eq!(state.lock().begin_submission(), 31);
        assert!(events.borrow().is_empty(), "the origin event alone starts no submission");
        for _ in 0..3 {
            start_submission(&state, &mark);
        }
        assert_eq!(events.take(), [(31, Kind::SubmitStart)]);
        let mut present = Presentation::begin(&state, &mark);
        present.submitted();
        present.present(|| ());
        start_submission(&state, &mark);
        assert_eq!(events.take(), [(31, Kind::SubmitEnd), (31, Kind::PresentStart), (31, Kind::PresentEnd)]);
        // A frame whose only work is its last list: the start comes before
        // the end, also with the frame already taken for its present.
        assert_eq!(state.lock().begin_submission(), 32);
        let mut present = Presentation::begin(&state, &mark);
        present.submitted();
        assert_eq!(events.take(), [(32, Kind::SubmitStart), (32, Kind::SubmitEnd)]);
    }

    #[test]
    fn reflex_abandoned_presentation_clears_only_its_own_unstarted_id() {
        for every_frame in [false, true] {
            let state = State::new(Submitting { active: true, every_frame, ..Default::default() });
            let events = RefCell::new(Vec::new());
            let mark = |frame, kind| events.borrow_mut().push((frame, kind));

            // Tick 1 is posted and begun, sends no title list, begins its
            // presentation, then drops before copying (e.g. failed GetBuffer).
            let tick = state.lock().begin_tick();
            post(&mut state.lock(), Some(tick));
            assert_eq!(state.lock().begin_submission(), tick);
            let abandoned = Presentation::begin(&state, &mark);
            drop(abandoned);
            assert_eq!(state.lock().unstarted, 0);

            // A repeat with a nonzero token does not run submit_begin(): its
            // host copy must not emit a lone SubmitStart for tick 1.
            let mut repeat = Presentation::begin(&state, &mark);
            start_submission(&state, &mark);
            assert!(events.borrow().is_empty(), "abandoned start leaked into repeat (every_frame={every_frame}): {events:?}");
            repeat.submitted();
            if every_frame {
                assert_eq!(events.take(), [(2, Kind::SubmitEnd)]);
            } else {
                assert!(events.borrow().is_empty(), "tickless repeat marked: {events:?}");
            }
            drop(repeat);

            // Stale cleanup after a newer frame has already begun preserves
            // the newer frame's pending start ID.
            let first = state.lock().begin_tick();
            let second = state.lock().begin_tick();
            post(&mut state.lock(), Some(first));
            post(&mut state.lock(), Some(second));
            assert_eq!(state.lock().begin_submission(), first);
            let stale = Presentation::begin(&state, &mark);
            assert_eq!(state.lock().begin_submission(), second);
            drop(stale);
            assert_eq!(state.lock().unstarted, second);
            start_submission(&state, &mark);
            assert_eq!(events.take(), [(second, Kind::SubmitStart)]);
        }
    }

    #[test]
    fn reflex_frame_work_marks_preparation_before_execution_and_excludes_pacer() {
        let state = State::new(Submitting {
            active: true,
            last: 42,
            posted: VecDeque::from([(41, true), (42, true)]),
            ..Default::default()
        });
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));

        // Frame 41: no earlier title list; manual FG prep runs before display.
        assert_eq!(state.lock().begin_submission(), 41);
        let mut present = Presentation::begin(&state, &mark);
        let prep = FrameWork::Start(&present);
        prep.start();
        assert!(prep.into_finish().is_none(), "preparation does not end submission");
        assert_eq!(events.take(), [(41, Kind::SubmitStart)]);

        // Pacer list passes None and emits nothing.
        let pacer: Option<FrameWork<'_, '_>> = None;
        if let Some(work) = pacer.as_ref() {
            work.start();
        }
        assert!(events.borrow().is_empty());

        // Display list passes Finish: start is already spent, only SubmitEnd fires.
        let display = FrameWork::Finish(&mut present);
        display.start();
        display.into_finish().unwrap().submitted();
        assert_eq!(events.take(), [(41, Kind::SubmitEnd)]);

        // Frame 42: display list alone (no earlier work or prep) starts before
        // execution and ends after signal.
        assert_eq!(state.lock().begin_submission(), 42);
        let mut present = Presentation::begin(&state, &mark);
        let display = FrameWork::Finish(&mut present);
        display.start();
        assert_eq!(events.take(), [(42, Kind::SubmitStart)]);
        display.into_finish().unwrap().submitted();
        assert_eq!(events.take(), [(42, Kind::SubmitEnd)]);
    }

    #[test]
    fn reflex_competing_submitters_wait_for_in_flight_start_delivery() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        // Role 1: Presentation::start claims frame 1 and blocks in its marker
        // callback while start_submission competes; Role 2: reversed, and
        // Presentation::submitted must wait rather than emitting SubmitEnd early.
        for presentation_first in [true, false] {
            let state = State::new(Submitting {
                active: true,
                posted: VecDeque::from([(1, true)]),
                last: 1,
                ..Default::default()
            });
            assert_eq!(state.lock().begin_submission(), 1);
            let entered = (Mutex::new(false), Condvar::new());
            let release = (Mutex::new(false), Condvar::new());
            let second_done = AtomicBool::new(false);
            let log = Mutex::new(Vec::<&'static str>::new());
            let mark = |frame, kind| {
                assert_eq!(frame, 1);
                assert!(state.try_lock().is_ok(), "frame lock held across marker callback");
                match kind {
                    Kind::SubmitStart => {
                        *entered.0.lock().unwrap() = true;
                        entered.1.notify_all();
                        let mut ok = release.0.lock().unwrap();
                        while !*ok {
                            ok = release.1.wait(ok).unwrap();
                        }
                        assert!(
                            !second_done.load(Ordering::Acquire),
                            "competing submitter proceeded before SubmitStart delivered (presentation_first={presentation_first})"
                        );
                        log.lock().unwrap().push("start");
                    }
                    Kind::SubmitEnd => log.lock().unwrap().push("end"),
                    other => panic!("unexpected marker {other:?}"),
                }
            };
            let wait_entered = || {
                let mut g = entered.0.lock().unwrap();
                while !*g {
                    g = entered.1.wait(g).unwrap();
                }
            };
            let mut present = Presentation::begin(&state, &mark);
            std::thread::scope(|scope| {
                if presentation_first {
                    let second = scope.spawn(|| {
                        wait_entered();
                        start_submission(&state, &mark);
                        second_done.store(true, Ordering::Release);
                        log.lock().unwrap().push("second_exec");
                    });
                    let gate = scope.spawn(|| {
                        struct Release<'a>(&'a (Mutex<bool>, Condvar));
                        impl Drop for Release<'_> {
                            fn drop(&mut self) {
                                *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                                self.0.1.notify_all();
                            }
                        }
                        let _release = Release(&release);
                        wait_entered();
                        std::thread::sleep(Duration::from_millis(25));
                        assert!(!second_done.load(Ordering::Acquire), "second submitter bypassed in-flight start");
                    });
                    present.start();
                    log.lock().unwrap().push("first_exec");
                    second.join().unwrap();
                    gate.join().unwrap();
                    present.submitted();
                } else {
                    let first = scope.spawn(|| {
                        start_submission(&state, &mark);
                        log.lock().unwrap().push("first_exec");
                    });
                    let gate = scope.spawn(|| {
                        struct Release<'a>(&'a (Mutex<bool>, Condvar));
                        impl Drop for Release<'_> {
                            fn drop(&mut self) {
                                *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                                self.0.1.notify_all();
                            }
                        }
                        let _release = Release(&release);
                        wait_entered();
                        std::thread::sleep(Duration::from_millis(25));
                        assert!(!second_done.load(Ordering::Acquire), "presentation bypassed in-flight start");
                    });
                    wait_entered();
                    present.start();
                    second_done.store(true, Ordering::Release);
                    log.lock().unwrap().push("second_exec");
                    present.submitted();
                    first.join().unwrap();
                    gate.join().unwrap();
                }
            });
            drop(present);
            let locked = state.lock();
            assert_eq!((locked.presenting, locked.unstarted, locked.starting), (0, 0, 0));
            drop(locked);
            let events = log.into_inner().unwrap();
            assert_eq!(events.first().copied(), Some("start"), "SubmitStart must finish first: {events:?}");
            assert_eq!(events.iter().filter(|&&e| e == "start").count(), 1, "exactly one SubmitStart: {events:?}");
            assert_eq!(events.iter().filter(|&&e| e == "end").count(), 1, "exactly one SubmitEnd: {events:?}");
            let end_pos = events.iter().position(|&e| e == "end").unwrap();
            assert!(end_pos > 0 && events[..end_pos].contains(&"start"), "SubmitEnd preceded SubmitStart: {events:?}");
        }

        // Unwind safety: a panicking callback clears `starting` and wakes waiters.
        let state = State::new(Submitting { active: true, posted: VecDeque::from([(1, true)]), last: 1, ..Default::default() });
        assert_eq!(state.lock().begin_submission(), 1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            start_submission(&state, &|_, _| panic!("simulated callback panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(state.lock().starting, 0);
        start_submission(&state, &|_, _| panic!("already consumed start must not re-fire"));
    }

    #[test]
    fn reflex_waiting_submitter_does_not_steal_next_frames_start() {
        use std::time::{Duration, Instant};

        let wait_flag = |(lock, cv): &(Mutex<bool>, Condvar), what: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut flag = lock.lock().unwrap();
            while !*flag {
                let left = deadline.saturating_duration_since(Instant::now());
                assert!(!left.is_zero(), "timed out waiting for {what}");
                flag = cv.wait_timeout(flag, left).unwrap().0;
            }
        };

        // Run both outcomes for frame N+1 (2): kept for its own first work, or
        // abandoned before submitting any work.
        for abandon_next in [false, true] {
            let state = State::new(Submitting {
                active: true,
                posted: VecDeque::from([(1, true), (2, true)]),
                last: 2,
                ..Default::default()
            });
            assert_eq!(state.lock().begin_submission(), 1);

            let entered = (Mutex::new(false), Condvar::new());
            let release = (Mutex::new(false), Condvar::new());
            let events = Mutex::new(Vec::<(u64, Kind)>::new());

            let mark = |frame: u64, kind: Kind| {
                assert!(state.try_lock().is_ok(), "frame lock held across marker callback");
                if frame == 1 && kind == Kind::SubmitStart {
                    *entered.0.lock().unwrap() = true;
                    entered.1.notify_all();
                    wait_flag(&release, "release of frame 1 SubmitStart");
                }
                events.lock().unwrap().push((frame, kind));
            };

            let present_1 = Presentation::begin(&state, &mark);
            std::thread::scope(|scope| {
                struct Release<'a>(&'a (Mutex<bool>, Condvar));
                impl Drop for Release<'_> {
                    fn drop(&mut self) {
                        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                        self.0.1.notify_all();
                    }
                }

                // Old submitter from frame 1 enters while `starting == 1` and
                // `unstarted == 0`, then parks in `State::wait_start` before
                // origin 2 arrives.
                let waiter = scope.spawn(|| {
                    wait_flag(&entered, "frame 1 SubmitStart entry");
                    start_submission(&state, &mark);
                });

                let coordinator = scope.spawn(|| {
                    let _release = Release(&release);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while state.lock().waiters == 0 {
                        assert!(Instant::now() < deadline, "timed out waiting for old submitter to reach wait_start");
                        std::thread::yield_now();
                    }
                    // Install frame 2's origin while the waiter is confirmed
                    // parked in `wait_start`, so it wakes with `unstarted == 2`.
                    assert_eq!(state.lock().begin_submission(), 2);
                });

                present_1.start();
                waiter.join().unwrap();
                coordinator.join().unwrap();
            });
            drop(present_1);

            // Frame 1's waiting submitter must NOT have stolen frame 2's start.
            assert_eq!(
                *events.lock().unwrap(),
                [(1, Kind::SubmitStart)],
                "old waiter stole frame 2 start (abandon_next={abandon_next})"
            );
            assert_eq!(state.lock().unstarted, 2);

            if abandon_next {
                let abandoned = Presentation::begin(&state, &mark);
                drop(abandoned);
                assert_eq!(state.lock().unstarted, 0);
                start_submission(&state, &mark);
                assert_eq!(
                    *events.lock().unwrap(),
                    [(1, Kind::SubmitStart)],
                    "abandoned frame 2 must stay unmarked"
                );
            } else {
                let mut present_2 = Presentation::begin(&state, &mark);
                start_submission(&state, &mark);
                present_2.submitted();
                drop(present_2);
                assert_eq!(
                    *events.lock().unwrap(),
                    [(1, Kind::SubmitStart), (2, Kind::SubmitStart), (2, Kind::SubmitEnd)],
                    "frame 2 must keep its start for its own first work"
                );
            }
            let locked = state.lock();
            assert_eq!((locked.presenting, locked.unstarted, locked.starting), (0, 0, 0));
        }

        // A submitter that enters AFTER origin 2 (observing `unstarted == 2`
        // while `starting == 1`) waits for frame 1's delivery and then claims 2.
        let state = State::new(Submitting {
            active: true,
            posted: VecDeque::from([(1, true), (2, true)]),
            last: 2,
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 1);
        let entered = (Mutex::new(false), Condvar::new());
        let release = (Mutex::new(false), Condvar::new());
        let events = Mutex::new(Vec::<(u64, Kind)>::new());
        let mark = |frame: u64, kind: Kind| {
            if frame == 1 && kind == Kind::SubmitStart {
                *entered.0.lock().unwrap() = true;
                entered.1.notify_all();
                wait_flag(&release, "release of frame 1 SubmitStart (frame 2 waiter)");
            }
            events.lock().unwrap().push((frame, kind));
        };
        let present_1 = Presentation::begin(&state, &mark);
        std::thread::scope(|scope| {
            let next_submitter = scope.spawn(|| {
                wait_flag(&entered, "frame 1 SubmitStart entry");
                assert_eq!(state.lock().begin_submission(), 2);
                std::thread::scope(|inner| {
                    let releaser = inner.spawn(|| {
                        struct Release<'a>(&'a (Mutex<bool>, Condvar));
                        impl Drop for Release<'_> {
                            fn drop(&mut self) {
                                *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                                self.0.1.notify_all();
                            }
                        }
                        let _release = Release(&release);
                        let deadline = Instant::now() + Duration::from_secs(2);
                        while state.lock().waiters == 0 {
                            assert!(Instant::now() < deadline, "timed out waiting for frame 2 submitter to reach wait_start");
                            std::thread::yield_now();
                        }
                    });
                    start_submission(&state, &mark);
                    releaser.join().unwrap();
                });
            });
            present_1.start();
            next_submitter.join().unwrap();
        });
        drop(present_1);
        assert_eq!(*events.lock().unwrap(), [(1, Kind::SubmitStart), (2, Kind::SubmitStart)]);
        let locked = state.lock();
        assert_eq!((locked.presenting, locked.unstarted, locked.starting, locked.waiters), (0, 0, 0, 0));
    }

    #[test]
    fn reflex_reset_with_parked_waiters_wakes_all_cleanly() {
        use std::time::{Duration, Instant};

        const WAITERS: usize = 4;
        let state = State::new(Submitting {
            active: true,
            posted: VecDeque::from([(1, true)]),
            last: 1,
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 1);
        let entered = (Mutex::new(false), Condvar::new());
        let release = (Mutex::new(false), Condvar::new());
        let wait_flag = |(lock, cv): &(Mutex<bool>, Condvar), what: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut flag = lock.lock().unwrap();
            while !*flag {
                let left = deadline.saturating_duration_since(Instant::now());
                assert!(!left.is_zero(), "timed out waiting for {what}");
                flag = cv.wait_timeout(flag, left).unwrap().0;
            }
        };
        let mark = |frame: u64, kind: Kind| {
            if frame == 1 && kind == Kind::SubmitStart {
                *entered.0.lock().unwrap() = true;
                entered.1.notify_all();
                wait_flag(&release, "release after reset");
            }
        };
        std::thread::scope(|scope| {
            struct Release<'a>(&'a (Mutex<bool>, Condvar));
            impl Drop for Release<'_> {
                fn drop(&mut self) {
                    *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                    self.0.1.notify_all();
                }
            }
            let waiters: Vec<_> = (0..WAITERS)
                .map(|_| {
                    scope.spawn(|| {
                        wait_flag(&entered, "start entry");
                        start_submission(&state, &mark);
                    })
                })
                .collect();
            let resetter = scope.spawn(|| {
                let _release = Release(&release);
                let deadline = Instant::now() + Duration::from_secs(2);
                while state.lock().waiters < WAITERS {
                    assert!(Instant::now() < deadline, "timed out waiting for all waiters to park");
                    std::thread::yield_now();
                }
                assert_eq!(state.reset(), Some(1));
            });
            start_submission(&state, &mark);
            resetter.join().unwrap();
            for waiter in waiters {
                waiter.join().unwrap();
            }
        });
        let locked = state.lock();
        assert_eq!((locked.presenting, locked.unstarted, locked.starting, locked.waiters), (0, 0, 0, 0));
    }

    #[test]
    fn reflex_a_skipped_frame_and_a_mode_reset_leave_no_start_behind() {
        let state = State::new(Submitting {
            active: true,
            last: 53,
            posted: VecDeque::from([(51, true), (52, true), (53, true)]),
            ..Default::default()
        });
        let events = RefCell::new(Vec::new());
        let mark = |frame, kind| events.borrow_mut().push((frame, kind));
        // Frame 51 sends nothing before the next begins.
        state.lock().begin_submission();
        state.lock().begin_submission();
        start_submission(&state, &mark);
        assert_eq!(events.take(), [(52, Kind::SubmitStart)]);
        // The mode changes while frame 53 waits for its first work.
        state.lock().begin_submission();
        assert_eq!(state.reset(), Some(53));
        start_submission(&state, &mark);
        assert!(events.borrow().is_empty(), "a start of the mode before: {events:?}");
        // The next tick's frame starts as any.
        {
            let mut frames = state.lock();
            frames.active = true;
            let tick = frames.begin_tick();
            frames.posted.push_back((tick, true));
            assert_eq!(frames.begin_submission(), 54);
        }
        start_submission(&state, &mark);
        assert_eq!(events.take(), [(54, Kind::SubmitStart)]);
    }

    #[test]
    fn reflex_sleep_defaults_on_and_honors_disable_values() {
        assert!(parse_sleep_enabled(None));
        assert!(parse_sleep_enabled(Some("")));
        assert!(parse_sleep_enabled(Some("1")));
        assert!(parse_sleep_enabled(Some("true")));
        assert!(!parse_sleep_enabled(Some("0")));
        assert!(!parse_sleep_enabled(Some("off")));
        assert!(!parse_sleep_enabled(Some("FALSE")));
        assert!(!parse_sleep_enabled(Some(" no ")));
    }
}
