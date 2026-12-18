//! Two opt-in vehicle controls for mouse and keyboard, build 1.0.2.1 only
//! (RVAs from the preferred base `0x140000000`; the image's BLAKE3 hash is
//! checked, and the bytes of the one call hooked). Both are off by default:
//! the title then behaves as before.
//!
//! - Keyboard driving (`controls.ini` `keyboard_driving = 1`, or
//!   `LARP_KEYBOARD_DRIVING=1`): in the driver's seat of a car, boat or bike
//!   (not an aircraft), the move up / down keys (W / S) are the right / left
//!   triggers (gas / brake), Shift / Ctrl lean (left stick up / down), and
//!   the mouse's left / right buttons are the right / left shoulders.
//!   `gameinput::mouse` applies it; [`seat`] tells it where the player sits.
//! - Pilot-seat flight keys (`flight_*` / `flight_gear` in `controls.ini`,
//!   bound by the Classic PC controls profile, unbound by default): in the
//!   pilot's seat of a plane or helicopter the keys send the game's aircraft
//!   pad inputs (WASD / numpad pitch and roll, Q / E / numpad yaw, ...);
//!   [`seat`]'s `AircraftPilot` turns them on.
//! - No vehicle camera auto-center (`controls.ini` `vehicle_auto_center = 0`,
//!   or `LARP_VEHICLE_AUTO_CENTER=0`): the call to the follow camera's
//!   auto-center update is hooked; while the player is in a vehicle the
//!   camera is held where the player left it, its springs at rest.
//!
//! Ported (reduced) from Darner (`crates/darner-hle/src/mousehook.rs`,
//! GPL-3.0, TrustNo1; the same upstream as `crate::mousehook`): the seat read from the
//! title's entity / component state, and the auto-center bypass.

use std::cell::RefCell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse::{self, AutoCenterMode};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;

/// The follow camera's call to its auto-center update
/// (`0x1407c5ee1: call 0x140b69900`).
const AUTO_CENTER_CALL_SITE: usize = 0x007c_5ee1;
const AUTO_CENTER_UPDATE: usize = 0x00b6_9900;
/// `camInterface` camera director globals (`0x145715680`, `0x144e747b0`, `0x1450ea1c0`):
/// - `CAM_GAMEPLAY_DIRECTOR` (`0x099f_ece8`): `camGameplayDirector` (`0x3e9ed27f`)
/// - `CAM_CINEMATIC_DIRECTOR` (`0x098c_1470`): `camCinematicDirector` (`0xd9b9a56e`)
/// - `CAM_CINEMATIC_ALT_DIRECTOR` (`0x098c_1478`): secondary cinematic director (`0xfe7349f3`)
/// - `CAM_DOMINANT_DIRECTOR` (`0x098c_14e8`): `camInterface::ms_DominantRenderedDirector`
const CAM_GAMEPLAY_DIRECTOR: usize = 0x099f_ece8;
const CAM_CINEMATIC_DIRECTOR: usize = 0x098c_1470;
const CAM_CINEMATIC_ALT_DIRECTOR: usize = 0x098c_1478;
const CAM_DOMINANT_DIRECTOR: usize = 0x098c_14e8;
/// `camBaseDirector::m_RenderState` (`0=rendering, 1=in, 2=out, 3=not rendering`; `0x1401a1f1c`, `0x1420096c3`).
const CAM_DIR_RENDER_STATE_OFF: u64 = 0x258;
const CAM_DIR_PAUSED_OFF: u64 = 0x25e;
/// In `auto` mode, hold the vehicle camera free for 1.5 s after mouse motion,
/// then let the title smoothly auto-center behind the vehicle.
const AUTO_CENTER_IDLE_DELAY_US: u64 = 1_500_000;

const ENTITY_TYPE_VEHICLE: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const INVALID_HANDLE_IDX: u32 = 0x0001_ffff;
/// The vehicle's model info (`[veh + 0x20]`): `(u8 [+0x99] & 7) == 5` is a
/// vehicle's; `u64 [+0x60]` its 64-bit model key (`MurmurHash3_x64_128`, seed 0,
/// low 64 bits; verified at `0x140083493`, `0x140512e2e`, `0x140c5166f`);
/// `u32 [+0x1dc]` its type (`0=car, 1=plane, 2=quad, 5=heli,
/// 6=blimp, 7=bike, 8=bicycle, 9..=11=boat, 12..=13=train`).
const MODEL_TYPE_MASK: u8 = 0x07;
const MODEL_TYPE_VEHICLE: u8 = 5;
const MODEL_KEY_OFF: u64 = 0x60;
/// `MurmurHash3_x64_128(seed = 0)` low 64 bits of `"wheelchair"`.
const MODEL_KEY_WHEELCHAIR: u64 = 0x7f65_8022_2551_992e;
const VEH_MODEL_TYPE_OFF: u64 = 0x1dc;
const VEH_TYPE_AIRCRAFT_MASK: u32 = 0x62;
const VEH_TYPE_BOAT_MASK: u32 = 0x0e00;
/// The vehicles' ECS component table (`0x144db6340`): stride (`u32`), map (`*u16`), pools.
const VEH_COMP_STRIDE: usize = 0x0abb_dfe4;
const VEH_COMP_MAP: usize = 0x0abb_dff0;
const VEH_COMP_POOLS: usize = 0x0abb_e000;
const VEH_COMP_TAGS: usize = 0x0d;
const VEH_TAG_BITSET_OFF: u64 = 0x680;
/// Vehicle metadata tag registry (`0x1401a2a90`) and `joaat("wheelchair")` (`0x144efb349`).
const VEH_TAG_REGISTRY: usize = 0x0856_6280;
const TAG_WHEELCHAIR_HASH: u32 = 0xb9c8_d333;
/// The peds' component table: stride (u32), map (*u16), pools.
const PED_COMP_STRIDE: usize = 0x0abb_eecc;
const PED_COMP_MAP: usize = 0x0abb_eed8;
const PED_COMP_POOLS: usize = 0x0abb_eee8;
const PED_COMP_VEH_ALT: usize = 0x46;
const PED_COMP_VEHICLE: usize = 0x47;
const PED_COMP_WEAPON: usize = 0x4b;
const PED_WEAPON_HASH_OFF: u64 = 0x1714;
const WEAPON_UNARMED_HASH: u32 = 0xa271_9263;
const PED_IN_VEHICLE_BIT: u32 = 0x20;
/// The ped pool, and the entity pools' ped entry.
const PED_POOL: usize = 0x0abb_6918;
const ENTITY_POOL_PED: usize = 0x0abb_e7d8;
/// The per-entity-type component registry; `+0x77` the seat component's slot.
const GLOBAL_COMP_REGISTRY: usize = 0x0abb_f3b0;
const GLOBAL_COMP_REG_STRIDE: usize = 0x238;
const VEH_SEAT_COMP_SLOT_OFF: usize = 0x77;

/// The image, once it is known to be build 1.0.2.1 and a feature is on (0: off).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AC_AFTER: AtomicUsize = AtomicUsize::new(0);
static AC_HOOKED: AtomicBool = AtomicBool::new(false);
/// What `controls.ini` / the menu ask for now (live).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The image is build 1.0.2.1 and its base is known: the seat can be read.
static BUILD_OK: AtomicBool = AtomicBool::new(false);
static AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
static LAST_MOUSE_MOVE_US: AtomicU64 = AtomicU64::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

/// Records live mouse motion for `vehicle_auto_center = auto` (1.5 s hold).
pub fn note_mouse_motion() {
    if AC_HOOKED.load(Ordering::Relaxed)
        && AUTO_CENTER_MODE.load(Ordering::Relaxed) == AutoCenterMode::Auto as u8
    {
        LAST_MOUSE_MOVE_US.store(now_us(), Ordering::Relaxed);
    }
}

/// Whether the vehicle camera auto-center call hook is installed (`F8` cycling available).
pub fn auto_center_hook_active() -> bool {
    AC_HOOKED.load(Ordering::Relaxed)
}

fn should_bypass_auto_center_at(mode: AutoCenterMode, last_move_us: u64, now: u64) -> bool {
    match mode {
        AutoCenterMode::Off => true,
        AutoCenterMode::On => false,
        AutoCenterMode::Auto => {
            last_move_us != 0 && now.saturating_sub(last_move_us) < AUTO_CENTER_IDLE_DELAY_US
        }
    }
}

fn should_bypass_auto_center() -> bool {
    let mode = AutoCenterMode::from_u8(AUTO_CENTER_MODE.load(Ordering::Relaxed));
    should_bypass_auto_center_at(mode, LAST_MOUSE_MOVE_US.load(Ordering::Relaxed), now_us())
}

/// Updates the live vehicle camera auto-center mode (used by `F10 -> Controls`).
pub fn set_auto_center_mode(mode: AutoCenterMode) {
    AUTO_CENTER_MODE.store(mode as u8, Ordering::Release);
}

/// Cycles vehicle camera auto-center mode live (`F8`: `auto -> off -> on -> auto`).
pub fn cycle_auto_center() -> AutoCenterMode {
    let mut cur = AUTO_CENTER_MODE.load(Ordering::Acquire);
    let next = loop {
        let next_mode = match AutoCenterMode::from_u8(cur) {
            AutoCenterMode::Auto => AutoCenterMode::Off,
            AutoCenterMode::Off => AutoCenterMode::On,
            AutoCenterMode::On => AutoCenterMode::Auto,
        };
        match AUTO_CENTER_MODE.compare_exchange_weak(
            cur,
            next_mode as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break next_mode,
            Err(observed) => cur = observed,
        }
    };
    tracing::info!(
        mode = next.as_str(),
        "vehicle controls: camera auto-center cycled (F8)"
    );
    next
}

thread_local! {
    /// Auto-center updates under way on this thread, bypassed:
    /// `(real_ret, auto_center, heading, pitch)`.
    static AC_CALLS: RefCell<Vec<(u64, u64, f32, f32)>> = const { RefCell::new(Vec::new()) };
}

/// Where the local player sits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seat {
    #[default]
    None,
    Driver,
    BoatDriver,
    AircraftPilot,
    Passenger,
    /// Seated in a wheelchair, which uses on-foot `LT / RT` aiming and shooting
    /// rather than vehicle `LB / RB` (`0x140b26196`, `0x14204503c`).
    Wheelchair,
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn ptr_ok_u16(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 1) == 0
}

/// Keyboard driving is on (and the build known).
pub fn keyboard_driving() -> bool {
    BUILD_OK.load(Ordering::Acquire) && KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Turns keyboard driving on or off live (`F10 -> Controls`); it works once the build is known.
pub fn set_keyboard_driving(on: bool) {
    KEYBOARD_DRIVING.store(on, Ordering::Relaxed);
}

/// Turns on what `controls.ini` / the environment ask for, if the image is
/// build 1.0.2.1 (`blake3_hex`).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let driving = mouse::keyboard_driving_wanted();
    let ac_mode = mouse::vehicle_auto_center_mode();
    let hook_auto_center = ac_mode != AutoCenterMode::On || crate::mousehook::active();
    let weapon_read = mouse::weapon_read_wanted();
    let flight_keys = mouse::flight_keys_wanted();
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        if driving || hook_auto_center || weapon_read || flight_keys {
            tracing::warn!(
                "vehicle controls: not for this build, keyboard driving and the auto-center switch stay off"
            );
        }
        return;
    }
    // (Always for this build, so that keyboard driving can be turned on from the menu while
    // playing: the seat is read only where a feature that needs it is on.)
    BASE.store(base, Ordering::Release);
    BUILD_OK.store(true, Ordering::Release);
    AUTO_CENTER_MODE.store(ac_mode as u8, Ordering::Release);
    if driving {
        tracing::info!(
            "vehicle controls: keyboard driving on (W / S are gas / brake at the wheel)"
        );
    }
    if hook_auto_center {
        // SAFETY: the caller's promise.
        unsafe { install_auto_center(base, ac_mode) };
    }
}

/// # Safety
/// As [`install`].
unsafe fn install_auto_center(base: usize, mode: AutoCenterMode) {
    let stub = match callhook::after_stub(ac_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "vehicle controls: auto-center not hooked (after_stub failed)");
            return;
        }
    };
    AC_AFTER.store(stub, Ordering::Relaxed);
    // SAFETY: the caller's promise; `redirect_call` checks the 5 bytes are
    // that call before it writes anything.
    match unsafe {
        callhook::redirect_call(
            base + AUTO_CENTER_CALL_SITE,
            base + AUTO_CENTER_UPDATE,
            ac_entered,
        )
    } {
        Ok(()) => {
            AC_HOOKED.store(true, Ordering::Release);
            tracing::info!(
                mode = mode.as_str(),
                "vehicle controls: camera auto-center hook installed (F8 cycles auto/off/on)"
            );
        }
        Err(e) => {
            tracing::warn!(error = %e, "vehicle controls: auto-center call not hooked, the title's auto-center stays")
        }
    }
}

/// Before the auto-center update `(rcx = auto_center, dl = flag)`: when it is
/// to be bypassed, the heading / pitch it follows now are kept and its
/// return taken, so [`ac_returned`] can put them back.
unsafe extern "C" fn ac_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let Ok(Some((h, p))) = std::panic::catch_unwind(|| auto_center_state(regs.rcx, regs.rdx))
    else {
        return;
    };
    AC_CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rcx, h, p)));
    regs.ret = AC_AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn ac_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, ac, h, p)) = AC_CALLS.with(|c| c.borrow_mut().pop()) else {
        crate::hook_return_lost("the vehicle camera auto-center hook (vehicle)");
    };
    // SAFETY: the after stub's return-address slot on the stack.
    unsafe { *slot = ret };
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `ac` was checked in `auto_center_state` for this call.
        unsafe { hold(ac, h, p) };
    });
}

/// The heading / pitch the auto-center at `ac` follows, when its update is
/// to be bypassed (flag 0, the player in a vehicle).
fn auto_center_state(ac: u64, flag: u64) -> Option<(f32, f32)> {
    if !should_bypass_auto_center() || (flag & 0xff) != 0 || !ptr_ok(ac) || seat() == Seat::None {
        return None;
    }
    // SAFETY: `ac + 0xd8` / `ac + 0xe0` hold pointers to the current heading
    // and pitch (the auto-center's layout in 1.0.2.1), each checked.
    let (h, p) = unsafe {
        let h_ptr = ((ac + 0xd8) as *const u64).read_unaligned();
        let p_ptr = ((ac + 0xe0) as *const u64).read_unaligned();
        if !ptr_ok(h_ptr) || !ptr_ok(p_ptr) {
            return None;
        }
        (
            (h_ptr as *const f32).read_unaligned(),
            (p_ptr as *const f32).read_unaligned(),
        )
    };
    (h.is_finite() && p.is_finite()).then_some((h, p))
}

/// A damped spring (0x1c bytes) at rest at `val`.
///
/// # Safety
/// `spring` is one.
unsafe fn reset_spring(spring: *mut u8, val: f32) {
    // SAFETY: the caller's.
    unsafe {
        spring.cast::<f32>().write_unaligned(val);
        spring.add(0x04).cast::<f32>().write_unaligned(0.0);
        spring.add(0x10).cast::<f32>().write_unaligned(val);
        spring.add(0x18).cast::<f32>().write_unaligned(1.0);
    }
}

/// The auto-center's outputs held at `(h, p)`, its springs at rest.
///
/// # Safety
/// `ac` is the live auto-center whose update just returned.
unsafe fn hold(ac: u64, h: f32, p: f32) {
    let out = [h, p, 0.0f32, 0.0f32];
    // SAFETY: the caller's; the output pointer is checked before use.
    unsafe {
        let out_ptr = ((ac + 0xe8) as *const u64).read_unaligned();
        if ptr_ok(out_ptr) {
            (out_ptr as *mut [f32; 4]).write_unaligned(out);
        }
        let a = ac as *mut u8;
        a.add(0xf0).cast::<[f32; 4]>().write_unaligned(out);
        reset_spring(a.add(0x48), 0.0);
        reset_spring(a.add(0x64), 0.0);
        reset_spring(a.add(0x80), h);
        reset_spring(a.add(0x9c), p);
        a.add(0x178).cast::<f32>().write_unaligned(0.0);
    }
}

/// The title is in play: no front end, pause or map, and a local player.
fn in_play(base: usize) -> bool {
    if crate::mapmouse::is_map_active() {
        return false;
    }
    // SAFETY: `.data` globals of the 1.0.2.1 image.
    unsafe {
        *((base + UI_FRONTEND_ACTIVE) as *const u8) == 0
            && *((base + USER_PAUSE) as *const u8) == 0
            && *((base + MENU_PAUSE) as *const u8) == 0
            && *((base + SYS_PAUSE) as *const u8) == 0
            && ((base + LOCAL_PLAYER) as *const u64).read_unaligned() != 0
    }
}

/// Lets [`seat`], [`playing`] and [`is_cinematic_camera_active`] read the
/// image at `base` for a reader that is not one of this module's options
/// (`crate::fov`).
///
/// # Safety
/// `base` is the mapped build 1.0.2.1 image.
pub unsafe fn know_image(base: usize) {
    BASE.store(base, Ordering::Release);
}

/// The title is in play: no front end, pause or map.
pub fn playing() -> bool {
    let base = BASE.load(Ordering::Acquire);
    base != 0 && in_play(base)
}

/// Where the local player sits: none on foot, out of play, or when neither
/// feature nor another reader ([`know_image`]) is on.
pub fn seat() -> Seat {
    static LAST: AtomicU8 = AtomicU8::new(0);
    let base = BASE.load(Ordering::Acquire);
    let reason;
    let mut ped_handle = 0u32;
    let mut vehicle_handle = 0u32;
    let mut veh_type = None;
    let seat = if base == 0 {
        reason = "hook_not_installed";
        Seat::None
    } else if !in_play(base) {
        reason = "not_in_play";
        Seat::None
    } else {
        // SAFETY: the 1.0.2.1 image's local player, then its entity state,
        // each pointer checked before it is read through.
        unsafe {
            let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
            if !ptr_ok(player) {
                reason = "invalid_local_player";
                Seat::None
            } else {
                ped_handle = ((player + 0x9c) as *const u32).read_unaligned();
                match vehicle_ped_is_in(base, player, ped_handle) {
                    None => {
                        reason = "no_vehicle_component_or_invalid_ped_handle";
                        Seat::None
                    }
                    Some(veh) => {
                        vehicle_handle = ((veh + 0x9c) as *const u32).read_unaligned();
                        veh_type = vehicle_model_type(veh);
                        let (r, s) = classify_vehicle_seat(base, veh, player);
                        reason = r;
                        s
                    }
                }
            }
        }
    };
    let code = seat as u8;
    if LAST.swap(code, Ordering::Relaxed) != code {
        // Info, not debug: a release build caps play.log at info however
        // LARP_LOG is set, and the input reports that need this line (seat
        // changes between driver and passenger, #5931/#1262) can only read
        // it from a stock zip-logs. It fires only on change, so volume is a
        // handful of lines per session.
        tracing::info!(
            ?seat,
            ?veh_type,
            reason,
            ped_handle = %format!("{ped_handle:#010x}"),
            vehicle_handle = %format!("{vehicle_handle:#010x}"),
            "vehicle controls: seat changed"
        );
    }
    seat
}

unsafe fn director_rendering(dir: u64, dominant: u64) -> bool {
    if !ptr_ok(dir) {
        return false;
    }
    if dir == dominant {
        return true;
    }
    // SAFETY: `dir` is a pointer-checked `camBaseDirector*` from `.data`; `+0x258` is
    // `m_RenderState` (`< 3` = rendering / blending) and `+0x25e` is `m_Paused` (`0x1420096c3`).
    unsafe {
        let render_state = ((dir + CAM_DIR_RENDER_STATE_OFF) as *const u32).read_unaligned();
        let paused = ((dir + CAM_DIR_PAUSED_OFF) as *const u8).read();
        paused == 0 && render_state < 3
    }
}

unsafe fn cinematic_camera_active_in(base: usize) -> (bool, &'static str) {
    // SAFETY: caller guarantees `base` points to the validated v1.0.2.1 image
    // (or a test arena covering all director pointer slots).
    unsafe {
        let dominant = ((base + CAM_DOMINANT_DIRECTOR) as *const u64).read_unaligned();
        let gameplay = ((base + CAM_GAMEPLAY_DIRECTOR) as *const u64).read_unaligned();
        let cin_a = ((base + CAM_CINEMATIC_DIRECTOR) as *const u64).read_unaligned();
        let cin_b = ((base + CAM_CINEMATIC_ALT_DIRECTOR) as *const u64).read_unaligned();
        if director_rendering(cin_a, dominant) {
            (true, "cinematic_1470")
        } else if director_rendering(cin_b, dominant) {
            (true, "cinematic_1478")
        } else if ptr_ok(dominant) && ptr_ok(gameplay) && dominant != gameplay {
            (true, "non_gameplay")
        } else {
            (false, "gameplay")
        }
    }
}

/// Returns `true` when the title's Cinematic Camera (or another non-gameplay camera
/// director) is rendering (`0x144e747b0`, `0x1420096c3`, `0x14123ede3`).
pub fn is_cinematic_camera_active() -> bool {
    static LAST: AtomicBool = AtomicBool::new(false);
    let base = BASE.load(Ordering::Acquire);
    let (active, director) = if base == 0 || !in_play(base) {
        (false, "inactive")
    } else {
        // SAFETY: `BASE` is set only for build 1.0.2.1; all director globals lie in `.data`.
        unsafe { cinematic_camera_active_in(base) }
    };
    if LAST.swap(active, Ordering::Relaxed) != active {
        // Info for the same reason as the seat line above: the change-only
        // camera state is what #5931-class input reports need from a
        // release zip-logs, and it fires once per toggle, not per frame.
        tracing::info!(cinematic = active, director, "vehicle controls: cinematic camera changed");
    }
    active
}

/// # Safety
/// `map` and `pools` may be any values.
unsafe fn ecs_slot_ptr_with_size(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<(u64, u64)> {
    if ent_idx == INVALID_HANDLE_IDX as usize
        || !(1..=512).contains(&stride)
        || comp_id >= stride
        || !ptr_ok_u16(map)
        || !ptr_ok(pools)
    {
        return None;
    }
    // SAFETY: pointer-shaped tables, the component below the stride.
    unsafe {
        let slot = (map as *const u16)
            .add(ent_idx * stride + comp_id)
            .read_unaligned();
        if slot == 0xffff {
            return None;
        }
        let pool_base = ((pools + (comp_id * 16) as u64) as *const u64).read_unaligned();
        let elem_size = ((pools + (comp_id * 16 + 8) as u64) as *const u64).read_unaligned();
        if !ptr_ok(pool_base) || !(1..=0x4_0000).contains(&elem_size) {
            return None;
        }
        let comp = pool_base.checked_add(u64::from(slot).checked_mul(elem_size)?)?;
        ptr_ok(comp).then_some((comp, elem_size))
    }
}

/// # Safety
/// `map` and `pools` may be any values.
unsafe fn ecs_slot_ptr(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<u64> {
    // SAFETY: forwarded to `ecs_slot_ptr_with_size`.
    unsafe { ecs_slot_ptr_with_size(ent_idx, stride, map, pools, comp_id).map(|(ptr, _)| ptr) }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_comp_with_size(base: usize, ped_handle: u32, comp_id: usize) -> Option<(u64, u64)> {
    if (ped_handle & 0x003e_0000) != 0x0006_0000 {
        return None;
    }
    // SAFETY: `.data` globals of the image.
    unsafe {
        let stride = ((base + PED_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + PED_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + PED_COMP_POOLS) as *const u64).read_unaligned();
        ecs_slot_ptr_with_size(
            (ped_handle & INVALID_HANDLE_IDX) as usize,
            stride,
            map,
            pools,
            comp_id,
        )
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_comp(base: usize, ped_handle: u32, comp_id: usize) -> Option<u64> {
    // SAFETY: forwarded to `ped_comp_with_size`.
    unsafe { ped_comp_with_size(base, ped_handle, comp_id).map(|(ptr, _)| ptr) }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_from_pool_ref(base: usize, ped_ref: u32) -> Option<u64> {
    let idx = ped_ref & INVALID_HANDLE_IDX;
    if idx == INVALID_HANDLE_IDX {
        return None;
    }
    // SAFETY: the ped pool (a `.data` global), its fields pointer-checked.
    unsafe {
        let mut pool = ((base + PED_POOL) as *const u64).read_unaligned();
        if !ptr_ok(pool) {
            pool = ((base + ENTITY_POOL_PED) as *const u64).read_unaligned();
        }
        if !ptr_ok(pool) {
            return None;
        }
        let storage = (pool as *const u64).read_unaligned();
        let elem_size = u64::from(((pool + 0x08) as *const u32).read_unaligned());
        let flags_ptr = ((pool + 0x28) as *const u64).read_unaligned();
        let occ_mask = ((pool + 0x30) as *const u32).read_unaligned();
        if !ptr_ok(storage)
            || !ptr_ok(flags_ptr)
            || occ_mask == 0
            || !(1..=0x4_0000).contains(&elem_size)
        {
            return None;
        }
        let flag = ((flags_ptr + u64::from(idx) * 4) as *const u32).read_unaligned();
        if (flag & occ_mask) != occ_mask || (flag & 0x07fe_0000) != (ped_ref & 0xfffe_0000) {
            return None;
        }
        let ped = storage.checked_add(u64::from(idx).checked_mul(elem_size)?)?;
        (ptr_ok(ped) && ((ped + 0x30) as *const u8).read() == ENTITY_TYPE_PED).then_some(ped)
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image; `player` a checked pointer.
unsafe fn vehicle_ped_is_in(base: usize, player: u64, ped_handle: u32) -> Option<u64> {
    // SAFETY: the player checked a ped, then its vehicle components.
    unsafe {
        if ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEHICLE) {
            let flags = ((comp + 0x10) as *const u32).read_unaligned();
            let veh = ((comp + 0x898) as *const u64).read_unaligned();
            if flags & PED_IN_VEHICLE_BIT != 0
                && ptr_ok(veh)
                && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE
            {
                return Some(veh);
            }
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEH_ALT)
            && ((comp + 0xdb2) as *const u8).read() & 1 != 0
        {
            let veh = ((comp + 0xda0) as *const u64).read_unaligned();
            if ptr_ok(veh) && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE {
                return Some(veh);
            }
        }
        None
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn veh_seat_comp(base: usize, veh_handle: u32) -> Option<u64> {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return None;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    let type_idx = ((veh_handle >> 17) & 0x1f) as usize;
    // SAFETY: the registry, in the image's `.data` (32 entries).
    unsafe {
        let reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
        let stride = ((reg + 0x14) as *const u32).read_unaligned() as usize;
        let comp_slot = ((reg + VEH_SEAT_COMP_SLOT_OFF) as *const u8).read() as usize;
        if comp_slot == 0xff {
            return None;
        }
        let map = ((reg + 0x20) as *const u64).read_unaligned();
        let pools = ((reg + 0x30) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_slot)
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image; `veh` a checked vehicle.
unsafe fn is_driver_of(base: usize, veh: u64, player: u64) -> bool {
    // SAFETY: the vehicle's seat manager (`seat_comp + 0x40`) and its driver's ped.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        let Some(seat_comp) = veh_seat_comp(base, veh_handle) else {
            return false;
        };
        let seat_mgr = seat_comp + 0x40;
        let driver_seat = (seat_mgr as *const u8).read() as usize;
        if driver_seat > 0x0f {
            return false;
        }
        let ped_ref = ((seat_mgr + 0x44 + (driver_seat * 4) as u64) as *const u32).read_unaligned();
        ped_from_pool_ref(base, ped_ref) == Some(player)
    }
}

fn classify_driver_seat(veh_type: Option<u32>) -> Seat {
    match veh_type {
        Some(t) if t <= 31 && (VEH_TYPE_AIRCRAFT_MASK >> t) & 1 != 0 => Seat::AircraftPilot,
        Some(t) if t <= 31 && (VEH_TYPE_BOAT_MASK >> t) & 1 != 0 => Seat::BoatDriver,
        _ => Seat::Driver,
    }
}

/// # Safety
/// `veh` may be any value.
unsafe fn vehicle_model_info(veh: u64) -> Option<u64> {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return None;
    }
    // SAFETY: the vehicle's model info, pointer-checked.
    unsafe {
        let model_info = ((veh + 0x20) as *const u64).read_unaligned();
        (ptr_ok(model_info)
            && ((model_info + 0x99) as *const u8).read() & MODEL_TYPE_MASK == MODEL_TYPE_VEHICLE)
            .then_some(model_info)
    }
}

/// # Safety
/// `veh` may be any value.
unsafe fn vehicle_model_type(veh: u64) -> Option<u32> {
    // SAFETY: `vehicle_model_info` validates both pointers and `MODEL_TYPE_VEHICLE`.
    let model_info = unsafe { vehicle_model_info(veh) }?;
    // SAFETY: `model_info` is a validated `CVehicleModelInfo`.
    Some(unsafe { ((model_info + VEH_MODEL_TYPE_OFF) as *const u32).read_unaligned() })
}

/// Returns `true` when `veh`'s `CBaseModelInfo` 64-bit model key (`+0x60`) matches
/// `"wheelchair"` (`0x7f65_8022_2551_992e`).
///
/// # Safety
/// `veh` may be any value.
unsafe fn is_wheelchair_model(veh: u64) -> bool {
    // SAFETY: `vehicle_model_info` validates both pointers and `MODEL_TYPE_VEHICLE`.
    let Some(model_info) = (unsafe { vehicle_model_info(veh) }) else {
        return false;
    };
    // SAFETY: `model_info` is a validated `CVehicleModelInfo`; `+0x60` holds the
    // 64-bit `MurmurHash3_x64_128` (low 64) model key (`0x140083493`, `0x140512e2e`, `0x140c5166f`).
    unsafe { ((model_info + MODEL_KEY_OFF) as *const u64).read_unaligned() == MODEL_KEY_WHEELCHAIR }
}

/// Mirrors build 1.0.2.1's `IsVehicleWheelchair` (`0x144efb330`): checks vehicle
/// ECS component `0x0d` (`0x144db6340`) tag bitset (`+0x680`) for `joaat("wheelchair")`
/// (`0xb9c8_d333`, resolved through `VEH_TAG_REGISTRY` at `0x1401a2a90`).
///
/// # Safety
/// `base` is the 1.0.2.1 image (or a test arena covering `VEH_TAG_REGISTRY` and `VEH_COMP_*`);
/// `veh` may be any value.
unsafe fn veh_has_wheelchair_tag(base: usize, veh: u64) -> bool {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return false;
    }
    // SAFETY: `veh` is pointer-checked; `.data` globals and every chased pointer are validated.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        if (veh_handle & 0x003e_0000) != 0x0004_0000 {
            return false;
        }
        let stride = ((base + VEH_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + VEH_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + VEH_COMP_POOLS) as *const u64).read_unaligned();
        let Some((comp, elem_size)) = ecs_slot_ptr_with_size(
            (veh_handle & INVALID_HANDLE_IDX) as usize,
            stride,
            map,
            pools,
            VEH_COMP_TAGS,
        ) else {
            return false;
        };
        let mgr = ((base + VEH_TAG_REGISTRY) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return false;
        }
        let arr_obj = ((mgr + 0x10) as *const u64).read_unaligned();
        let max_bits = ((mgr + 0x3c) as *const i32).read_unaligned();
        if !ptr_ok(arr_obj) || max_bits <= 0 {
            return false;
        }
        let count = ((arr_obj + 0x14) as *const u32).read_unaligned() as usize;
        let hashes_ptr = ((arr_obj + 0x18) as *const u64).read_unaligned();
        if !(1..=4096).contains(&count) || !ptr_ok(hashes_ptr) {
            return false;
        }
        let mut bit_idx = None;
        for i in 0..count {
            let hash = ((hashes_ptr + (i * 4) as u64) as *const u32).read_unaligned();
            if hash == TAG_WHEELCHAIR_HASH {
                if (i as i32) < max_bits {
                    bit_idx = Some(i as u32);
                }
                break;
            }
        }
        let Some(bit) = bit_idx else {
            return false;
        };
        let word_off = VEH_TAG_BITSET_OFF + u64::from(bit >> 5) * 4;
        if word_off + 4 > elem_size {
            return false;
        }
        let word = ((comp + word_off) as *const u32).read_unaligned();
        (word >> (bit & 31)) & 1 != 0
    }
}

/// Returns `true` when `veh` is a wheelchair (either by 64-bit model key or by the
/// engine's `"wheelchair"` vehicle metadata tag).
///
/// # Safety
/// `base` is the 1.0.2.1 image (or synthetic arena); `veh` may be any value.
unsafe fn is_wheelchair(base: usize, veh: u64) -> bool {
    // SAFETY: both helpers validate all pointers before dereference.
    unsafe { is_wheelchair_model(veh) || veh_has_wheelchair_tag(base, veh) }
}

/// # Safety
/// `base` is the 1.0.2.1 image (or synthetic arena); `veh` and `player` are checked pointers.
unsafe fn classify_vehicle_seat(base: usize, veh: u64, player: u64) -> (&'static str, Seat) {
    // SAFETY: `base`, `veh`, and `player` are validated by the caller and helpers.
    unsafe {
        if is_wheelchair(base, veh) {
            ("wheelchair", Seat::Wheelchair)
        } else if is_driver_of(base, veh, player) {
            match classify_driver_seat(vehicle_model_type(veh)) {
                Seat::AircraftPilot => ("aircraft_pilot", Seat::AircraftPilot),
                Seat::BoatDriver => ("boat_driver", Seat::BoatDriver),
                seat => ("driver", seat),
            }
        } else {
            ("not_driver_or_seat_component_unavailable", Seat::Passenger)
        }
    }
}

/// # Safety
/// `base` must point to a validated build 1.0.2.1 image (or synthetic test arena
/// covering `.data` slots `LOCAL_PLAYER` and `PED_COMP_*`).
unsafe fn equipped_weapon_hash_in(base: usize) -> Option<u32> {
    // SAFETY: caller guarantees `base` has valid `.data` slots; all dereferenced
    // pointers pass `ptr_ok`, entity type, and `elem_size` bounds checks.
    unsafe {
        let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
        if !ptr_ok(player) || ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        let ped_handle = ((player + 0x9c) as *const u32).read_unaligned();
        let (comp, elem_size) = ped_comp_with_size(base, ped_handle, PED_COMP_WEAPON)?;
        if elem_size < PED_WEAPON_HASH_OFF + 4 {
            return None;
        }
        Some(((comp + PED_WEAPON_HASH_OFF) as *const u32).read_unaligned())
    }
}

/// Returns the local player's currently equipped weapon hash from ECS component
/// `0x4b` (`+0x1714`), or `None` when out of play or on unsupported builds.
pub fn equipped_weapon_hash() -> Option<u32> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !in_play(base) {
        return None;
    }
    // SAFETY: `BASE` is set only for build 1.0.2.1 and `in_play` verified active gameplay.
    unsafe { equipped_weapon_hash_in(base) }
}

/// Returns `Some(true)` when the local player is unarmed (`WEAPON_UNARMED`),
/// `Some(false)` when holding a weapon, or `None` when unknown / out of play.
pub fn is_unarmed() -> Option<bool> {
    static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
    let unarmed = equipped_weapon_hash().map(|h| h == WEAPON_UNARMED_HASH);
    let code = match unarmed {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    if LAST.swap(code, Ordering::Relaxed) != code {
        tracing::debug!(?unarmed, "vehicle controls: local player unarmed state changed");
    }
    unarmed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    /// Keyboard driving follows the menu at once, and only on the supported build.
    #[test]
    fn keyboard_driving_follows_the_setting_live() {
        let was = (
            BUILD_OK.load(Ordering::Relaxed),
            KEYBOARD_DRIVING.load(Ordering::Relaxed),
        );
        BUILD_OK.store(false, Ordering::Release);
        set_keyboard_driving(true);
        assert!(!keyboard_driving());
        BUILD_OK.store(true, Ordering::Release);
        assert!(keyboard_driving());
        set_keyboard_driving(false);
        assert!(!keyboard_driving());
        BUILD_OK.store(was.0, Ordering::Release);
        KEYBOARD_DRIVING.store(was.1, Ordering::Relaxed);
    }

    #[test]
    fn helicopter_model_uses_aircraft_controls() {
        // vehicle_model_type clears the vehicle pointer's low four flag bits.
        #[repr(align(16))]
        struct Vehicle([u8; 0x30]);

        let mut vehicle = Vehicle([0; 0x30]);
        let mut model = [0u32; 0x80];
        model[0x99 / 4] = u32::from_ne_bytes([0, MODEL_TYPE_VEHICLE, 0, 0]);
        write_u64(&mut vehicle.0, 0x20, model.as_ptr() as u64);
        for (vehicle_type, aircraft) in [(0, false), (1, true), (5, true), (6, true), (9, false)] {
            model[VEH_MODEL_TYPE_OFF as usize / 4] = vehicle_type;
            // SAFETY: vehicle and model cover the offsets read by vehicle_model_type.
            let seat = classify_driver_seat(unsafe { vehicle_model_type(vehicle.0.as_ptr() as u64) });
            assert_eq!(seat == Seat::AircraftPilot, aircraft);
        }
    }

    #[test]
    fn classify_driver_seat_separates_aircraft_boats_and_land_vehicles() {
        for air in [1, 5, 6] {
            assert_eq!(classify_driver_seat(Some(air)), Seat::AircraftPilot);
        }
        for boat in [9, 10, 11] {
            assert_eq!(classify_driver_seat(Some(boat)), Seat::BoatDriver);
        }
        for land in [0, 2, 7, 8, 12, 13] {
            assert_eq!(classify_driver_seat(Some(land)), Seat::Driver);
        }
        assert_eq!(classify_driver_seat(None), Seat::Driver);
        assert_eq!(classify_driver_seat(Some(99)), Seat::Driver);
    }

    #[test]
    fn auto_center_mode_delays_for_1_5s_and_cycles() {
        assert!(!should_bypass_auto_center_at(AutoCenterMode::On, 100, 200));
        assert!(should_bypass_auto_center_at(AutoCenterMode::Off, 0, 10_000_000));
        // Auto mode: no mouse motion yet -> allow centering.
        assert!(!should_bypass_auto_center_at(AutoCenterMode::Auto, 0, 500_000));
        // Within 1.5 s of mouse motion -> hold camera free.
        assert!(should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_499_999
        ));
        // At/after 1.5 s idle -> smoothly auto-center.
        assert!(!should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_500_000
        ));
        AUTO_CENTER_MODE.store(AutoCenterMode::On as u8, Ordering::SeqCst);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Auto);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Off);
        assert_eq!(cycle_auto_center(), AutoCenterMode::On);
    }

    #[test]
    fn cinematic_camera_active_matches_dominant_director_pointer() {
        let mut arena = vec![0u8; CAM_GAMEPLAY_DIRECTOR + 16];
        let base = arena.as_ptr() as usize;
        let mut cin_a = vec![0u64; 0x60];
        let mut cin_b = vec![0u64; 0x60];
        let gameplay = vec![0u64; 0x60];
        let other = vec![0u64; 0x60];
        let set_rs = |dir: &mut Vec<u64>, val: u32| {
            // SAFETY: `dir` holds 0x60 u64s (0x300 bytes), covering `+0x258`.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(dir.as_mut_ptr().cast::<u8>(), dir.len() * 8)
            };
            write_u32(bytes, CAM_DIR_RENDER_STATE_OFF as usize, val);
        };
        set_rs(&mut cin_a, 3);
        set_rs(&mut cin_b, 3);
        let cin_a_ptr = cin_a.as_ptr() as u64;
        let cin_b_ptr = cin_b.as_ptr() as u64;
        let game_ptr = gameplay.as_ptr() as u64;
        let other_ptr = other.as_ptr() as u64;
        unsafe {
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, game_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, cin_a_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, cin_b_ptr);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_a_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1470"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_b_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            set_rs(&mut cin_b, 1);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            set_rs(&mut cin_b, 3);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, other_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "non_gameplay"));
            write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, 0);
            write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, 0x100);
            write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, 0x100);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, 0x100);
            assert!(!cinematic_camera_active_in(base).0);
        }
    }

    #[test]
    fn equipped_weapon_hash_detects_unarmed_and_pistol() {
        let mut arena = vec![0u8; PED_COMP_POOLS + 16];
        let mut player = vec![0u8; 0x100];
        player[0x30] = ENTITY_TYPE_PED;
        let ped_idx = 1usize;
        let ped_handle = 0x0046_0000 | ped_idx as u32;
        write_u32(&mut player, 0x9c, ped_handle);

        let stride = PED_COMP_WEAPON + 2;
        let mut comp_map = vec![0xffffu16; (ped_idx + 1) * stride];
        comp_map[ped_idx * stride + PED_COMP_WEAPON] = 0;

        let elem_size = 0x1930usize;
        let mut comp_pool = vec![0u8; elem_size];
        write_u32(&mut comp_pool, PED_WEAPON_HASH_OFF as usize, WEAPON_UNARMED_HASH);

        let mut pools = vec![0u64; stride * 2];
        pools[PED_COMP_WEAPON * 2] = comp_pool.as_ptr() as u64;
        pools[PED_COMP_WEAPON * 2 + 1] = elem_size as u64;

        write_u64(&mut arena, LOCAL_PLAYER, player.as_ptr() as u64);
        write_u32(&mut arena, PED_COMP_STRIDE, stride as u32);
        write_u64(&mut arena, PED_COMP_MAP, comp_map.as_ptr() as u64);
        write_u64(&mut arena, PED_COMP_POOLS, pools.as_ptr() as u64);

        let base = arena.as_ptr() as usize;
        // SAFETY: `arena` covers all `.data` globals read by `equipped_weapon_hash_in`.
        unsafe {
            assert_eq!(equipped_weapon_hash_in(base), Some(WEAPON_UNARMED_HASH));
            write_u32(&mut comp_pool, PED_WEAPON_HASH_OFF as usize, 0xd5dc_4865);
            assert_eq!(equipped_weapon_hash_in(base), Some(0xd5dc_4865));
        }
    }

    fn test_murmur3_x64_128_lo64(name: &str) -> u64 {
        fn fmix64(mut k: u64) -> u64 {
            k ^= k >> 33;
            k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
            k ^= k >> 33;
            k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            k ^= k >> 33;
            k
        }
        let s = name.to_ascii_lowercase();
        let data = s.as_bytes();
        let len = data.len();
        let nblocks = len / 16;
        let (mut h1, mut h2) = (0u64, 0u64);
        const C1: u64 = 0x87c3_7b91_1142_53d5;
        const C2: u64 = 0x4cf5_ad43_2745_937f;
        for i in 0..nblocks {
            let mut k1 = u64::from_le_bytes(data[i * 16..i * 16 + 8].try_into().unwrap());
            let mut k2 = u64::from_le_bytes(data[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
            h1 ^= k1;
            h1 = h1
                .rotate_left(27)
                .wrapping_add(h2)
                .wrapping_mul(5)
                .wrapping_add(0x52dc_e729);
            k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
            h2 ^= k2;
            h2 = h2
                .rotate_left(31)
                .wrapping_add(h1)
                .wrapping_mul(5)
                .wrapping_add(0x3849_5ab5);
        }
        let tail = &data[nblocks * 16..];
        let (mut k1, mut k2) = (0u64, 0u64);
        let rem = len & 15;
        for j in (8..rem).rev() {
            k2 ^= u64::from(tail[j]) << ((j - 8) * 8);
        }
        if rem >= 9 {
            k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
            h2 ^= k2;
        }
        for j in (0..rem.min(8)).rev() {
            k1 ^= u64::from(tail[j]) << (j * 8);
        }
        if rem >= 1 {
            k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
            h1 ^= k1;
        }
        h1 ^= len as u64;
        h2 ^= len as u64;
        h1 = h1.wrapping_add(h2);
        h2 = h2.wrapping_add(h1);
        h1 = fmix64(h1);
        h2 = fmix64(h2);
        h1.wrapping_add(h2)
    }

    fn test_joaat(name: &str) -> u32 {
        let mut h = 0u32;
        for b in name.to_ascii_lowercase().bytes() {
            h = h.wrapping_add(u32::from(b));
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }

    #[test]
    fn wheelchair_model_key_and_tag_hash_match_reference_algorithms() {
        assert_eq!(test_murmur3_x64_128_lo64("player_story000_00"), 0x6b13_b6b4_3f95_9856);
        assert_eq!(test_murmur3_x64_128_lo64("forklift"), 0x1e24_e10b_aa8f_013a);
        assert_eq!(test_murmur3_x64_128_lo64("mobilityscooter"), 0x3cbd_42c5_0f14_6e14);
        assert_eq!(test_murmur3_x64_128_lo64("wheelchair"), MODEL_KEY_WHEELCHAIR);
        assert_eq!(test_joaat("wheelchair"), TAG_WHEELCHAIR_HASH);
    }

    #[test]
    fn wheelchair_model_and_tag_classify_as_wheelchair_while_normal_cars_stay_driver() {
        #[repr(align(16))]
        struct AlignedEntity([u8; 0x100]);

        let arena_len = GLOBAL_COMP_REGISTRY + 3 * GLOBAL_COMP_REG_STRIDE + 0x100;
        let mut arena = vec![0u8; arena_len];

        // Synthetic local player ped in ped pool index 1.
        let mut ped_storage = vec![0u8; 0x200];
        ped_storage[0x100 + 0x30] = ENTITY_TYPE_PED;
        let player_ptr = ped_storage.as_ptr() as u64 + 0x100;
        let ped_ref = 0x0002_0001u32; // idx=1, gen=0x00020000
        let mut ped_flags = vec![0u32; 4];
        ped_flags[1] = 0x0002_0001; // occ_mask=1, gen bits match ped_ref & 0xfffe_0000
        let mut ped_pool = vec![0u8; 0x40];
        write_u64(&mut ped_pool, 0x00, ped_storage.as_ptr() as u64);
        write_u32(&mut ped_pool, 0x08, 0x100);
        write_u64(&mut ped_pool, 0x28, ped_flags.as_ptr() as u64);
        write_u32(&mut ped_pool, 0x30, 0x1);
        write_u64(&mut arena, PED_POOL, ped_pool.as_ptr() as u64);

        // Synthetic vehicle + model info.
        let mut vehicle = AlignedEntity([0; 0x100]);
        vehicle.0[0x30] = ENTITY_TYPE_VEHICLE;
        let veh_idx = 2usize;
        let veh_handle = 0x0004_0000 | veh_idx as u32;
        write_u32(&mut vehicle.0, 0x9c, veh_handle);

        let mut model = vec![0u8; 0x200];
        model[0x99] = MODEL_TYPE_VEHICLE;
        let banshee_key = test_murmur3_x64_128_lo64("banshee");
        write_u64(&mut model, MODEL_KEY_OFF as usize, banshee_key);
        write_u32(&mut model, VEH_MODEL_TYPE_OFF as usize, 0);
        write_u64(&mut vehicle.0, 0x20, model.as_ptr() as u64);

        // Vehicle seat component (slot 1 in GLOBAL_COMP_REGISTRY[type_idx=2]) with driver=player.
        let seat_stride = 4usize;
        let seat_slot = 1usize;
        let mut seat_map = vec![0xffffu16; (veh_idx + 1) * seat_stride];
        seat_map[veh_idx * seat_stride + seat_slot] = 0;
        let mut seat_comp = vec![0u8; 0x100];
        seat_comp[0x40] = 0; // driver_seat = 0
        write_u32(&mut seat_comp, 0x40 + 0x44, ped_ref);
        let mut seat_pools = vec![0u64; seat_stride * 2];
        seat_pools[seat_slot * 2] = seat_comp.as_ptr() as u64;
        seat_pools[seat_slot * 2 + 1] = seat_comp.len() as u64;
        let reg_off = GLOBAL_COMP_REGISTRY + 2 * GLOBAL_COMP_REG_STRIDE;
        write_u32(&mut arena, reg_off + 0x14, seat_stride as u32);
        arena[reg_off + VEH_SEAT_COMP_SLOT_OFF] = seat_slot as u8;
        write_u64(&mut arena, reg_off + 0x20, seat_map.as_ptr() as u64);
        write_u64(&mut arena, reg_off + 0x30, seat_pools.as_ptr() as u64);

        // Vehicle tag component (0x0d) + tag registry with wheelchair tag at bit 37.
        let tag_stride = VEH_COMP_TAGS + 2;
        let mut tag_map = vec![0xffffu16; (veh_idx + 1) * tag_stride];
        tag_map[veh_idx * tag_stride + VEH_COMP_TAGS] = 0;
        let mut tag_comp = vec![0u8; 0x700];
        let mut tag_pools = vec![0u64; tag_stride * 2];
        tag_pools[VEH_COMP_TAGS * 2] = tag_comp.as_ptr() as u64;
        tag_pools[VEH_COMP_TAGS * 2 + 1] = tag_comp.len() as u64;
        write_u32(&mut arena, VEH_COMP_STRIDE, tag_stride as u32);
        write_u64(&mut arena, VEH_COMP_MAP, tag_map.as_ptr() as u64);
        write_u64(&mut arena, VEH_COMP_POOLS, tag_pools.as_ptr() as u64);

        let mut tag_hashes = vec![0u32; 40];
        let wheelchair_bit = 37usize;
        tag_hashes[wheelchair_bit] = TAG_WHEELCHAIR_HASH;
        let mut tag_arr_obj = vec![0u8; 0x30];
        write_u32(&mut tag_arr_obj, 0x14, tag_hashes.len() as u32);
        write_u64(&mut tag_arr_obj, 0x18, tag_hashes.as_ptr() as u64);
        let mut tag_mgr = vec![0u8; 0x48];
        write_u64(&mut tag_mgr, 0x10, tag_arr_obj.as_ptr() as u64);
        write_u32(&mut tag_mgr, 0x3c, 64);
        write_u64(&mut arena, VEH_TAG_REGISTRY, tag_mgr.as_ptr() as u64);

        let base = arena.as_ptr() as usize;
        let veh_ptr = vehicle.0.as_ptr() as u64;

        // SAFETY: all synthetic structures cover every offset read by the helpers.
        unsafe {
            // 1. Normal car in driver seat -> Seat::Driver.
            assert!(!is_wheelchair_model(veh_ptr));
            assert!(!veh_has_wheelchair_tag(base, veh_ptr));
            assert_eq!(classify_vehicle_seat(base, veh_ptr, player_ptr), ("driver", Seat::Driver));

            // 2. Wheelchair by 64-bit model key (including tagged low pointer bits) -> Seat::Wheelchair.
            write_u64(&mut model, MODEL_KEY_OFF as usize, MODEL_KEY_WHEELCHAIR);
            assert!(is_wheelchair_model(veh_ptr | 0x3));
            assert_eq!(
                classify_vehicle_seat(base, veh_ptr, player_ptr),
                ("wheelchair", Seat::Wheelchair)
            );

            // Non-vehicle model type must not match model key check.
            model[0x99] = 1;
            assert!(!is_wheelchair_model(veh_ptr));
            model[0x99] = MODEL_TYPE_VEHICLE;

            // 3. Different model key with engine "wheelchair" tag bit set -> Seat::Wheelchair.
            write_u64(&mut model, MODEL_KEY_OFF as usize, banshee_key);
            let word_off = VEH_TAG_BITSET_OFF as usize + (wheelchair_bit >> 5) * 4;
            write_u32(&mut tag_comp, word_off, 1u32 << (wheelchair_bit & 31));
            assert!(!is_wheelchair_model(veh_ptr));
            assert!(veh_has_wheelchair_tag(base, veh_ptr));
            assert_eq!(
                classify_vehicle_seat(base, veh_ptr, player_ptr),
                ("wheelchair", Seat::Wheelchair)
            );

            // Clearing tag bit restores normal Seat::Driver.
            write_u32(&mut tag_comp, word_off, 0);
            assert!(!veh_has_wheelchair_tag(base, veh_ptr));
            assert_eq!(classify_vehicle_seat(base, veh_ptr, player_ptr), ("driver", Seat::Driver));

            // 4. Helicopter in driver seat -> Seat::AircraftPilot.
            write_u32(&mut model, VEH_MODEL_TYPE_OFF as usize, 5);
            assert_eq!(
                classify_vehicle_seat(base, veh_ptr, player_ptr),
                ("aircraft_pilot", Seat::AircraftPilot)
            );

            // 5. Non-driver in normal vehicle -> Seat::Passenger.
            write_u32(&mut model, VEH_MODEL_TYPE_OFF as usize, 0);
            write_u32(&mut seat_comp, 0x40 + 0x44, INVALID_HANDLE_IDX);
            assert_eq!(
                classify_vehicle_seat(base, veh_ptr, player_ptr),
                ("not_driver_or_seat_component_unavailable", Seat::Passenger)
            );
        }
    }
}
