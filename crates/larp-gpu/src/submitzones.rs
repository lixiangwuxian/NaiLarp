//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// The sweep, with the settle made for it.
    Sweep = 0,
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    /// `sparse::send`: reserved-buffer tile mappings.
    Sparse,
    CardBefore,
    /// `Touch::of` and cross-queue flight ordering.
    Touch,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
    /// Waiting for `larp-emit` to drain queued submissions before a sync point.
    EmitDrain,
    /// Waiting for the previous in-flight `larp-present` DXGI Present (backpressure).
    PresentWait,
}

const PLACES: usize = 30;
const NAMES: [&str; PLACES] = [
    "Sweep",
    "Lock",
    "Plan",
    "Blocked",
    "Begin",
    "AskOnce",
    "Steps",
    "Preludes",
    "Flush",
    "Snapshots",
    "PiecesSend",
    "TextureSend",
    "SmallSend",
    "Sparse",
    "CardBefore",
    "Touch",
    "Execute",
    "After",
    "Sync",
    "Queue",
    "Join",
    "Most",
    "Land",
    "Release",
    "Present",
    "Signal",
    "Wait",
    "FrameWait",
    "EmitDrain",
    "PresentWait",
];

/// Per [`Place`] since the last report: total exclusive nanoseconds, calls, and
/// longest single call's exclusive nanoseconds. Protected by a mutex (only
/// touched when `LARP_CARD_TIMES=1`) so updates and report drains are atomic
/// across all three fields.
static STATS: Mutex<[[u64; 3]; PLACES]> = Mutex::new([[0; 3]; PLACES]);

#[derive(Clone, Copy)]
struct ActiveTimer {
    place: Place,
    started: Instant,
    accum_ns: u64,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// Active exclusive timer for `LARP_CARD_TIMES=1`.
    static TIMER: Cell<Option<ActiveTimer>> = const { Cell::new(None) };
    /// Whether the innermost enclosing [`Opened`] owns [`STAGE`] transitions.
    static OWNED: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_exclusive(place: Place, ns: u64) {
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &mut stats[place as usize];
    slot[0] = slot[0].saturating_add(ns);
    slot[1] = slot[1].saturating_add(1);
    slot[2] = slot[2].max(ns);
}

#[inline]
fn commit_timer(t: ActiveTimer, now: Instant) {
    let total_ns = t
        .accum_ns
        .saturating_add(now.saturating_duration_since(t.started).as_nanos() as u64);
    record_exclusive(t.place, total_ns);
}

#[inline]
fn pause_timer(now: Instant) -> Option<(Place, u64)> {
    TIMER.with(|cell| {
        cell.take().map(|t| {
            let accum_ns = t
                .accum_ns
                .saturating_add(now.saturating_duration_since(t.started).as_nanos() as u64);
            (t.place, accum_ns)
        })
    })
}

#[inline]
fn resume_timer(prev: Option<(Place, u64)>, now: Instant) {
    TIMER.with(|cell| {
        cell.set(prev.map(|(place, accum_ns)| ActiveTimer {
            place,
            started: now,
            accum_ns,
        }));
    });
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::Sparse => at!("submit: sparse"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Touch => at!("submit: touch"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
        Place::EmitDrain => at!("wait: larp-emit drain"),
        Place::PresentWait => at!("wait: larp-present backpressure"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    owns: bool,
    prev_owned: bool,
    prev_timer: Option<(Place, u64)>,
    timed: bool,
}

fn enter_if(connected: bool, open: impl FnOnce() -> Zone) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false, prev_timer: None, timed: false };
    }
    if !connected {
        let prev_owned = OWNED.with(|o| o.get() && o.replace(false));
        return Opened { zone: None, outer: None, owns: false, prev_owned, prev_timer: None, timed: false };
    }
    let prev_owned = OWNED.with(|o| o.replace(true));
    let zone = open();
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, owns: true, prev_owned, prev_timer: None, timed: false }
}

fn submission_if(connected: bool, open_sub: impl FnOnce() -> Zone, open_lock: impl FnOnce() -> Zone) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false, prev_timer: None, timed: false };
    }
    if !connected {
        let prev_owned = OWNED.with(|o| o.get() && o.replace(false));
        return Opened { zone: None, outer: None, owns: false, prev_owned, prev_timer: None, timed: false };
    }
    let prev_owned = OWNED.with(|o| o.replace(true));
    let zone = open_sub();
    let lock = open_lock();
    let outer = STAGE.with(|s| s.replace(Some(lock)));
    Opened { zone: Some(zone), outer, owns: true, prev_owned, prev_timer: None, timed: false }
}

fn to_if(connected: bool, open: impl FnOnce() -> Zone) {
    if !larp_tracy::ON || !OWNED.with(Cell::get) {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    if connected {
        let next = open();
        STAGE.with(|s| *s.borrow_mut() = Some(next));
    }
}

/// In `place` until the guard goes.
#[inline]
pub(crate) fn enter(place: Place) -> Opened {
    let timed = crate::cardzones::times();
    if !larp_tracy::ON && !timed {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false, prev_timer: None, timed: false };
    }
    enter_slow(place, timed)
}

#[cold]
#[inline(never)]
fn enter_slow(place: Place, timed: bool) -> Opened {
    let mut opened = enter_if(larp_tracy::connected(), || of(place));
    if timed {
        let now = Instant::now();
        let prev = pause_timer(now);
        TIMER.with(|cell| {
            cell.set(Some(ActiveTimer {
                place,
                started: now,
                accum_ns: 0,
            }))
        });
        opened.prev_timer = prev;
        opened.timed = true;
    }
    opened
}

/// `Host::submit` until the guard goes: its first stage is the sweep or lock.
#[inline]
pub(crate) fn submission() -> Opened {
    let timed = crate::cardzones::times();
    if !larp_tracy::ON && !timed {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false, prev_timer: None, timed: false };
    }
    submission_slow(timed)
}

#[cold]
#[inline(never)]
fn submission_slow(timed: bool) -> Opened {
    let mut opened = submission_if(larp_tracy::connected(), || larp_tracy::zone!("submission"), || of(Place::Lock));
    if timed {
        // `Host::submit` transitions immediately via `to(Place::Sweep)` on the
        // next line; leave `TIMER` empty until the first `to(...)` so `Lock` is
        // not credited with a synthetic 0-ns call.
        opened.prev_timer = pause_timer(Instant::now());
        opened.timed = true;
    }
    opened
}

impl Drop for Opened {
    #[inline]
    fn drop(&mut self) {
        if !self.timed && (!larp_tracy::ON || (!self.owns && !self.prev_owned)) {
            return;
        }
        self.drop_slow();
    }
}

impl Opened {
    #[cold]
    #[inline(never)]
    fn drop_slow(&mut self) {
        if self.timed {
            let now = Instant::now();
            if let Some(cur) = TIMER.with(|cell| cell.take()) {
                commit_timer(cur, now);
            }
            resume_timer(self.prev_timer.take(), now);
        }
        if larp_tracy::ON && (self.owns || self.prev_owned) {
            if self.owns {
                // Its last stage, then itself, then the stage it interrupted
                // goes on: zones end in the order they began.
                drop(STAGE.with(|s| s.take()));
                drop(self.zone.take());
                let outer = self.outer.take();
                STAGE.with(|s| *s.borrow_mut() = outer);
            }
            OWNED.set(self.prev_owned);
        }
    }
}

/// The next stage of a submission (or the next part of a place).
#[inline]
pub(crate) fn to(place: Place) {
    let timed = crate::cardzones::times();
    if !larp_tracy::ON && !timed {
        return;
    }
    to_slow(place, timed);
}

#[cold]
#[inline(never)]
fn to_slow(place: Place, timed: bool) {
    if timed {
        let now = Instant::now();
        if let Some(cur) = TIMER.with(|cell| cell.take()) {
            commit_timer(cur, now);
        }
        TIMER.with(|cell| {
            cell.set(Some(ActiveTimer {
                place,
                started: now,
                accum_ns: 0,
            }))
        });
    }
    if larp_tracy::ON {
        to_if(larp_tracy::connected(), || of(place));
    }
}

/// Formats and clears all recorded per-stage exclusive times, returning `None`
/// when no calls were recorded since the last report.
fn format_report(frames: f64) -> Option<String> {
    let frames = frames.max(1.0);
    let snap = {
        let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *stats, [[0; 3]; PLACES])
    };
    let mut parts: Vec<String> = Vec::new();
    for ([ns, calls, max_ns], name) in snap.into_iter().zip(NAMES) {
        if calls > 0 {
            parts.push(format!(
                "{name} {:.3} ({:.1}, {:.2})",
                ns as f64 / 1e6 / frames,
                calls as f64 / frames,
                max_ns as f64 / 1e6,
            ));
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(format!(
        "submit stages (LARP_CARD_TIMES), per frame over {frames:.0} frames (ms/frame, calls/frame, max ms): {}",
        parts.join("; "),
    ))
}

/// Logs the exclusive per-stage submit timing breakdown when `LARP_CARD_TIMES`
/// is enabled (called from `cardzones::report`). Skips logging when no stages
/// ran so host-uncreated tests remain untouched.
pub(crate) fn report(frames: f64) {
    if let Some(line) = format_report(frames) {
        tracing::info!("{line}");
    }
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    static SERIAL: Mutex<()> = Mutex::new(());

    fn drain_stats() -> [[u64; 3]; PLACES] {
        let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *stats, [[0; 3]; PLACES])
    }

    #[test]
    fn empty_report_is_skipped() {
        let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = drain_stats();
        assert!(format_report(60.0).is_none());
    }

    #[test]
    fn exclusive_nesting_pauses_outer_and_formats_report() {
        let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = drain_stats();

        let t0 = Instant::now();
        let t1 = t0 + Duration::from_micros(100);
        let t2 = t1 + Duration::from_micros(300);
        let t3 = t2 + Duration::from_micros(500);
        let t4 = t3 + Duration::from_micros(200);
        let t5 = t4 + Duration::from_micros(400);

        // Simulate Queue (100us) -> submission: Sparse (300us) -> nested Land (500us)
        // -> Sparse resumes (200us) -> Touch (400us) -> Queue resumes (0us) -> end.
        TIMER.with(|c| {
            c.set(Some(ActiveTimer {
                place: Place::Queue,
                started: t0,
                accum_ns: 0,
            }))
        });
        let prev_queue = pause_timer(t1);
        TIMER.with(|c| {
            c.set(Some(ActiveTimer {
                place: Place::Sparse,
                started: t1,
                accum_ns: 0,
            }))
        });
        let prev_sparse = pause_timer(t2);
        TIMER.with(|c| {
            c.set(Some(ActiveTimer {
                place: Place::Land,
                started: t2,
                accum_ns: 0,
            }))
        });
        if let Some(cur) = TIMER.with(|c| c.take()) {
            commit_timer(cur, t3);
        }
        resume_timer(prev_sparse, t3);
        if let Some(cur) = TIMER.with(|c| c.take()) {
            commit_timer(cur, t4);
        }
        TIMER.with(|c| {
            c.set(Some(ActiveTimer {
                place: Place::Touch,
                started: t4,
                accum_ns: 0,
            }))
        });
        if let Some(cur) = TIMER.with(|c| c.take()) {
            commit_timer(cur, t5);
        }
        resume_timer(prev_queue, t5);
        if let Some(cur) = TIMER.with(|c| c.take()) {
            commit_timer(cur, t5);
        }

        let got = drain_stats();
        assert_eq!(got[Place::Queue as usize], [100_000, 1, 100_000]);
        assert_eq!(got[Place::Sparse as usize], [500_000, 1, 500_000]);
        assert_eq!(got[Place::Land as usize], [500_000, 1, 500_000]);
        assert_eq!(got[Place::Touch as usize], [400_000, 1, 400_000]);

        // Re-record deterministic values to check exact canonical log formatting.
        record_exclusive(Place::Sparse, 2_000_000);
        record_exclusive(Place::Touch, 1_500_000);
        let line = format_report(10.0).expect("non-empty report");
        assert_eq!(
            line,
            "submit stages (LARP_CARD_TIMES), per frame over 10 frames (ms/frame, calls/frame, max ms): \
             Sparse 0.200 (0.1, 2.00); Touch 0.150 (0.1, 1.50)"
        );
        assert!(format_report(10.0).is_none());
    }

    fn stage_some() -> bool {
        STAGE.with(|s| s.borrow().is_some())
    }

    #[test]
    fn connect_mid_submission_leaves_stage_empty_without_borrowing() {
        if !larp_tracy::ON {
            let opened = submission();
            assert!(!opened.owns && !opened.prev_owned && opened.zone.is_none());
            return;
        }
        STAGE.with(|s| {
            let _borrowed = s.borrow_mut();
            let opened = submission_if(false, || panic!("sub"), || panic!("lock"));
            assert!(!opened.owns && !opened.prev_owned);
            assert!(opened.zone.is_none() && opened.outer.is_none());
            assert!(!OWNED.with(Cell::get));

            to_if(true, || panic!("must not open stage without owning scope"));
            assert!(!OWNED.with(Cell::get));

            let inner = enter_if(false, || panic!("enter"));
            assert!(!inner.owns && !inner.prev_owned);
            drop(inner);
            drop(opened);
            assert!(!OWNED.with(Cell::get));
        });
    }

    #[test]
    fn disconnect_mid_submission_drops_stale_stage_and_cleans_on_drop() {
        if !larp_tracy::ON {
            return;
        }
        let opens = Cell::new(0usize);
        let opened = submission_if(
            true,
            || {
                opens.set(opens.get() + 1);
                Zone::off()
            },
            || {
                opens.set(opens.get() + 1);
                Zone::off()
            },
        );
        assert_eq!(opens.get(), 2);
        assert!(opened.owns && !opened.prev_owned && opened.zone.is_some());
        assert!(OWNED.with(Cell::get) && stage_some());

        to_if(false, || panic!("must not open stage while disconnected"));
        assert!(!stage_some(), "stale stage must be dropped on disconnect");
        assert!(OWNED.with(Cell::get));

        drop(opened);
        assert!(!OWNED.with(Cell::get) && !stage_some());

        // Also clean up if drop occurs directly after disconnect without another `to`.
        let direct = submission_if(true, Zone::off, Zone::off);
        assert!(stage_some() && OWNED.with(Cell::get));
        drop(direct);
        assert!(!stage_some() && !OWNED.with(Cell::get));
    }

    #[test]
    fn nested_disconnect_and_reconnect_preserves_outer_stage() {
        if !larp_tracy::ON {
            return;
        }
        let outer = submission_if(true, Zone::off, Zone::off);
        assert!(stage_some() && OWNED.with(Cell::get));

        let disconnected_inner = enter_if(false, || panic!("must not open while disconnected"));
        assert!(!disconnected_inner.owns && disconnected_inner.prev_owned);
        assert!(!OWNED.with(Cell::get) && stage_some());

        // Reconnect inside the non-owning inner scope must not touch outer's STAGE.
        to_if(true, || panic!("non-owning scope must not replace outer stage"));
        assert!(!OWNED.with(Cell::get) && stage_some());

        // Even a new connected inner scope inside the disconnected one restores cleanly.
        let nested_connected = enter_if(true, Zone::off);
        assert!(nested_connected.owns && !nested_connected.prev_owned);
        assert!(nested_connected.outer.is_some() && !stage_some());
        assert!(OWNED.with(Cell::get));
        to_if(true, Zone::off);
        assert!(stage_some());
        drop(nested_connected);
        assert!(!OWNED.with(Cell::get) && stage_some());

        drop(disconnected_inner);
        assert!(OWNED.with(Cell::get) && stage_some());

        let mut outer_to_called = false;
        to_if(true, || {
            outer_to_called = true;
            Zone::off()
        });
        assert!(outer_to_called && stage_some());

        drop(outer);
        assert!(!OWNED.with(Cell::get) && !stage_some());
    }
}
