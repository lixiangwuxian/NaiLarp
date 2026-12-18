//! Presented frames written to PNG files, to see what reaches the screen:
//! with `LARP_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size (`LARP_CAPTURE_FULL=1`: at full size). The target dumps, the operations, cells and bytes are in builds
//! with diagnostics only: for the frames `LARP_CAPTURE_FRAMES` lists with
//! `LARP_DUMP_TARGETS` on, and for a frame asked for on demand
//! ([`key`], F7; or a file named `now` in the folder).

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| larp_core::config::env_path("LARP_CAPTURE"))
        .as_ref()
}

/// Whether frames are captured (`LARP_CAPTURE` names a folder): without
/// it the capture key has nothing to do, so input leaves the key alone.
pub fn on() -> bool {
    folder().is_some()
}

/// The frame asked for on demand ([`listed`]), `u64::MAX` for none.
static NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether `frame` is one asked for on demand: the frame of [`NOW`] and,
/// with `LARP_CAPTURE_FRAMES=<n>`, the `n - 1` after it. For an event
/// no key press can be timed to (the first frames after a screen closes):
/// the key is pressed ahead of it and the event falls inside the run of
/// frames.
fn on_demand(frame: u64) -> bool {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frames = *FRAMES.get_or_init(|| {
        parse_capture_frames(std::env::var("LARP_CAPTURE_FRAMES").ok().as_deref())
    });
    let now = NOW.load(std::sync::atomic::Ordering::Relaxed);
    now != u64::MAX && frame >= now && frame - now < frames
}

/// `LARP_CAPTURE_FRAMES` as the run of frames asked for on demand ([`on_demand`]),
/// 1 when unset, not a number or 0. Trimmed like the other env numbers:
/// `set LARP_CAPTURE_FRAMES=8 ` in cmd keeps the space, and a padded number
/// must still be read.
fn parse_capture_frames(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n != 0).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::parse_capture_frames;

    #[test]
    fn parse_capture_frames_reads_a_padded_number_and_defaults_to_1() {
        assert_eq!(parse_capture_frames(None), 1);
        assert_eq!(parse_capture_frames(Some("8")), 8);
        assert_eq!(parse_capture_frames(Some(" 8 ")), 8);
        assert_eq!(parse_capture_frames(Some("8 ")), 8);
        assert_eq!(parse_capture_frames(Some("0")), 1);
        assert_eq!(parse_capture_frames(Some("0 ")), 1);
        assert_eq!(parse_capture_frames(Some("soon")), 1);
        assert_eq!(parse_capture_frames(Some("-1")), 1);
    }
}

/// The capture key was pressed (`larp_hle`'s input: F7, in builds with
/// diagnostics): a frame is captured whole: its picture, its operations
/// and every target it writes ([`dump_targets`]; some thousand files,
/// during which the title stands).
///
/// The capture is of two presents' stretches, dumped at the second
/// ([`recorded`]): the title records a frame's lists up to a whole present
/// ahead of the one that shows them (of the 142 lists a world frame sent
/// between two presents, 93 were recorded before the first), so one
/// stretch holds from a tenth of a frame's operations to nearly all. The
/// stretch in hand is not taken: part of it is over.
pub fn key() {
    if folder().is_none() {
        tracing::warn!("capture key: no capture folder (LARP_CAPTURE; CAPTURE=1 at the launch); nothing captured");
        return;
    }
    let frame = crate::queue::presented() + 3;
    NOW.store(frame, std::sync::atomic::Ordering::Relaxed);
    tracing::debug!(frame, "capture key: this frame is captured with its targets");
}

/// The capture that what is recorded now belongs to, `window` being the
/// frame the next present shows: that frame if it is captured
/// ([`listed`]), or the one after it when that one was asked for on demand
/// ([`key`]: its capture begins a present early).
#[cfg(feature = "diagnostics")]
fn recorded(window: u64) -> Option<u64> {
    if listed(window) {
        Some(window)
    } else {
        (NOW.load(std::sync::atomic::Ordering::Relaxed) == window + 1).then_some(window + 1)
    }
}

/// Frames listed in `LARP_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST
        .get_or_init(|| {
            let list = std::env::var("LARP_CAPTURE_FRAMES").unwrap_or_default();
            list.split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect()
        })
        .contains(&n);
    // `LARP_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    // A file named `now` in the capture folder: a frame is captured (and
    // the file removed), as at the capture key ([`key`]).
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    use std::sync::atomic::Ordering::Relaxed;
    if CHECKED.swap(n, Relaxed) != n
        && let Some(f) = folder()
        && std::fs::remove_file(f.join("now")).is_ok()
    {
        NOW.store(n + 2, Relaxed);
    }
    let on_demand = on_demand(n);
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    named || on_demand || first != u64::MAX && [2, 6, 30, 80].contains(&after)
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy,
/// clear or drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if recorded(window).is_none() {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let Some(folder) = folder() else {
        return;
    };
    // The newest frames' files, each with its count of lines. More than one
    // stays open: the title records on several threads, and one that took
    // its frame before a present adds its line after another has begun the
    // next frame's file. With one file, made anew whenever the frame
    // changed, that late line emptied the file of the frame before: of
    // frames captured in a row, every one but the first and the last kept
    // a dozen lines.
    static FILES: std::sync::Mutex<Vec<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(Vec::new());
    const OPEN: usize = 3;
    let what = what();
    let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match files.iter().position(|f| f.0 == frame) {
        Some(at) => at,
        // A frame older than every open one: its file is closed and is not made anew.
        None if files.iter().any(|f| f.0 > frame) => return,
        None => {
            let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
                return;
            };
            if files.len() == OPEN {
                files.remove(0);
            }
            files.push((frame, 0, made));
            files.len() - 1
        }
    };
    let (_, n, f) = &mut files[at];
    *n += 1;
    let _ = writeln!(f, "{n} list {list:#x} {what}");
    LAST_OP.with(|l| l.set(*n));
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The number of the last line this thread added with [`op`].
    static LAST_OP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The number, in the frame's `frame-<n>-ops.txt`, of the last line this
/// thread added.
#[cfg(feature = "diagnostics")]
pub(crate) fn last_op() -> u64 {
    LAST_OP.with(std::cell::Cell::get)
}

/// Runs `f`, whose lines [`last_op`] does not name: the number stays the
/// line before them (a wait recorded for a draw already noted).
#[cfg(feature = "diagnostics")]
pub(crate) fn keep_last_op<R>(f: impl FnOnce() -> R) -> R {
    let last = last_op();
    let r = f();
    LAST_OP.with(|l| l.set(last));
    r
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `LARP_CAPTURE_WORLD` is on.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_CAPTURE_WORLD"))
}

/// The first frame that ran 500 draws or more (`LARP_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if world_on()
        && drawn.saturating_sub(before) >= 500
        && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok()
    {
        tracing::debug!(frame, "capture: the first frame of 500 draws or more; frames {} and {} are captured", frame + 2, frame + 6);
        #[cfg(feature = "diagnostics")]
        if let Some(folder) = folder() {
            let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
            let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("
"));
        }
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `LARP_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    // `LARP_CAPTURE_WORLD_EVERY=<n>`: every nth instead (a fault that
    // shows for a few frames).
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        let n = std::env::var("LARP_CAPTURE_WORLD_EVERY").ok().and_then(|v| v.trim().parse().ok());
        n.filter(|&n| n != 0).unwrap_or(8)
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(every);
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world)
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.


/// Maximum raw PNG scanline bytes (`(w * 3 + 1) * h`) allowed for a single
/// full-size capture before falling back to half size (~23.7 MiB at 4K).
const MAX_FULL_RAW_BYTES: usize = 32 * 1024 * 1024;
/// Maximum concurrent background PNG compression/write threads spawned by [`save_as`].
const MAX_IN_FLIGHT_CAPTURES: usize = 8;
/// Maximum combined raw scanline bytes held across in-flight capture writer threads.
const MAX_IN_FLIGHT_RAW_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct BudgetState {
    jobs: usize,
    raw_bytes: usize,
}

/// Bounds concurrent background PNG writers and their queued raw-scanline bytes
/// so burst captures cannot pile up unbounded threads and memory.
struct WriterBudget {
    max_jobs: usize,
    max_bytes: usize,
    state: std::sync::Mutex<BudgetState>,
}

impl WriterBudget {
    const fn new(max_jobs: usize, max_bytes: usize) -> Self {
        Self {
            max_jobs,
            max_bytes,
            state: std::sync::Mutex::new(BudgetState {
                jobs: 0,
                raw_bytes: 0,
            }),
        }
    }

    fn try_reserve(&self, raw_bytes: usize) -> Option<WriterPermit<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let next_bytes = state.raw_bytes.checked_add(raw_bytes)?;
        if state.jobs >= self.max_jobs || next_bytes > self.max_bytes {
            return None;
        }
        state.jobs += 1;
        state.raw_bytes = next_bytes;
        Some(WriterPermit {
            budget: self,
            raw_bytes,
        })
    }

    #[cfg(test)]
    fn snapshot(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.jobs, state.raw_bytes)
    }
}

struct WriterPermit<'a> {
    budget: &'a WriterBudget,
    raw_bytes: usize,
}

impl Drop for WriterPermit<'_> {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock().unwrap_or_else(|e| e.into_inner());
        state.jobs = state.jobs.saturating_sub(1);
        state.raw_bytes = state.raw_bytes.saturating_sub(self.raw_bytes);
    }
}

static WRITER_BUDGET: WriterBudget =
    WriterBudget::new(MAX_IN_FLIGHT_CAPTURES, MAX_IN_FLIGHT_RAW_BYTES);

/// Whether `LARP_CAPTURE_FULL` is on: pictures at full size. Half size
/// keeps every other pixel of every other row, so a fault on one row in
/// two or one pixel wide (a sawtooth, a checkerboard) does not show.
fn full_size() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_CAPTURE_FULL"))
}

/// The size a `width` x `height` picture is saved at and the step between
/// the pixels and rows kept: every one at full size, every other at half.
/// Returns `None` when either dimension is zero so callers never clamp `0` to
/// `1` or underflow `width - 1` / `height - 1`.
fn saved_size(width: u32, height: u32, full: bool) -> Option<(u32, u32, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    Some(match full {
        true => (width, height, 1),
        false => ((width / 2).max(1), (height / 2).max(1), 2),
    })
}

/// Checked raw PNG scanline byte count `(width * 3 + 1) * height`, bounded to
/// `isize::MAX` so `Vec::with_capacity` cannot overflow.
fn raw_byte_len(width: u32, height: u32) -> Option<usize> {
    let row_bytes = usize::try_from(width)
        .ok()?
        .checked_mul(3)?
        .checked_add(1)?;
    let total = row_bytes.checked_mul(usize::try_from(height).ok()?)?;
    isize::try_from(total).ok()?;
    Some(total)
}

/// Returns `true` on the first call for `said` and `false` thereafter, so a
/// repeating capture warning logs once per process.
fn take_warn_once(said: &std::sync::atomic::AtomicBool) -> bool {
    !said.swap(true, std::sync::atomic::Ordering::Relaxed)
}

macro_rules! warn_once {
    ($($arg:tt)*) => {{
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if take_warn_once(&SAID) {
            tracing::warn!($($arg)*);
        }
    }};
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapturePlan {
    width: u32,
    height: u32,
    step: usize,
    raw_bytes: usize,
    full: bool,
}

fn resolve_capture_plan(
    width: u32,
    height: u32,
    requested_full: bool,
    max_full_raw_bytes: usize,
    max_budget_bytes: usize,
) -> Option<CapturePlan> {
    let (w, h, step) = saved_size(width, height, requested_full)?;
    let (w, h, step, raw_bytes, effective_full) = match raw_byte_len(w, h) {
        Some(bytes) if !requested_full || bytes <= max_full_raw_bytes => {
            (w, h, step, bytes, requested_full)
        }
        over => {
            warn_once!(
                width,
                height,
                raw_bytes = over,
                max_full_raw_bytes,
                "capture: full-size picture exceeds byte cap; falling back to half size (said once)"
            );
            let (hw, hh, hstep) = saved_size(width, height, false)?;
            let hbytes = raw_byte_len(hw, hh)?;
            (hw, hh, hstep, hbytes, false)
        }
    };
    if raw_bytes > max_budget_bytes {
        warn_once!(
            width,
            height,
            saved_width = w,
            saved_height = h,
            raw_bytes,
            max_budget_bytes,
            "capture: picture exceeds in-flight byte budget; skipping capture (said once)"
        );
        return None;
    }
    Some(CapturePlan {
        width: w,
        height: h,
        step,
        raw_bytes,
        full: effective_full,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelEncoding {
    Rgba8,
    Bgra8,
    Rgb10A2Pq,
    Rgb10A2Sdr,
    Rgba16F,
}

impl PixelEncoding {
    // DXGI_FORMAT_R10G10B10A2_UNORM is also used for SDR; the format alone
    // does not say whether the swap chain is presenting PQ or G22.
    fn from_dxgi(format: DXGI_FORMAT, hdr10_active: bool) -> Option<Self> {
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Some(Self::Rgba8),
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(Self::Bgra8),
            DXGI_FORMAT_R10G10B10A2_UNORM if hdr10_active => Some(Self::Rgb10A2Pq),
            DXGI_FORMAT_R10G10B10A2_UNORM => Some(Self::Rgb10A2Sdr),
            DXGI_FORMAT_R16G16B16A16_FLOAT => Some(Self::Rgba16F),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn from_bgra(bgra: bool) -> Self {
        if bgra { Self::Bgra8 } else { Self::Rgba8 }
    }

    fn bpp(self) -> usize {
        match self {
            Self::Rgba8 | Self::Bgra8 | Self::Rgb10A2Pq | Self::Rgb10A2Sdr => 4,
            Self::Rgba16F => 8,
        }
    }
}

fn rows_cover_capture(
    width: u32,
    height: u32,
    pitch: usize,
    saved_w: u32,
    saved_h: u32,
    step: usize,
    rows_len: usize,
) -> bool {
    rows_cover_capture_bpp(width, height, pitch, saved_w, saved_h, step, 4, rows_len)
}

fn rows_cover_capture_bpp(
    width: u32,
    height: u32,
    pitch: usize,
    saved_w: u32,
    saved_h: u32,
    step: usize,
    bpp: usize,
    rows_len: usize,
) -> bool {
    if width == 0 || height == 0 || saved_w == 0 || saved_h == 0 || bpp == 0 {
        return false;
    }
    let max_y = step.saturating_mul(saved_h as usize - 1).min(height as usize - 1);
    let max_x = step.saturating_mul(saved_w as usize - 1).min(width as usize - 1);
    let Some(needed) = max_y
        .checked_mul(pitch)
        .and_then(|row_off| max_x.checked_mul(bpp)?.checked_add(bpp - 1)?.checked_add(row_off))
    else {
        return false;
    };
    rows_len >= needed
}

/// The PNG scanlines of a read-back picture `width`x`height` whose rows
/// start every `pitch` bytes in `rows` (4 bytes a pixel, BGRA or RGBA): a
/// filter byte 0 per row, then the RGB of every `step`th pixel of every
/// `step`th row ([`saved_size`]). Returns `None` on zero dimensions, size
/// overflow, or a truncated `rows` buffer.
#[cfg(any(test, feature = "diagnostics"))]
fn png_rows(
    width: u32,
    height: u32,
    pitch: usize,
    bgra: bool,
    rows: &[u8],
    full: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    png_rows_encoded(width, height, pitch, PixelEncoding::from_bgra(bgra), rows, full)
}

fn png_rows_encoded(
    width: u32,
    height: u32,
    pitch: usize,
    encoding: PixelEncoding,
    rows: &[u8],
    full: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let (w, h, step) = saved_size(width, height, full)?;
    let raw_len = raw_byte_len(w, h)?;
    let bpp = encoding.bpp();
    if !rows_cover_capture_bpp(width, height, pitch, w, h, step, bpp, rows.len()) {
        return None;
    }
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[step.saturating_mul(y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let off = step.saturating_mul(x).min(width as usize - 1) * bpp;
            match encoding {
                PixelEncoding::Rgba8 => raw.extend_from_slice(&row[off..off + 3]),
                PixelEncoding::Bgra8 => raw.extend([row[off + 2], row[off + 1], row[off]]),
                PixelEncoding::Rgb10A2Pq => {
                    let word = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                    raw.extend(hdr10_pq_to_srgb(word));
                }
                PixelEncoding::Rgb10A2Sdr => {
                    let word =
                        u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                    raw.extend(rgb10a2_g22_to_srgb(word));
                }
                PixelEncoding::Rgba16F => {
                    let ch = |i: usize| {
                        let bits = u16::from_le_bytes([row[off + i * 2], row[off + i * 2 + 1]]);
                        f16_to_f32(bits)
                    };
                    raw.extend(linear_to_srgb([ch(0), ch(1), ch(2)]));
                }
            }
        }
    }
    Some((w, h, raw))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

fn hdr10_pq_to_srgb(word: u32) -> [u8; 3] {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 32.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    const SDR_WHITE_NITS: f32 = 203.0;

    let pq_to_sdr = |code: u32| -> f32 {
        let pq = (code as f32 / 1023.0).clamp(0.0, 1.0);
        let p = pq.powf(1.0 / M2);
        let num = (p - C1).max(0.0);
        let den = (C2 - C3 * p).max(1e-6);
        (num / den).powf(1.0 / M1) * (10000.0 / SDR_WHITE_NITS)
    };
    let r20 = pq_to_sdr(word & 0x3ff);
    let g20 = pq_to_sdr((word >> 10) & 0x3ff);
    let b20 = pq_to_sdr((word >> 20) & 0x3ff);

    // BT.2020 -> Rec.709 linear matrix
    let r709 = 1.6605 * r20 - 0.5876 * g20 - 0.0728 * b20;
    let g709 = -0.1246 * r20 + 1.1329 * g20 - 0.0083 * b20;
    let b709 = -0.0182 * r20 - 0.1006 * g20 + 1.1187 * b20;
    linear_to_srgb([r709, g709, b709])
}

fn rgb10a2_g22_to_srgb(word: u32) -> [u8; 3] {
    let channel = |shift: u32| {
        let encoded = ((word >> shift) & 0x3ff) as f32 / 1023.0;
        let linear = encoded.powf(2.2);
        let srgb = if linear <= 0.0031308 {
            12.92 * linear
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0).round().clamp(0.0, 255.0) as u8
    };
    [channel(0), channel(10), channel(20)]
}

fn linear_to_srgb(rgb: [f32; 3]) -> [u8; 3] {
    rgb.map(|c| {
        let x = if c.is_finite() { c.max(0.0) } else { 0.0 };
        let mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
        let srgb = if mapped <= 0.0031308 {
            12.92 * mapped
        } else {
            1.055 * mapped.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0).round().clamp(0.0, 255.0) as u8
    })
}

struct CaptureFrame<'a> {
    width: u32,
    height: u32,
    pitch: usize,
    bgra: bool,
    rows: &'a [u8],
}

struct CapturePolicy<'a> {
    full: bool,
    max_full_raw_bytes: usize,
    budget: &'a WriterBudget,
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size (full with
/// [`full_size`]). Enforces the in-flight thread and memory caps before
/// constructing scanline rows; compression and disk I/O run on a thread of
/// their own (on the submitting thread that was 18% of its time with every
/// 8th frame saved: a run's profile).
#[cfg(feature = "diagnostics")]
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    save_as_with(
        folder,
        name,
        CaptureFrame {
            width,
            height,
            pitch,
            bgra,
            rows,
        },
        CapturePolicy {
            full: full_size(),
            max_full_raw_bytes: MAX_FULL_RAW_BYTES,
            budget: &WRITER_BUDGET,
        },
        png_rows,
        |write| {
            std::thread::Builder::new()
                .name("capture".into())
                .spawn(write)
                .map(|_| ())
        },
    );
}

fn save_as_with<'a>(
    folder: &std::path::Path,
    name: &str,
    frame: CaptureFrame<'_>,
    policy: CapturePolicy<'a>,
    build_rows: impl FnOnce(u32, u32, usize, bool, &[u8], bool) -> Option<(u32, u32, Vec<u8>)>,
    spawn: impl FnOnce(Box<dyn FnOnce() + Send + 'a>) -> std::io::Result<()>,
) -> bool {
    let Some(plan) = resolve_capture_plan(
        frame.width,
        frame.height,
        policy.full,
        policy.max_full_raw_bytes,
        policy.budget.max_bytes,
    ) else {
        return false;
    };
    if !rows_cover_capture(
        frame.width,
        frame.height,
        frame.pitch,
        plan.width,
        plan.height,
        plan.step,
        frame.rows.len(),
    ) {
        warn_once!(
            name,
            width = frame.width,
            height = frame.height,
            pitch = frame.pitch,
            rows_len = frame.rows.len(),
            "capture: picture rows truncated; skipping capture (said once)"
        );
        return false;
    }
    let Some(permit) = policy.budget.try_reserve(plan.raw_bytes) else {
        warn_once!(
            name,
            width = plan.width,
            height = plan.height,
            raw_bytes = plan.raw_bytes,
            "capture: writer saturated; skipping capture (said once)"
        );
        return false;
    };
    let Some((w, h, raw)) = build_rows(
        frame.width,
        frame.height,
        frame.pitch,
        frame.bgra,
        frame.rows,
        plan.full,
    ) else {
        return false;
    };
    let path = folder.join(format!("{name}.png"));
    let write = Box::new(move || {
        let _permit = permit;
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = Vec::new();
        header.extend(w.to_be_bytes());
        header.extend(h.to_be_bytes());
        header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
        chunk(&mut png, b"IHDR", &header);
        let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
        debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        chunk(&mut png, b"IDAT", idat);
        chunk(&mut png, b"IEND", &[]);
        match std::fs::write(&path, png) {
            Ok(()) => tracing::trace!(path = %path.display(), "capture: picture saved"),
            Err(e) => tracing::warn!(error = %e, path = %path.display(), "capture: picture not saved"),
        }
    });
    if let Err(e) = spawn(write) {
        tracing::warn!(error = %e, "capture: picture not saved; no thread for it");
        return false;
    }
    true
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_of(device, list, texture, 0)
}

/// As [`read_back`], of subresource `sub` (the stencil plane of a
/// one-level, one-slice depth-stencil texture is subresource 1).
fn read_back_of(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            sub,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`] as an 8-bit sRGB PNG, converting supported back-buffer formats.
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let Some(encoding) =
        PixelEncoding::from_dxgi(f.Format, crate::hdr::hdr_active())
    else {
        tracing::warn!(format = f.Format.0, "capture: picture not saved; unsupported colour format");
        return;
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        let Some(folder) = folder() else {
            buffer.Unmap(0, None);
            return;
        };
        save_as_with(
            folder,
            &format!("frame-{frame}"),
            CaptureFrame {
                width: f.Width,
                height: f.Height,
                pitch: f.RowPitch as usize,
                bgra: false,
                rows,
            },
            CapturePolicy {
                full: full_size(),
                max_full_raw_bytes: MAX_FULL_RAW_BYTES,
                budget: &WRITER_BUDGET,
            },
            |w, h, p, _, r, full| png_rows_encoded(w, h, p, encoding, r, full),
            |write| {
                std::thread::Builder::new()
                    .name("capture".into())
                    .spawn(write)
                    .map(|_| ())
            },
        );
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
/// Title textures a dumped frame ([`dumped`]) renders to or writes, in
/// first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

/// Whether the targets, cells and bytes of what is recorded now (`window`:
/// the frame the next present shows) are dumped: a capture asked for on
/// demand ([`key`], the file `now`), or with `LARP_DUMP_TARGETS` on
/// every captured frame ([`recorded`]).
#[cfg(feature = "diagnostics")]
fn dumped(window: u64) -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read `LARP_DUMP_TARGETS` first: behind `||` (and behind `recorded`
    // and `folder`) it was never read -- and never warned on an unknown
    // word -- while no frame was recorded, no folder was set, or a frame
    // was asked for on demand.
    let all = *ALL.get_or_init(|| larp_core::switch::on("LARP_DUMP_TARGETS"));
    // `recorded` first: its `listed` is what finds the file.
    recorded(window).is_some_and(|frame| folder().is_some() && (on_demand(frame) || all))
}

#[cfg(feature = "diagnostics")]
/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() || !dumped(crate::queue::presented() + 1) {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

#[cfg(feature = "diagnostics")]
/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        dump_one(host, copy, frame, i, *resource as crate::object::This, &d);
    }
    #[cfg(feature = "diagnostics")]
    dump_cells(frame);
    #[cfg(feature = "diagnostics")]
    dump_bytes(frame);
}

/// One entry of `LARP_DUMP_DRAW_BYTES`: a shader hash (a prefix of it)
/// and the views to read at an offset another view's word gives.
#[cfg(feature = "diagnostics")]
pub(crate) struct BytesWanted {
    pub(crate) hash: String,
    pub(crate) follows: Vec<Follow>,
}

/// `target@source.word[>>shift][&mask][*scale][#len][^count/stride]`: `len`
/// bytes (64 unless given) of view `target` from byte `((value >> shift) &
/// mask) * scale`, `value` being the 32-bit word number `word` of view
/// `source` in title memory when the draw is recorded. Views are named as
/// in the op record (`s1+8`, `root3`, `u8`). With `^count/stride`, the same
/// for each of `count` elements of `source`, `stride` bytes apart (element
/// `e`'s word at byte `e * stride + word * 4`).
///
/// Target `slot` (`slot@source.word...`, `#len` unused): instead of bytes,
/// what the view heap's slot at that index holds on the host
/// (`HostHeap::describe_pick`), each distinct index once with the elements
/// that name it.
///
/// With `pick`, written `heap@u<index>&<slot mask>>><shift>&<element
/// mask>*scale#len`: the buffer view at the view heap's slot `value & slot
/// mask`, `value` being user data `index`, from byte `((value >> shift) &
/// element mask) * scale` (a list a program picks from the heap by a
/// packed word).
#[cfg(feature = "diagnostics")]
pub(crate) struct Follow {
    pub(crate) target: String,
    pub(crate) source: String,
    pub(crate) word: u64,
    pub(crate) shift: u32,
    pub(crate) mask: u64,
    pub(crate) scale: u64,
    pub(crate) len: u64,
    /// Elements of `source` and the bytes between them (1, 0 unless given).
    pub(crate) count: u64,
    pub(crate) stride: u64,
    pub(crate) pick: Option<Pick>,
}

/// The most elements one follow repeats over.
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_ELEMENTS: u64 = 1 << 16;

/// The heap pick of a [`Follow`]: the user data's index, the mask that
/// gives the heap slot, and the shift and mask that give the element.
#[cfg(feature = "diagnostics")]
pub(crate) struct Pick {
    pub(crate) user: u32,
    pub(crate) slot_mask: u64,
    pub(crate) shift: u32,
    pub(crate) element_mask: u64,
}

/// The most bytes one follow reads, over all its elements (a ring of
/// records: the sea's patch records are 361,200 bytes, its 496-byte
/// entries at s1+32 719,200).
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_MOST: u64 = 1 << 20;

/// `LARP_DUMP_DRAW_BYTES=<hash>[:<follow>...][,...]`, parsed once.
#[cfg(feature = "diagnostics")]
fn bytes_switch() -> &'static [BytesWanted] {
    static WANTED: std::sync::OnceLock<Vec<BytesWanted>> = std::sync::OnceLock::new();
    WANTED.get_or_init(|| {
        let text = std::env::var("LARP_DUMP_DRAW_BYTES").unwrap_or_default();
        let view = |v: &str| {
            let number = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
            v.strip_prefix("root").is_some_and(number)
                || v.strip_prefix('u').is_some_and(number)
                || v.strip_prefix('s').and_then(|r| r.split_once('+')).is_some_and(|(a, b)| number(a) && number(b))
        };
        let follow = |f: &str| -> Option<Follow> {
            let (f, count, stride) = match f.split_once('^') {
                Some((f, repeat)) => {
                    let (count, stride) = repeat.split_once('/')?;
                    let count = count.parse::<u64>().ok().filter(|&c| c != 0)?.min(FOLLOW_ELEMENTS);
                    (f, count, stride.parse::<u64>().ok()?)
                }
                None => (f, 1, 0),
            };
            let (f, len) = match f.split_once('#') {
                Some((f, len)) => (f, len.parse::<u64>().ok().filter(|&l| l != 0)?.min(FOLLOW_MOST)),
                None => (f, 64),
            };
            let (target, rest) = f.split_once('@')?;
            if target == "heap" {
                let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
                let (user, rest) = rest.strip_prefix('u')?.split_once('&')?;
                let (slot_mask, rest) = rest.split_once(">>")?;
                let (shift, element_mask) = rest.split_once('&')?;
                if count != 1 {
                    return None;
                }
                return Some(Follow {
                    target: target.to_owned(),
                    source: format!("u{user}"),
                    word: 0,
                    shift: 0,
                    mask: u64::from(u32::MAX),
                    scale: scale.parse().ok()?,
                    len,
                    count,
                    stride,
                    pick: Some(Pick {
                        user: user.parse().ok()?,
                        slot_mask: slot_mask.parse().ok()?,
                        shift: shift.parse().ok().filter(|&s| s < 32)?,
                        element_mask: element_mask.parse().ok()?,
                    }),
                });
            }
            let (source, rest) = rest.rsplit_once('.')?;
            let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
            let (rest, mask) = match rest.split_once('&') {
                Some((rest, mask)) => (rest, mask.parse().ok()?),
                None => (rest, u64::from(u32::MAX)),
            };
            let (word, shift) = match rest.split_once(">>") {
                Some((word, shift)) => (word, shift.parse().ok().filter(|&s| s < 32)?),
                None => (rest, 0),
            };
            let follow = Follow {
                target: target.to_owned(),
                source: source.to_owned(),
                word: word.parse().ok()?,
                shift,
                mask,
                scale: scale.parse().ok()?,
                len,
                count,
                stride,
                pick: None,
            };
            ((target == "slot" || view(target)) && view(source)).then_some(follow)
        };
        let mut out = Vec::new();
        for entry in text.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let mut parts = entry.split(':');
            let hash = parts.next().unwrap_or_default().to_ascii_lowercase();
            let mut follows = Vec::new();
            for f in parts {
                match follow(f) {
                    Some(f) => follows.push(f),
                    None => tracing::warn!(
                        entry,
                        follow = f,
                        "LARP_DUMP_DRAW_BYTES: a follow is \
                         <view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>], \
                         views s<slot>+<dword>, root<slot> or u<index>, or \
                         heap@u<index>&<slot mask>>><shift>&<element mask>[*<scale>][#<bytes>] (numbers decimal); \
                         this one is left out"
                    ),
                }
            }
            out.push(BytesWanted { hash, follows });
        }
        if !out.is_empty() {
            tracing::debug!(
                programs = out.len(),
                "LARP_DUMP_DRAW_BYTES: in dumped frames, the draws of these programs get the first bytes of each \
                 buffer they read, host copy and title memory, in frame-<n>-bytes.txt"
            );
        }
        out
    })
}

/// The entries of `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are
/// dumped; `None` otherwise (and always with the switch unset).
#[cfg(feature = "diagnostics")]
pub(crate) fn bytes_wanted() -> Option<&'static [BytesWanted]> {
    let wanted = bytes_switch();
    (!wanted.is_empty() && dumped(crate::queue::presented() + 1)).then_some(wanted)
}

/// Bytes read of a view, at most: a pass's whole block of constants (the
/// exposure programs' is 1392 bytes, its switches from byte 0x3f0 on).
#[cfg(feature = "diagnostics")]
pub(crate) const BYTES_SLOT: u64 = 2048;
/// Slots of the readback buffer of [`draw_bytes`] (8 MiB).
#[cfg(feature = "diagnostics")]
const BYTES_SLOTS: u64 = 1 << 12;

/// A view [`draw_bytes`] is to read: its name and kind (`s1+8 srv`), the
/// title address and the bytes to read there (at most [`BYTES_SLOT`]),
/// what else to say of it, and where the host holds the bytes (buffer,
/// offset, what the buffer is, the bytes of the view's memory it holds
/// from there) or why that is not read.
#[cfg(feature = "diagnostics")]
pub(crate) struct ByteView {
    pub(crate) label: String,
    pub(crate) address: u64,
    pub(crate) len: u64,
    pub(crate) note: String,
    pub(crate) host: Result<(ID3D12Resource, u64, String, u64), String>,
}

/// A view as read: the title's bytes (none: unreadable), and the host's
/// slot and bytes copied there with what the buffer is, or why not.
#[cfg(feature = "diagnostics")]
struct ByteRead {
    label: String,
    address: u64,
    len: u64,
    note: String,
    title: Option<Vec<u8>>,
    host: Result<(u64, u64, String), String>,
}

/// The draws of the named programs in the dumped frames.
#[cfg(feature = "diagnostics")]
struct Bytes {
    buffer: ID3D12Resource,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the stage,
    /// lines that are not views, its views.
    draws: Vec<(u64, u64, String, Vec<String>, Vec<ByteRead>)>,
    /// Views whose host bytes were not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static BYTE_READS: std::sync::Mutex<Option<Bytes>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_DRAW_BYTES`, before a draw (line `op` of the frame's
/// operations) of `stage`: reads each of `views` in title memory now, and
/// records on `list` copies of the host's bytes into the readback buffer,
/// for `frame-<n>-bytes.txt` ([`dump_bytes`]). `notes`: lines to print
/// with the draw.
#[cfg(feature = "diagnostics")]
pub(crate) fn draw_bytes(
    list: &crate::host::HostList,
    op: u64,
    stage: String,
    notes: Vec<String>,
    views: Vec<ByteView>,
) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES_SLOT * BYTES_SLOTS,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        let Some(host) = crate::host::host() else { return };
        // SAFETY: plain creation.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        let Some(buffer) = buffer.filter(|_| made.is_ok()) else {
            tracing::warn!("LARP_DUMP_DRAW_BYTES: the readback buffer could not be made");
            return;
        };
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        *guard = Some(Bytes { buffer, next: 0, draws: Vec::new(), full: 0 });
    }
    let Some(bytes) = guard.as_mut() else { return };
    let mut barrier = false;
    let mut reads = Vec::with_capacity(views.len());
    for v in views {
        let len = v.len.min(BYTES_SLOT);
        let mut title = vec![0u8; len as usize];
        let title = (v.address != 0 && crate::host::read_title(v.address as *const u8, &mut title)).then_some(title);
        let host = v.host.and_then(|(buffer, offset, what, held)| {
            // SAFETY: a live resource.
            let width = unsafe { buffer.GetDesc() }.Width;
            // No further than the buffer, nor than what it holds of the
            // view's memory (past that are another copy's bytes).
            let n = len.min(width.saturating_sub(offset)).min(held);
            if n == 0 {
                return Err(format!("{what}: offset {offset:#x} past its end ({width:#x}), or nothing held there"));
            }
            if bytes.next >= BYTES_SLOTS {
                bytes.full += 1;
                return Err(format!("{what}: no room left in the readback buffer"));
            }
            let slot = bytes.next;
            bytes.next += 1;
            // What shaders of the list wrote before, first.
            if !barrier {
                crate::barriers::wait(list, crate::barriers::Wait::Dump);
                barrier = true;
            }
            // SAFETY: an open list; both buffers live, the ranges inside
            // them (cut above).
            unsafe { list.list.CopyBufferRegion(&bytes.buffer, slot * BYTES_SLOT, &buffer, offset, n) };
            Ok((slot, n, format!("{what}+{offset:#x}")))
        });
        reads.push(ByteRead { label: v.label, address: v.address, len, note: v.note, title, host });
    }
    bytes.draws.push((frame, op, stage, notes, reads));
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-bytes.txt`, per draw [`draw_bytes`] noted (by its line in
/// `frame-<n>-ops.txt`) each view's bytes in title memory and in the host's
/// copy, marked where the two differ, and logs the counts.
#[cfg(feature = "diagnostics")]
fn dump_bytes(frame: u64) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(bytes), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mut mine, later): (Vec<_>, Vec<_>) = bytes.draws.drain(..).partition(|d| d.0 <= frame);
    bytes.draws = later;
    let full = std::mem::take(&mut bytes.full);
    let used = bytes.next;
    if bytes.draws.is_empty() {
        bytes.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    mine.sort_by_key(|d| d.1);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    let host: &[u8] = unsafe {
        if bytes.buffer.Map(0, None, Some(&mut data)).is_err() {
            tracing::warn!(frame, "LARP_DUMP_DRAW_BYTES: the readback buffer could not be mapped");
            return;
        }
        std::slice::from_raw_parts(data.cast::<u8>(), (BYTES_SLOT * used) as usize)
    };
    let words = |b: &[u8]| {
        let mut s = String::new();
        for w in b.chunks(4) {
            match <[u8; 4]>::try_from(w) {
                Ok(w) => {
                    let _ = write!(s, " {:08x}", u32::from_le_bytes(w));
                }
                Err(_) => {
                    s.push(' ');
                    for byte in w {
                        let _ = write!(s, "{byte:02x}");
                    }
                }
            }
        }
        s
    };
    let (mut views, mut unread, mut untitled, mut differ) = (0u64, 0u64, 0u64, 0u64);
    let mut text = String::new();
    for (_, op, stage, notes, reads) in &mine {
        let _ = writeln!(text, "op {op} stage {stage}");
        for n in notes {
            let _ = writeln!(text, "  {n}");
        }
        for r in reads {
            views += 1;
            let ours = r.host.as_ref().ok().map(|&(slot, n, _)| {
                let at = (slot * BYTES_SLOT) as usize;
                &host[at..at + n as usize]
            });
            let _ = write!(text, "  {} {:#x} {} bytes", r.label, r.address, r.len);
            if !r.note.is_empty() {
                let _ = write!(text, " ({})", r.note);
            }
            match (&r.title, ours, &r.host) {
                (Some(title), Some(ours), Ok((_, _, what))) => {
                    let common = title.len().min(ours.len());
                    let different = (0..common).filter(|&i| title[i] != ours[i]).count();
                    if different == 0 {
                        let cut = if ours.len() < title.len() { " (host cut at the end of what it holds)" } else { "" };
                        let _ = writeln!(text, " host {what}: same{cut}\n    both {}", words(title));
                    } else {
                        differ += 1;
                        let _ = writeln!(
                            text,
                            " host {what}: DIFFERS ({different} of {common} bytes)\n    title{}\n    host {}",
                            words(title),
                            words(ours)
                        );
                    }
                }
                (title, ours, host) => {
                    let host_what = match host {
                        Ok((_, _, what)) => format!("host {what}"),
                        Err(why) => {
                            unread += 1;
                            format!("host not read: {why}")
                        }
                    };
                    if title.is_none() {
                        untitled += 1;
                    }
                    let _ = writeln!(text, " {host_what}; title {}", if title.is_some() { "read" } else { "unreadable" });
                    if let Some(title) = title {
                        let _ = writeln!(text, "    title{}", words(title));
                    }
                    if let Some(ours) = ours {
                        let _ = writeln!(text, "    host {}", words(ours));
                    }
                }
            }
        }
    }
    // SAFETY: mapped above.
    unsafe { bytes.buffer.Unmap(0, None) };
    let draws = mine.len();
    tracing::debug!(
        frame,
        draws,
        views,
        host_not_read = unread,
        title_unreadable = untitled,
        differ,
        no_room = full,
        "draw bytes (LARP_DUMP_DRAW_BYTES): draws and views recorded, views whose host bytes could not be read, \
         whose title bytes could not, and whose two copies differ"
    );
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-bytes.txt"))) else { return };
    let _ = writeln!(
        file,
        "draw bytes (LARP_DUMP_DRAW_BYTES): per draw (its line in frame-{frame}-ops.txt), the first bytes of each \
         buffer its program reads: title memory when the draw was recorded, the host copy read back on the draw's \
         list before it; words are 32-bit little-endian. The host copy is the one the layer's lookup gives now: a \
         host slot made earlier from another copy, or left null, is not seen here. A `slot@` line says what the host's \
         view heap slot at an index the title's words give holds when the draw is recorded (NULL: no resource, reads \
         zeros); slots waiting for a texture's host copy are made later, at submission\n{draws} draws, {views} views, {unread} host not read, \
         {untitled} title unreadable, {differ} differ, {full} not read for want of room"
    );
    let _ = file.write_all(text.as_bytes());
}

/// The grid [`probe_cells`] reads: cells across and down. Cell `i` is the
/// pixel at ((2 (i mod 8) + 1) width / 16, (2 (i / 8) + 1) height / 12).
#[cfg(feature = "diagnostics")]
const CELLS: (u32, u32) = (8, 6);
/// Pixels the readback buffer of [`probe_cells`] holds (512 bytes each).
#[cfg(feature = "diagnostics")]
const CELL_SLOTS: u64 = 1 << 20;

/// What the draws of the dumped frames did to a grid of pixels of their
/// first target.
#[cfg(feature = "diagnostics")]
struct Cells {
    buffer: ID3D12Resource,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the target,
    /// the grid's first slot before the draw and after it.
    draws: Vec<(u64, u64, usize, u64, u64)>,
    /// Draws not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static CELL_READS: std::sync::Mutex<Option<Cells>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_TARGETS`, in a listed frame: records copies of a grid
/// of pixels of `texture` (a bound render target of 8-bit colour, level 0)
/// into the readback buffer, and gives the grid's first slot. Called before
/// and after a draw, the two say which of the grid's pixels the draw
/// changed ([`cells_of_draw`]): the draw that put something where nothing
/// should be is then named in `frame-<n>-cells.txt`.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_cells(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) -> Option<u64> {
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91)
        || d.SampleDesc.Count != 1
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Width < 64
        || d.Height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SLOT * CELL_SLOTS,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                crate::host::host()?
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .ok()?;
            }
            crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, buffer.as_ref()?);
            *cells = Some(Cells { buffer: buffer?, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer.clone(), cells.next - n)
    };
    const RENDER_TARGET: u32 = 0x4;
    // The target is bound, so in the render target layout.
    let [read, back] = crate::barriers::read_first(texture, RENDER_TARGET, false)?;
    // SAFETY: an open list; locations naming live resources.
    unsafe {
        crate::barriers::record_textures(list, &[read]);
        for i in 0..CELLS.0 * CELLS.1 {
            let (x, y) = (
                (2 * (i % CELLS.0) + 1) * d.Width as u32 / (2 * CELLS.0),
                (2 * (i / CELLS.0) + 1) * d.Height / (2 * CELLS.1),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * (base + u64::from(i)),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let pixel = D3D12_BOX { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        crate::barriers::record_textures(list, &[back]);
    }
    Some(base)
}

/// Notes a draw (line `op` of the frame's operations) into `target` whose
/// grid was read into the slots from `before` and, after it, from `after`.
#[cfg(feature = "diagnostics")]
pub(crate) fn cells_of_draw(op: u64, target: usize, before: u64, after: u64) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if let Some(cells) = CELL_READS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        cells.draws.push((frame, op, target, before, after));
    }
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-cells.txt`, one line per draw that changed a pixel of the
/// grid (its line in `frame-<n>-ops.txt`, the target, each changed cell as
/// `cell:before>after`, bytes in memory order).
#[cfg(feature = "diagnostics")]
fn dump_cells(frame: u64) {
    use std::io::Write;
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    unsafe {
        if cells.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * used) as usize);
        let at = |slot: u64| {
            let o = (SLOT * slot) as usize;
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let _ = writeln!(
            file,
            "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
            CELLS.0,
            CELLS.1,
            mine.len(),
            full
        );
        for &(_, op, target, before, after) in &mine {
            let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
                .filter(|&i| at(before + i) != at(after + i))
                .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
                .collect();
            if !changed.is_empty() {
                let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
            }
        }
        cells.buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
fn dump_one(
    host: &crate::host::Host,
    copy: &crate::resource::HostTexture,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let texture = &copy.texture;
    // Every submission has run: the texture is in the layouts they left,
    // and the dump's list takes it to where a copy reads it and back.
    let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_COPY_SOURCE);
    let read = {
        crate::barriers::record_textures(&list.list, &there);
        let read = read_back(&host.device, &list.list, texture);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        crate::barriers::record_textures(&list.list, &back);
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let at = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::debug!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "capture: a 24-bit depth plane's values (value, texels)");
        }
        if let Some(rgba) = to_rgba(f.Format.0 as u32, f.Width as usize, f.Height as usize, pitch, rows) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba);
        } else {
            tracing::debug!(format = f.Format.0, ?resource, "capture: a target not dumped, for its format");
        }
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::debug!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "capture: a stencil plane's values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

#[cfg(feature = "diagnostics")]
/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

#[cfg(feature = "diagnostics")]
/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        // B5G6R5, B5G5R5A1 and B4G4R4A4 store blue in the low bits.
        85 | 86 | 115 => {
            let (rb_bits, green_bits) = match format {
                85 => (5, 6),
                86 => (5, 5),
                _ => (4, 4),
            };
            let unorm8 = |value: u16, bits: u32| {
                let max = (1u16 << bits) - 1;
                (((value & max) * 255 + max / 2) / max) as u8
            };
            for y in 0..h {
                for x in 0..w {
                    let word = u16_at(px(x, y, 2), 0);
                    out.extend([
                        unorm8(word >> (rb_bits + green_bits), rb_bits),
                        unorm8(word >> rb_bits, green_bits),
                        unorm8(word, rb_bits),
                        255,
                    ]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    // Texels with a channel that is no number, and with an infinite one:
    // the range and the share above leave them out, and the picture shows
    // them white.
    let share = |of: fn(&f32) -> bool| {
        values.iter().filter(|v| v.iter().any(of)).count() as f32 * 100.0 / values.len().max(1) as f32
    };
    let (nan_percent, infinite_percent) = (share(|c| c.is_nan()), share(|c| c.is_infinite()));
    tracing::debug!(format, low, high, nonzero_percent, nan_percent, infinite_percent, "capture: a target's values");
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::debug!(format, x, y, ?texel, "capture: a target's texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::debug!(format, nonzero_bits_percent, packed_high, "capture: a target's values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::debug!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "capture: a target's values as words"
        );
    }
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        // What is no number is shown in a colour no scaled value takes
        // beside its neighbours: magenta for a texel with a NaN, cyan for
        // one with an infinity.
        if v.iter().any(|c| c.is_nan()) {
            out.extend([255, 0, 255, 255]);
            continue;
        }
        if v.iter().any(|c| c.is_infinite()) {
            out.extend([0, 255, 255, 255]);
            continue;
        }
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

#[cfg(feature = "diagnostics")]
/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
#[cfg(feature = "diagnostics")]
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

#[cfg(feature = "diagnostics")]
/// Whether [`probe`] may copy from a resource: a single-sampled,
/// non-degenerate TEXTURE2D of one of the 8-bit colour formats the grid's
/// 256-byte footprints name. The guards [`probe_cells`] applies before it
/// copies a pixel box: a multisampled, 3D or volume resource, or one under
/// 64 pixels on a side, is a validation error (device removal on strict
/// drivers) at `CopyTextureRegion`.
fn probeable(format: i32, samples: u32, dimension: i32, width: u64, height: u64) -> bool {
    matches!(format, 27..=29 | 87 | 90 | 91)
        && samples == 1
        && dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0
        && width >= 64
        && height >= 64
}

#[cfg(feature = "diagnostics")]
/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !probeable(d.Format.0, d.SampleDesc.Count, d.Dimension.0, d.Width, d.Height as u64) {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

#[cfg(feature = "diagnostics")]
/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

#[cfg(feature = "diagnostics")]
/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

#[cfg(all(test, feature = "diagnostics"))]
mod packed_bgr_tests {
    #[test]
    fn packed_bgr_targets_preserve_color_and_skip_row_padding() {
        // Each 2x2 target has red, green, blue and a mixed color. The first
        // row has a padding word, and alpha bits do not affect the RGB dump.
        for (format, words, mixed) in [
            (85, [0xf800u16, 0x07e0, 0x001f, 0x8408], [132, 130, 66, 255]),
            (86, [0x7c00, 0x03e0, 0x801f, 0xc208], [132, 132, 66, 255]),
            (115, [0x0f00, 0x00f0, 0xf00f, 0xf841], [136, 68, 17, 255]),
        ] {
            let [red, green, blue, blend] = words;
            let rows = [red, green, 0xcafe, blue, blend]
                .map(u16::to_le_bytes)
                .concat();
            let expected = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], mixed].concat();
            assert_eq!(
                super::to_rgba(format, 2, 2, 6, &rows),
                Some(expected),
                "format {format}"
            );
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod probe_shape_tests {
    use super::probeable;

    const TEXTURE2D: i32 = 3;
    const TEXTURE1D: i32 = 2;
    const TEXTURE3D: i32 = 4;

    #[test]
    fn probe_rejects_shapes_copy_texture_region_cannot_read() {
        // Multisampled (SampleDesc.Count > 1).
        assert!(!probeable(27, 2, TEXTURE2D, 1920, 1080), "2x MSAA target");
        assert!(!probeable(27, 4, TEXTURE2D, 1920, 1080), "4x MSAA target");
        // Non-TEXTURE2D.
        assert!(!probeable(27, 1, TEXTURE1D, 1920, 1080), "1D texture");
        assert!(!probeable(27, 1, TEXTURE3D, 1920, 1080), "3D texture");
        assert!(!probeable(27, 1, 0, 1920, 1080), "buffer");
        // Degenerate extents (the pixel box would fall outside).
        assert!(!probeable(27, 1, TEXTURE2D, 63, 1080), "width 63");
        assert!(!probeable(27, 1, TEXTURE2D, 1920, 0), "height 0");
        assert!(!probeable(27, 1, TEXTURE2D, 0, 0), "zero-sized");
        // Formats outside the 8-bit colour set the footprints name.
        assert!(!probeable(0, 1, TEXTURE2D, 1920, 1080), "R32G32B32A32_FLOAT");
    }

    #[test]
    fn probe_still_accepts_single_sampled_texture2d_targets() {
        // The formats the pre-fix check accepted, single-sampled and at
        // least 64 on a side: still probed.
        for format in [27i32, 28, 29, 87, 90, 91] {
            assert!(probeable(format, 1, TEXTURE2D, 1920, 1080), "format {format}");
            assert!(probeable(format, 1, TEXTURE2D, 64, 64), "format {format} at 64x64");
        }
    }
}

#[cfg(test)]
mod png_tests {
    use super::{
        CaptureFrame, CapturePlan, CapturePolicy, MAX_FULL_RAW_BYTES, MAX_IN_FLIGHT_RAW_BYTES,
        WriterBudget, full_size, png_rows, raw_byte_len, resolve_capture_plan, save_as_with,
        saved_size, take_warn_once,
    };
    use std::path::Path;
    use std::sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}};

    /// A picture `width`x`height` read back with `pitch`-byte rows (the
    /// padding 0xee): pixel (x, y) is B = 10y + x, G = 100 + 10y + x,
    /// R = 200 + 10y + x, A = 255.
    fn picture(width: usize, height: usize, pitch: usize) -> Vec<u8> {
        let mut rows = vec![0xee; pitch * height];
        for y in 0..height {
            for x in 0..width {
                let v = (10 * y + x) as u8;
                rows[y * pitch + x * 4..][..4].copy_from_slice(&[v, 100 + v, 200 + v, 255]);
            }
        }
        rows
    }

    fn run_isolated_test(exact_test: &str, envs: &[(&str, Option<&str>)], label: &str) {
        use std::io::{Read, Write};
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        const CHILD_TIMEOUT: Duration = Duration::from_secs(20);
        const POLL_INTERVAL: Duration = Duration::from_millis(10);

        fn drain_pipe(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Err(err) = pipe.read_to_end(&mut buf) {
                    let _ = writeln!(buf, "<pipe read error: {err}>");
                }
                buf
            })
        }

        let mut command = Command::new(std::env::current_exe().expect("this test binary"));
        command
            .args(["--exact", exact_test, "--test-threads=1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for &(key, value) in envs {
            match value {
                Some(v) => {
                    command.env(key, v);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }
        let mut child = command.spawn().expect("test binary started");
        let stdout_handle = drain_pipe(child.stdout.take().expect("piped child stdout"));
        let stderr_handle = drain_pipe(child.stderr.take().expect("piped child stderr"));

        let deadline = Instant::now() + CHILD_TIMEOUT;
        let status = loop {
            match child.try_wait().expect("poll isolated test child") {
                Some(status) => break Some(status),
                None if Instant::now() >= deadline => break None,
                None => std::thread::sleep(POLL_INTERVAL),
            }
        };

        let timeout_reap = if status.is_none() {
            let kill_res = child.kill();
            let wait_res = child.wait();
            Some((kill_res, wait_res))
        } else {
            None
        };

        let stdout = stdout_handle.join().unwrap_or_default();
        let stderr = stderr_handle.join().unwrap_or_default();
        let stdout_text = String::from_utf8_lossy(&stdout);
        let stderr_text = String::from_utf8_lossy(&stderr);
        let said = if stderr_text.is_empty() {
            stdout_text.into_owned()
        } else if stdout_text.is_empty() {
            stderr_text.into_owned()
        } else {
            format!("{stdout_text}\nstderr:\n{stderr_text}")
        };

        match status {
            Some(status) => assert!(
                status.success() && said.contains("1 passed;"),
                "{label} (status={status}):\n{said}"
            ),
            None => {
                let kind = format!("timed out after {CHILD_TIMEOUT:?} (reap={timeout_reap:?})");
                panic!("{label} {kind}:\n{said}");
            }
        }
    }

    fn run_switch_child(value: Option<&str>, expected: bool) {
        const EXPECT_VAR: &str = "TEST_LARP_CAPTURE_FULL_EXPECT";
        let expect = if expected { "on" } else { "off" };
        run_isolated_test(
            "capture::png_tests::capture_full_switch_follows_on_words",
            &[(EXPECT_VAR, Some(expect)), ("LARP_CAPTURE_FULL", value)],
            &format!("LARP_CAPTURE_FULL={value:?} expected {expected}"),
        );
    }

    #[test]
    fn capture_full_switch_follows_on_words() {
        const EXPECT_VAR: &str = "TEST_LARP_CAPTURE_FULL_EXPECT";
        if let Ok(expect) = std::env::var(EXPECT_VAR) {
            let want = match expect.as_str() {
                "on" => true,
                "off" => false,
                other => panic!("unexpected {EXPECT_VAR}={other:?}"),
            };
            assert_eq!(full_size(), want);
            return;
        }
        run_switch_child(None, false);
        for off in ["0", "off", "false"] {
            run_switch_child(Some(off), false);
        }
        for on in ["1", "on", "true"] {
            run_switch_child(Some(on), true);
        }
    }

    #[test]
    fn full_size_saves_every_source_pixel_in_place() {
        // Non-square, rows padded past the pixels: no resampling, no flip,
        // no row cut short, and the padding never read as a pixel.
        let (w, h, raw) = png_rows(3, 2, 16, true, &picture(3, 2, 16), true)
            .expect("valid 3x2 full capture");
        assert_eq!((w, h), (3, 2));
        #[rustfmt::skip]
        assert_eq!(raw, [
            0, 200, 100, 0, 201, 101, 1, 202, 102, 2,
            0, 210, 110, 10, 211, 111, 11, 212, 112, 12,
        ]);
        // RGBA rows are taken as they are.
        let (_, _, raw) = png_rows(3, 2, 16, false, &picture(3, 2, 16), true)
            .expect("valid 3x2 RGBA capture");
        assert_eq!(&raw[..4], &[0, 0, 100, 200]);
    }

    #[test]
    fn half_size_saves_the_even_pixels_of_the_even_rows() {
        let (w, h, raw) = png_rows(4, 4, 20, true, &picture(4, 4, 20), false)
            .expect("valid 4x4 half capture");
        assert_eq!((w, h), (2, 2));
        #[rustfmt::skip]
        assert_eq!(raw, [
            0, 200, 100, 0, 202, 102, 2,
            0, 220, 120, 20, 222, 122, 22,
        ]);
    }

    #[test]
    fn half_size_keeps_every_other_row_and_full_size_every_row() {
        assert_eq!(saved_size(2560, 1440, false), Some((1280, 720, 2)));
        assert_eq!(saved_size(2560, 1440, true), Some((2560, 1440, 1)));
        // An odd size and a one-pixel picture never save as zero.
        assert_eq!(saved_size(1, 1, false), Some((1, 1, 2)));
        assert_eq!(saved_size(2561, 1441, false), Some((1280, 720, 2)));
    }

    #[test]
    fn zero_dimensions_are_rejected_without_clamping_or_underflow() {
        assert_eq!(saved_size(0, 1440, false), None);
        assert_eq!(saved_size(0, 1440, true), None);
        assert_eq!(saved_size(2560, 0, false), None);
        assert_eq!(saved_size(2560, 0, true), None);
        assert_eq!(saved_size(0, 0, false), None);
        assert_eq!(saved_size(0, 0, true), None);

        assert_eq!(png_rows(0, 4, 16, true, &[], false), None);
        assert_eq!(png_rows(0, 4, 16, true, &[], true), None);
        assert_eq!(png_rows(4, 0, 16, true, &[], false), None);
        assert_eq!(png_rows(4, 0, 16, true, &[], true), None);
        assert_eq!(png_rows(0, 0, 0, false, &[], true), None);
    }

    #[test]
    fn raw_byte_capacity_and_png_rows_reject_overflow_and_short_buffers() {
        assert_eq!(raw_byte_len(1920, 1080), Some((1920 * 3 + 1) * 1080));
        assert_eq!(raw_byte_len(u32::MAX, u32::MAX), None);
        assert_eq!(raw_byte_len(1 << 31, 1 << 31), None);

        assert_eq!(png_rows(u32::MAX, u32::MAX, 4, true, &[], true), None);
        assert_eq!(png_rows(u32::MAX, 1, 4, true, &[], true), None);
        assert_eq!(png_rows(4, 4, 16, true, &[0u8; 4], true), None);
    }

    #[test]
    fn oversized_full_capture_falls_back_to_half_size_and_respects_budget() {
        let qhd = resolve_capture_plan(
            2560,
            1440,
            true,
            MAX_FULL_RAW_BYTES,
            MAX_IN_FLIGHT_RAW_BYTES,
        );
        assert_eq!(
            qhd,
            Some(CapturePlan {
                width: 2560,
                height: 1440,
                step: 1,
                raw_bytes: (2560 * 3 + 1) * 1440,
                full: true,
            })
        );

        // 5K full exceeds 32 MiB raw cap, so it falls back to half size (2560x1440).
        let five_k = resolve_capture_plan(
            5120,
            2880,
            true,
            MAX_FULL_RAW_BYTES,
            MAX_IN_FLIGHT_RAW_BYTES,
        );
        assert_eq!(
            five_k,
            Some(CapturePlan {
                width: 2560,
                height: 1440,
                step: 2,
                raw_bytes: (2560 * 3 + 1) * 1440,
                full: false,
            })
        );

        // Even half-size 8192x8192 (~192 MiB raw) exceeds the 64 MiB capture budget.
        let huge = resolve_capture_plan(
            16384,
            16384,
            true,
            MAX_FULL_RAW_BYTES,
            MAX_IN_FLIGHT_RAW_BYTES,
        );
        assert_eq!(huge, None);
    }

    fn full_policy(budget: &WriterBudget) -> CapturePolicy<'_> {
        CapturePolicy {
            full: true,
            max_full_raw_bytes: MAX_FULL_RAW_BYTES,
            budget,
        }
    }

    fn hold_capture_job<'a>(
        name: &str,
        frame: CaptureFrame<'_>,
        budget: &'a WriterBudget,
        built: &AtomicUsize,
    ) -> Box<dyn FnOnce() + Send + 'a> {
        let mut held_job = None;
        let dispatched = save_as_with(
            Path::new("."),
            name,
            frame,
            full_policy(budget),
            |width, height, pitch, bgra, rows, full| {
                built.fetch_add(1, Ordering::Relaxed);
                png_rows(width, height, pitch, bgra, rows, full)
            },
            |job| {
                held_job = Some(job);
                Ok(())
            },
        );
        assert!(
            dispatched,
            "{name}: first capture should reserve budget and dispatch"
        );
        held_job.expect("spawn closure must receive job")
    }

    #[test]
    fn saturated_writer_rejects_second_capture_before_building_rows() {
        // 4x4 full-size capture uses (4 * 3 + 1) * 4 = 52 raw bytes.
        let pixels = picture(4, 4, 16);
        let row_bytes = raw_byte_len(4, 4).expect("4x4 raw bytes");
        assert_eq!(row_bytes, 52);

        let frame = CaptureFrame {
            width: 4,
            height: 4,
            pitch: 16,
            bgra: true,
            rows: &pixels,
        };

        // Hold each submitted job directly instead of blocking a scoped worker
        // thread so any assertion failure unwinds and drops the permit cleanly.
        let byte_budget = WriterBudget::new(4, 100);
        let thread_budget = WriterBudget::new(1, 4096);
        for (label, budget) in [
            ("byte-budget", &byte_budget),
            ("thread-count", &thread_budget),
        ] {
            let built = AtomicUsize::new(0);
            let held_job = hold_capture_job(label, CaptureFrame { ..frame }, budget, &built);
            assert_eq!(built.load(Ordering::Relaxed), 1);
            assert_eq!(budget.snapshot(), (1, 52));

            let rejected = save_as_with(
                Path::new("."),
                "second",
                CaptureFrame { ..frame },
                full_policy(budget),
                |_, _, _, _, _, _| {
                    panic!("{label}: rows must not be built when writer is saturated")
                },
                |_| panic!("{label}: spawn must not run when writer is saturated"),
            );
            assert!(
                !rejected,
                "{label}: second capture must be rejected while first job is held"
            );
            assert_eq!(built.load(Ordering::Relaxed), 1);
            assert_eq!(budget.snapshot(), (1, 52));

            drop(held_job);
            assert_eq!(budget.snapshot(), (0, 0));
        }

        // Spawn failure must also return the reserved permit cleanly.
        assert!(!save_as_with(
            Path::new("."),
            "spawn-fail",
            frame,
            full_policy(&thread_budget),
            png_rows,
            |_| Err(std::io::Error::other("simulated thread spawn failure")),
        ));
        assert_eq!(thread_budget.snapshot(), (0, 0));
    }

    #[test]
    fn saturation_guard_failure_unwinds_and_releases_budget_promptly() {
        let pixels = picture(4, 4, 16);
        let frame = CaptureFrame {
            width: 4,
            height: 4,
            pitch: 16,
            bgra: true,
            rows: &pixels,
        };
        let byte_budget = WriterBudget::new(4, 100);
        let thread_budget = WriterBudget::new(1, 4096);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let built = AtomicUsize::new(0);
            let _held_jobs = [
                hold_capture_job("byte-panic", CaptureFrame { ..frame }, &byte_budget, &built),
                hold_capture_job(
                    "thread-panic",
                    CaptureFrame { ..frame },
                    &thread_budget,
                    &built,
                ),
            ];
            assert_eq!(built.load(Ordering::Relaxed), 2);
            assert_eq!(byte_budget.snapshot(), (1, 52));
            assert_eq!(thread_budget.snapshot(), (1, 52));

            panic!("simulated saturation assertion failure before release");
        }));

        assert!(result.is_err());
        assert_eq!(byte_budget.snapshot(), (0, 0));
        assert_eq!(thread_budget.snapshot(), (0, 0));
    }

    #[test]
    fn repeating_capture_warnings_emit_once_per_kind() {
        const CHILD_VAR: &str = "TEST_LARP_CAPTURE_WARN_ONCE_CHILD";
        if std::env::var_os(CHILD_VAR).is_none() {
            run_isolated_test(
                "capture::png_tests::repeating_capture_warnings_emit_once_per_kind",
                &[(CHILD_VAR, Some("1"))],
                "capture warn-once child",
            );
            return;
        }

        struct WarnMessages(Arc<std::sync::Mutex<Vec<String>>>);

        impl tracing::Subscriber for WarnMessages {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                *metadata.level() <= tracing::Level::WARN
            }

            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }

            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().level() != &tracing::Level::WARN {
                    return;
                }
                struct Text(String);
                impl tracing::field::Visit for Text {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.0 = format!("{value:?}");
                        }
                    }
                }
                let mut text = Text(String::new());
                event.record(&mut text);
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(text.0);
            }

            fn enter(&self, _: &tracing::span::Id) {}

            fn exit(&self, _: &tracing::span::Id) {}
        }

        let messages = Arc::new(std::sync::Mutex::new(Vec::new()));
        let pixels = picture(4, 4, 16);
        let ready_budget = WriterBudget::new(4, 4096);
        let saturated_budget = WriterBudget::new(0, 4096);

        tracing::subscriber::with_default(WarnMessages(messages.clone()), || {
            for _ in 0..2 {
                assert!(resolve_capture_plan(
                    5120,
                    2880,
                    true,
                    MAX_FULL_RAW_BYTES,
                    MAX_IN_FLIGHT_RAW_BYTES,
                )
                .is_some());
                assert_eq!(
                    resolve_capture_plan(
                        16384,
                        16384,
                        false,
                        MAX_FULL_RAW_BYTES,
                        MAX_IN_FLIGHT_RAW_BYTES,
                    ),
                    None
                );
                assert!(!save_as_with(
                    Path::new("."),
                    "truncated",
                    CaptureFrame {
                        width: 4,
                        height: 4,
                        pitch: 16,
                        bgra: true,
                        rows: &[0u8; 4],
                    },
                    CapturePolicy {
                        full: true,
                        max_full_raw_bytes: MAX_FULL_RAW_BYTES,
                        budget: &ready_budget,
                    },
                    |_, _, _, _, _, _| panic!("rows must not be built when truncated"),
                    |_| panic!("spawn must not run when truncated"),
                ));
                assert!(!save_as_with(
                    Path::new("."),
                    "saturated",
                    CaptureFrame {
                        width: 4,
                        height: 4,
                        pitch: 16,
                        bgra: true,
                        rows: &pixels,
                    },
                    CapturePolicy {
                        full: true,
                        max_full_raw_bytes: MAX_FULL_RAW_BYTES,
                        budget: &saturated_budget,
                    },
                    |_, _, _, _, _, _| panic!("rows must not be built when saturated"),
                    |_| panic!("spawn must not run when saturated"),
                ));
            }
        });

        let seen = messages.lock().unwrap_or_else(|e| e.into_inner());
        let expected = [
            "capture: full-size picture exceeds byte cap; falling back to half size (said once)",
            "capture: picture exceeds in-flight byte budget; skipping capture (said once)",
            "capture: picture rows truncated; skipping capture (said once)",
            "capture: writer saturated; skipping capture (said once)",
        ];
        assert_eq!(seen.len(), expected.len(), "expected one warning per kind, got {seen:?}");
        for msg in expected {
            assert_eq!(
                seen.iter().filter(|line| line.as_str() == msg).count(),
                1,
                "expected {msg:?} once in {seen:?}"
            );
        }
    }

    #[test]
    fn take_warn_once_only_fires_first_caller() {
        let said = AtomicBool::new(false);
        assert!(take_warn_once(&said));
        assert!(!take_warn_once(&said));
        assert!(!take_warn_once(&said));
        assert!(said.load(Ordering::Relaxed));
    }
}

#[cfg(test)]
mod hdr_tests {
    use super::*;

    fn pack_pq10(r: u32, g: u32, b: u32) -> [u8; 4] {
        ((r & 0x3ff) | ((g & 0x3ff) << 10) | ((b & 0x3ff) << 20) | (3 << 30)).to_le_bytes()
    }

    #[test]
    fn ten_bit_sdr_readback_uses_g22_instead_of_the_hdr10_pq_transfer() {
        let encoding = PixelEncoding::from_dxgi(DXGI_FORMAT_R10G10B10A2_UNORM, false).unwrap();
        let px = pack_pq10(512, 512, 512);
        let rows = [px, px, px, px].concat();
        let (_, _, raw) = png_rows_encoded(2, 2, 8, encoding, &rows, false).unwrap();
        assert_eq!(raw, [0, 129, 129, 129]);
        assert_ne!(
            rgb10a2_g22_to_srgb(u32::from_le_bytes(px)),
            hdr10_pq_to_srgb(u32::from_le_bytes(px)),
            "10-bit SDR must not be interpreted as PQ",
        );
    }

    #[test]
    fn hdr10_pq_and_scrgb_formats_are_accepted_and_tonemapped_to_srgb() {
        assert_eq!(
            PixelEncoding::from_dxgi(DXGI_FORMAT_R10G10B10A2_UNORM, true),
            Some(PixelEncoding::Rgb10A2Pq)
        );
        assert_eq!(
            PixelEncoding::from_dxgi(DXGI_FORMAT_R10G10B10A2_UNORM, false),
            Some(PixelEncoding::Rgb10A2Sdr)
        );
        assert_eq!(
            PixelEncoding::from_dxgi(DXGI_FORMAT_R16G16B16A16_FLOAT, false),
            Some(PixelEncoding::Rgba16F)
        );

        // 0 nits -> black; ~20 nits (18% grey, PQ ~370/1023) -> mid-tone sRGB; 10000 nits -> near white
        let black = hdr10_pq_to_srgb(u32::from_le_bytes(pack_pq10(0, 0, 0)));
        let mid = hdr10_pq_to_srgb(u32::from_le_bytes(pack_pq10(370, 370, 370)));
        let peak = hdr10_pq_to_srgb(u32::from_le_bytes(pack_pq10(1023, 1023, 1023)));
        assert_eq!(black, [0, 0, 0]);
        assert!(mid[0] > 70 && mid[0] < 160, "mid-grey PQ should tonemap to mid sRGB, got {mid:?}");
        assert!(peak[0] >= 250, "peak HDR10 white should tonemap near 255, got {peak:?}");

        let px = pack_pq10(370, 370, 370);
        let rows = [px, px, px, px].concat();
        let (_, _, raw) = png_rows_encoded(2, 2, 8, PixelEncoding::Rgb10A2Pq, &rows, false).unwrap();
        assert_eq!(raw, [0, mid[0], mid[1], mid[2]]);

        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        let sdr_white = linear_to_srgb([f16_to_f32(0x3c00); 3]);
        assert!(sdr_white[0] > 180 && sdr_white[0] <= 240, "1.0 linear should ACES-tonemap cleanly, got {sdr_white:?}");
        assert_eq!(linear_to_srgb([f16_to_f32(0x7e00), f16_to_f32(0xbc00), 0.0]), [0, 0, 0]);
    }
}
