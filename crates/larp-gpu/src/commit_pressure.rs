//! How short the PC is of commit: one level, read with one relaxed load by
//! the layer's memory that can be given back when Windows runs out of it.
//!
//! The level comes from the headroom the commit guard reads
//! (`crate::pipeline`'s `SystemCommit`: the commit limit, what the page
//! files can still grow on their drives short of
//! `larp_core::commit::PAGE_FILE_DRIVE_RESERVE`, less the commit in use).
//! Controlled by `LARP_COMMIT_PRESSURE` ([`enabled`]): on by default on
//! native Windows, off by default under Wine/Proton (where
//! `SystemPageFileInformationEx` is unimplemented and `GlobalMemoryStatusEx`
//! reports Linux RAM + swap rather than a Windows commit limit). When
//! enabled, the pipelines' progress thread reads it every few seconds for
//! the whole run, so the level follows play also when no pipeline is being
//! made; the frame and the draws never read the system.
//!
//! - [`CommitPressure::Normal`]: nothing changes anywhere.
//! - [`CommitPressure::Tight`]: under [`TIGHT_BELOW`]; the kept mip
//!   textures' ceiling is halved (`crate::mips`) and the empty texture heaps
//!   kept go to their floor (`crate::texheap`).
//! - [`CommitPressure::Critical`]: under [`CRITICAL_BELOW`]; no mip texture
//!   is kept, the empty texture heaps stay at their floor.
//!
//! Each level is left only some way above where it is entered
//! ([`NORMAL_FROM`], [`TIGHT_FROM`]), so a reading near a threshold does not
//! switch the level every sample.
//!
//! A rise of the level holds the kept mip textures to their new ceiling at
//! once (`crate::mips::trim_kept`); the kept empty texture heaps follow at
//! the next look at the card's room, once a frame
//! (`crate::texheap::keep_empty`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Whether commit-pressure memory give-back is active (`LARP_COMMIT_PRESSURE`).
///
/// Default on on native Windows, off under Wine/Proton. `0`/`off`/`false`/`no`
/// disables it everywhere (for A/B testing and player back-out); `1`/`on`/
/// `true`/`yes` enables it anywhere.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let asked = larp_core::switch::asked("LARP_COMMIT_PRESSURE");
        let wine = crate::host::on_wine();
        let on = enabled_for(asked, wine);
        if asked.is_some() || wine {
            let why = if asked.is_some() {
                "set by LARP_COMMIT_PRESSURE"
            } else {
                "off by default under Wine"
            };
            tracing::info!(enabled = on, wine, "commit pressure: {why}");
        }
        on
    })
}

/// Pure decision for [`enabled`]: an explicit `LARP_COMMIT_PRESSURE` value
/// wins; otherwise on on native Windows and off under Wine.
fn enabled_for(asked: Option<bool>, on_wine: bool) -> bool {
    asked.unwrap_or(!on_wine)
}

/// Headroom under which a normal level becomes tight.
pub(crate) const TIGHT_BELOW: u64 = 3 << 30;
/// Headroom from which a tight or critical level is normal again.
pub(crate) const NORMAL_FROM: u64 = 5 << 30;
/// Headroom under which the level is critical: 1.5 GiB.
pub(crate) const CRITICAL_BELOW: u64 = 3 << 29;
/// Headroom from which a critical level is tight again: 2.5 GiB.
pub(crate) const TIGHT_FROM: u64 = 5 << 29;

/// How short the PC is of commit (module comment).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CommitPressure {
    Normal = 0,
    Tight = 1,
    Critical = 2,
}

impl CommitPressure {
    /// The level stored as `value` in [`LEVEL`]; only the three levels are
    /// ever stored, anything else reads as normal.
    fn from_stored(value: u8) -> Self {
        match value {
            1 => Self::Tight,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }

    /// The level after a reading of `headroom` bytes, given the level `was`
    /// (module comment).
    pub(crate) fn after(was: Self, headroom: u64) -> Self {
        if headroom >= NORMAL_FROM {
            return Self::Normal;
        }
        if headroom < CRITICAL_BELOW {
            return Self::Critical;
        }
        match was {
            Self::Normal if headroom < TIGHT_BELOW => Self::Tight,
            Self::Normal => Self::Normal,
            Self::Tight => Self::Tight,
            Self::Critical if headroom >= TIGHT_FROM => Self::Tight,
            Self::Critical => Self::Critical,
        }
    }

    /// What the layer does at this level, for the log line.
    fn action(self) -> &'static str {
        match self {
            Self::Normal => "kept mip textures and kept empty texture heaps back to their usual ceilings",
            Self::Tight => "kept mip textures held to half their ceiling, kept empty texture heaps to their floor",
            Self::Critical => "no mip textures kept, kept empty texture heaps to their floor",
        }
    }
}

/// The level ([`CommitPressure`] as its `u8`). Written by [`note`] alone,
/// from the pipelines' progress thread; `Relaxed`: a hint read on its own,
/// it publishes no other data.
static LEVEL: AtomicU8 = AtomicU8::new(CommitPressure::Normal as u8);
/// The levels already said as a warning, a bit each: a level entered again
/// is said at the info level.
static WARNED: AtomicU8 = AtomicU8::new(0);

/// The level now: one relaxed load.
pub(crate) fn current() -> CommitPressure {
    CommitPressure::from_stored(LEVEL.load(Ordering::Relaxed))
}

/// One reading of the system's commit, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading {
    /// The commit in use by every process together.
    pub(crate) used: u64,
    /// The commit limit now.
    pub(crate) limit: u64,
    /// What the page files can still grow by on their drives, short of the
    /// drive's keep-free reserve.
    pub(crate) growth: u64,
    /// The commit still to be had: the limit and the growth, less `used`.
    pub(crate) headroom: u64,
}

/// Moves the level by `reading` ([`CommitPressure::after`]) and says a change
/// in the log: a warning the first time a tight or critical level is
/// entered, the info level after that and on the way back. A rise holds the
/// kept mip textures to the new level's ceiling at once
/// (`crate::mips::trim_kept`), which takes the mip handles' lock: the
/// caller holds no lock.
pub(crate) fn note(reading: Reading) {
    if !enabled() {
        return;
    }
    let moved = LEVEL.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |stored| {
        let was = CommitPressure::from_stored(stored);
        let now = CommitPressure::after(was, reading.headroom) as u8;
        (now != stored).then_some(now)
    });
    let Ok(stored) = moved else {
        return;
    };
    let was = CommitPressure::from_stored(stored);
    let now = CommitPressure::after(was, reading.headroom);
    let bit = 1u8 << (now as u8);
    let first = now > was && WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    if first {
        tracing::warn!(
            used_mib = reading.used >> 20,
            limit_mib = reading.limit >> 20,
            growth_mib = reading.growth >> 20,
            headroom_mib = reading.headroom >> 20,
            "commit pressure: {was:?} to {now:?}: Windows commit headroom is low; {}. Close other apps or let \
             Windows grow the page file (said once per level)",
            now.action()
        );
    } else {
        tracing::info!(
            used_mib = reading.used >> 20,
            limit_mib = reading.limit >> 20,
            growth_mib = reading.growth >> 20,
            headroom_mib = reading.headroom >> 20,
            "commit pressure: {was:?} to {now:?}; {}",
            now.action()
        );
    }
    if now > was {
        crate::mips::trim_kept(now);
    }
}

#[cfg(test)]
mod tests {
    use super::CommitPressure::{self, Critical, Normal, Tight};
    use super::{CRITICAL_BELOW, NORMAL_FROM, TIGHT_BELOW, TIGHT_FROM, enabled_for};

    const GIB: u64 = 1 << 30;

    /// The thresholds as the design states them, worked out by hand.
    #[test]
    fn the_thresholds_are_the_stated_gibibytes() {
        assert_eq!(TIGHT_BELOW, 3 * GIB);
        assert_eq!(NORMAL_FROM, 5 * GIB);
        assert_eq!(CRITICAL_BELOW, 3 * GIB / 2);
        assert_eq!(TIGHT_FROM, 5 * GIB / 2);
    }

    #[test]
    fn normal_becomes_tight_under_3_gib_and_critical_under_1_5_gib() {
        assert_eq!(CommitPressure::after(Normal, 100 * GIB), Normal);
        assert_eq!(CommitPressure::after(Normal, 3 * GIB), Normal, "at the threshold: still normal");
        assert_eq!(CommitPressure::after(Normal, 3 * GIB - 1), Tight);
        assert_eq!(CommitPressure::after(Normal, 3 * GIB / 2), Tight, "at the critical threshold: tight");
        assert_eq!(CommitPressure::after(Normal, 3 * GIB / 2 - 1), Critical, "a fall past both at once");
        assert_eq!(CommitPressure::after(Normal, 0), Critical);
    }

    #[test]
    fn tight_holds_until_5_gib_and_falls_to_critical_under_1_5_gib() {
        // Between the entry (3 GiB) and the exit (5 GiB): it holds.
        assert_eq!(CommitPressure::after(Tight, 3 * GIB), Tight);
        assert_eq!(CommitPressure::after(Tight, 5 * GIB - 1), Tight);
        assert_eq!(CommitPressure::after(Tight, 5 * GIB), Normal);
        assert_eq!(CommitPressure::after(Tight, 2 * GIB), Tight);
        assert_eq!(CommitPressure::after(Tight, 3 * GIB / 2 - 1), Critical);
    }

    #[test]
    fn critical_holds_until_2_5_gib_then_is_tight_and_normal_from_5_gib() {
        assert_eq!(CommitPressure::after(Critical, 2 * GIB), Critical, "above the entry, under the exit");
        assert_eq!(CommitPressure::after(Critical, 5 * GIB / 2 - 1), Critical);
        assert_eq!(CommitPressure::after(Critical, 5 * GIB / 2), Tight);
        assert_eq!(CommitPressure::after(Critical, 5 * GIB - 1), Tight);
        assert_eq!(CommitPressure::after(Critical, 5 * GIB), Normal, "a rise past both at once");
    }

    #[test]
    fn a_reading_that_swings_near_a_threshold_moves_the_level_once() {
        // Readings around 3 GiB, 2.9 to 4.9: tight once, and it stays.
        let mut level = Normal;
        let mut changes = 0;
        for headroom in [3_100, 2_950, 3_400, 2_990, 4_900, 3_000, 2_900].map(|mib: u64| mib << 20) {
            let next = CommitPressure::after(level, headroom);
            changes += usize::from(next != level);
            level = next;
        }
        assert_eq!((level, changes), (Tight, 1));
    }

    #[test]
    fn enabled_defaults_on_native_windows_off_under_wine_and_honors_override() {
        assert!(enabled_for(None, false), "native Windows default is on");
        assert!(!enabled_for(None, true), "Wine default is off");
        assert!(!enabled_for(Some(false), false), "LARP_COMMIT_PRESSURE=0 disables on Windows");
        assert!(!enabled_for(Some(false), true), "LARP_COMMIT_PRESSURE=0 stays off under Wine");
        assert!(enabled_for(Some(true), false), "LARP_COMMIT_PRESSURE=1 enables on Windows");
        assert!(enabled_for(Some(true), true), "LARP_COMMIT_PRESSURE=1 overrides Wine default");
    }

    #[test]
    fn only_the_three_levels_are_read_back() {
        for level in [Normal, Tight, Critical] {
            assert_eq!(CommitPressure::from_stored(level as u8), level);
        }
        assert_eq!(CommitPressure::from_stored(3), Normal);
        assert_eq!(CommitPressure::from_stored(u8::MAX), Normal);
    }
}

/// What a card's own memory costs the process's and the system's commit.
#[cfg(test)]
mod hardware_probe {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12CreateDevice, ID3D12Device, ID3D12Pageable, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
    };
    use windows::core::Interface;

    /// The probe's buffer: 1 GiB.
    const PROBE_BYTES: u64 = 1 << 30;

    /// The four counters, in bytes.
    #[derive(Debug, Clone, Copy)]
    struct Counters {
        /// The process's private commit (`PagefileUsage`).
        private_commit: u64,
        /// The process's private memory in physical memory
        /// (`PrivateWorkingSetSize`).
        private_resident: u64,
        /// The system's commit (`CommitTotal`).
        system_commit: u64,
        /// The system's commit limit (`CommitLimit`).
        system_limit: u64,
    }

    fn read() -> Option<Counters> {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS_EX2 {
            cb: size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process, and a structure of the size `cb` says,
        // which the call fills as the extended counters it names.
        let filled = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                std::ptr::from_mut(&mut c).cast::<PROCESS_MEMORY_COUNTERS>(),
                c.cb,
            )
        } != 0;
        let (system_commit, system_limit) = crate::host::system_commit()?;
        filled.then_some(Counters {
            private_commit: c.PagefileUsage as u64,
            private_resident: c.PrivateWorkingSetSize as u64,
            system_commit,
            system_limit,
        })
    }

    fn mib(bytes: u64) -> i64 {
        (bytes >> 20) as i64
    }

    /// Prints the counters at `step` and their change since `before`.
    fn say(step: &str, before: Counters) -> Counters {
        let now = read().expect("the counters were read before this step");
        println!(
            "{step:<22} private commit {:>6} MiB ({:+6}), private resident {:>6} MiB ({:+6}), system commit {:>6} MiB \
             ({:+6}), limit {:>6} MiB ({:+6})",
            mib(now.private_commit),
            mib(now.private_commit) - mib(before.private_commit),
            mib(now.private_resident),
            mib(now.private_resident) - mib(before.private_resident),
            mib(now.system_commit),
            mib(now.system_commit) - mib(before.system_commit),
            mib(now.system_limit),
            mib(now.system_limit) - mib(before.system_limit),
        );
        now
    }

    /// A device on the first hardware adapter, and its name; `None` on a
    /// PC with no hardware adapter or none that makes a device.
    fn hardware_device() -> Option<(ID3D12Device, String)> {
        // SAFETY: plain DXGI queries and device creation; the out pointer
        // is ours and outlives the call.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let skip = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
            let mut index = 0;
            while let Ok(adapter) = factory.EnumAdapters1(index) {
                index += 1;
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if desc.Flags & skip != 0 {
                    continue;
                }
                let mut device: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                    continue;
                }
                let len = desc.Description.len();
                let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(len);
                return device.map(|d| (d, String::from_utf16_lossy(&desc.Description[..end])));
            }
            None
        }
    }

    /// Whether a buffer in the card's own memory (`D3D12_HEAP_TYPE_DEFAULT`)
    /// is charged to the process's private commit and the system's commit,
    /// and what evicting it, making it resident again and releasing it do to
    /// both. Prints the four counters after each step with their change; it
    /// asserts nothing, the figures are the result.
    ///
    /// `cargo test -p larp-gpu --lib commit_pressure::hardware_probe::probe_default_heap_vram_commit_charge -- --ignored --nocapture`
    #[test]
    #[ignore = "requires a hardware D3D12 adapter; prints figures, asserts none"]
    fn probe_default_heap_vram_commit_charge() {
        let Some((device, name)) = hardware_device() else {
            eprintln!("skipped: no hardware D3D12 adapter makes a device");
            return;
        };
        let Some(start) = read() else {
            eprintln!("skipped: the process's or the system's commit cannot be read");
            return;
        };
        println!("adapter: {name}; buffer of {} MiB in the card's own memory", PROBE_BYTES >> 20);
        let start = say("start", start);

        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PROBE_BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation on a live device; the descriptions and
        // the out pointer are locals that outlive the call.
        let made = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        if let Err(e) = made {
            eprintln!("skipped: the card refused a buffer of {} MiB: {e}", PROBE_BYTES >> 20);
            return;
        }
        let Some(buffer) = buffer else {
            eprintln!("skipped: the creation succeeded and returned no buffer");
            return;
        };
        let created = say("created", start);

        let pageable: [Option<ID3D12Pageable>; 1] =
            [Some(buffer.cast().expect("a resource is pageable"))];
        // SAFETY: a live device and a live resource of it; no submission
        // uses the buffer, so evicting it is allowed.
        if let Err(e) = unsafe { device.Evict(&pageable) } {
            eprintln!("Evict failed: {e}");
        }
        let evicted = say("evicted", created);
        // SAFETY: as above; the buffer was evicted by this device.
        if let Err(e) = unsafe { device.MakeResident(&pageable) } {
            eprintln!("MakeResident failed: {e}");
        }
        let resident = say("resident again", evicted);

        // No submission ever named the buffer: releasing it here is
        // releasing it after its last use.
        drop(pageable);
        drop(buffer);
        say("released", resident);
        say("net since start", start);
    }
}
