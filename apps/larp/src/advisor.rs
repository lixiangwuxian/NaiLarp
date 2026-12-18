//! Startup hardware & driver health advisor for `larp`.
//!
//! Checks (read-only, sub-millisecond, no admin required):
//! 1. Whether an NVIDIA GPU still has the default 512 MiB shader heap (`0x001ABC0F`),
//!    which can cause `0x887A0005` Device Lost crashes.
//! 2. Whether desktop RAM is running below its SMBIOS rated speed (XMP/EXPO off).
//! 3. Whether a drive holding a page file that Windows may still grow has
//!    less than [`DISK_RESERVE_MIB`] free, so the page file may not grow.
//! 4. Whether the system's commit still free, counting the page files' growth,
//!    is below what a run commits ([`RUN_COMMIT_MIB`]): a run that reaches
//!    the commit limit crashes.
//!
//! Set `LARP_NO_ADVISOR=1` (or `on` / `true` / `yes`) to silence.

use larp_hle::settings::{HeapRead, HeapTarget, nv_heap_command};

/// Whether `LARP_NO_ADVISOR` silences [`check`], read with
/// [`larp_core::switch::on`] so the words the settings layer maps onto
/// the advisor row (`1` / `true` / `on` / `yes` for `off` there) are the
/// words that silence here too.
#[cfg(any(windows, test))]
fn silenced() -> bool {
    silenced_for(std::env::var_os("LARP_NO_ADVISOR").as_deref())
}

/// `LARP_NO_ADVISOR` already read: the shared switch policy decides.
fn silenced_for(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::value_on("LARP_NO_ADVISOR", value)
}

/// The heap size the advisor's command sets.
#[cfg(any(windows, test))]
const ADVISED_HEAP_MB: u32 = 2048;

#[cfg(windows)]
pub fn check(heap: Option<&HeapRead>, own_exe: Option<&std::path::Path>) {
    if larp_hle::on_wine() || silenced() {
        return;
    }

    // 1. NVIDIA shader heap check. A profile matched by the full path that
    // `nv-profile` does not write gets no command: the start's NVIDIA line
    // already says so.
    if let Some(read) = heap
        && read.mb.is_none_or(|mb| mb < 1024)
    {
        let fix = heap_fix_for(own_exe, &read.target, ADVISED_HEAP_MB);
        if !fix.is_empty() {
            eprintln!("{}", larp_core::i18n::text("advisor.nv_heap_warn"));
            for line in fix {
                eprintln!("{line}");
            }
        }
    }

    // 2. SMBIOS Type 17 RAM speed vs rated speed check (XMP/EXPO off detection)
    if let Some((configured, rated)) = check_ram_below_rated() {
        eprintln!("{}", larp_core::i18n::format("advisor.ram_below_rated", &[&configured, &rated]));
    }

    // 3. and 4. The page files' drives and the commit still free.
    let system_drive = std::env::var("SystemDrive")
        .ok()
        .and_then(|d| larp_core::commit::drive_of(&d));
    let advice = page_file_advice(
        larp_core::commit::system_commit(),
        larp_core::commit::page_files().as_deref(),
        system_drive,
        larp_core::commit::drive_free,
    );
    if let Some(low) = advice.low_disk {
        eprintln!(
            "{}",
            larp_core::i18n::format(
                "advisor.page_file_disk_low",
                &[
                    &char::from(low.drive),
                    &low.free_mib,
                    &(DISK_RESERVE_MIB >> 10)
                ]
            )
        );
    }
    if let Some(tight) = advice.tight {
        eprintln!(
            "{}",
            larp_core::i18n::format(
                "advisor.commit_low",
                &[
                    &tight.used_mib,
                    &tight.limit_mib,
                    &tight.free_mib,
                    &(RUN_COMMIT_MIB >> 10)
                ]
            )
        );
        // A drive that blocks page-file growth (either under the page-file
        // drive reserve or capping growth below the page file's maximum) is
        // the cause to fix first; otherwise the page file's configured size is.
        let fix = match advice.disk_fix {
            Some(drive) => {
                larp_core::i18n::format("advisor.commit_low_fix_disk", &[&char::from(drive)])
            }
            None => larp_core::i18n::format("advisor.commit_low_fix", &[&tight.short_gib]),
        };
        eprintln!("{fix}");
    }
}

/// The advisor's lines that raise the heap to `mb` for `target`, with the
/// executable resolved for [`nv_heap_fix`], preferring `own_exe` captured
/// before `LARP_HOST_NAME` masks `std::env::current_exe()`.
pub(crate) fn heap_fix_for(own_exe: Option<&std::path::Path>, target: &HeapTarget, mb: u32) -> Vec<String> {
    let fallback;
    let exe = match own_exe {
        Some(path) => Some(path),
        None => {
            fallback = std::env::current_exe().ok();
            fallback.as_deref()
        }
    };
    nv_heap_fix(exe, target, mb)
}

/// The shader heap fix with this `larp.exe` named in full. An administrator
/// PowerShell starts in `System32`, where a bare `larp.exe` is not found.
/// An executable in another program's profile gets both choices, since the
/// plain command is refused there; one matched by its full path to a profile
/// the command does not write gets none.
fn nv_heap_fix(exe: Option<&std::path::Path>, target: &HeapTarget, mb: u32) -> Vec<String> {
    use larp_core::i18n::format;
    let exe = exe.map_or_else(|| "larp.exe".to_owned(), |path| path.display().to_string());
    match target {
        HeapTarget::Ours => vec![format("advisor.nv_heap_fix", &[&nv_heap_command(&exe, mb, false)])],
        HeapTarget::Existing(name) => vec![
            format("advisor.nv_heap_existing_profile", &[name]),
            format("advisor.nv_heap_fix_reassign", &[&nv_heap_command(&exe, mb, false)]),
            format("advisor.nv_heap_fix_existing", &[name, &nv_heap_command(&exe, mb, true)]),
        ],
        HeapTarget::ByPath => Vec::new(),
    }
}

#[cfg(not(windows))]
pub fn check(_heap: Option<&HeapRead>, _own_exe: Option<&std::path::Path>) {}

/// Reads SMBIOS Type 17 (Memory Device) tables via `GetSystemFirmwareTable('RSMB', 0)`.
/// Returns `Some((configured_mts, rated_mts))` if any populated DIMM is running
/// meaningfully below its rated speed (e.g., 2133 vs 3200 MT/s).
#[cfg(windows)]
fn check_ram_below_rated() -> Option<(u16, u16)> {
    const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    unsafe extern "system" {
        fn GetSystemFirmwareTable(
            provider: u32,
            id: u32,
            buf: *mut u8,
            size: u32,
        ) -> u32;
    }
    let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if !(16..=4 * 1024 * 1024).contains(&size) {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, buf.as_mut_ptr(), size) };
    if got < 16 || got > size {
        return None;
    }
    // RawSMBIOSData header is 8 bytes; table data starts at offset 8.
    parse_smbios_ram_below_rated(&buf[8..got as usize])
}

/// Parses raw SMBIOS table bytes (after the 8-byte `RawSMBIOSData` header)
/// for Type 17 (Memory Device) entries running meaningfully below their rated
/// speed.
fn parse_smbios_ram_below_rated(data: &[u8]) -> Option<(u16, u16)> {
    let mut i = 0usize;
    let mut worst: Option<(u16, u16)> = None;
    while i + 4 <= data.len() {
        let kind = data[i];
        let len = data[i + 1] as usize;
        if len < 4 || i + len > data.len() {
            break;
        }
        // SMBIOS Type 17: Memory Device
        // Offset 0x0C: Size (u16; 0 = empty slot, 0xFFFF = unknown)
        // Offset 0x15: Speed (rated MT/s, u16)
        // Offset 0x20: Configured Memory Speed (MT/s, u16, SMBIOS 2.7+)
        if kind == 17 && len >= 0x22 {
            let mem_size = u16::from_le_bytes([data[i + 0x0C], data[i + 0x0D]]);
            let rated = u16::from_le_bytes([data[i + 0x15], data[i + 0x16]]);
            let configured = u16::from_le_bytes([data[i + 0x20], data[i + 0x21]]);
            if mem_size != 0
                && mem_size != 0xFFFF
                && (2400..20000).contains(&rated)
                && configured >= 1600
                && configured.saturating_add(200) < rated
            {
                worst = Some(match worst {
                    Some((c, r)) if c <= configured => (c, r),
                    _ => (configured, rated),
                });
            }
        }
        // Advance past formatted area + double-NUL string section.
        let mut j = i + len;
        let mut terminated = false;
        while j + 1 < data.len() {
            if data[j] == 0 && data[j + 1] == 0 {
                j += 2;
                terminated = true;
                break;
            }
            j += 1;
        }
        if !terminated {
            break;
        }
        i = j;
    }
    worst
}

/// What a run of the title commits, with a margin, in MiB: less commit free
/// than this at the start, counting the page files' growth, and the run can
/// reach the commit limit, where committing fails and the run ends. larp's
/// own commit measured 20.7 to 23.0 GiB in steady play on both the Series S
/// and Series X profiles, and cutscenes and streaming add 1 to 3 GiB for a
/// while on top: 24 GiB clears the steady figure, so a warning names a real
/// risk, without claiming that a run above it never reaches the limit.
#[cfg(any(windows, test))]
const RUN_COMMIT_MIB: u64 = 24 << 10;

/// Free space a page-file drive keeps, in MiB: the reserve larp leaves on
/// each drive holding a growable page file, so page file growth into it is
/// not counted, and a drive with less is warned of.
#[cfg(any(windows, test))]
const DISK_RESERVE_MIB: u64 = larp_core::commit::PAGE_FILE_DRIVE_RESERVE >> 20;

/// A drive holding a page file Windows may still grow, with less than
/// [`DISK_RESERVE_MIB`] free.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LowDisk {
    /// Its letter, upper-case ASCII.
    drive: u8,
    free_mib: u64,
}

/// The commit at the start, when it leaves a run too little.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommitTight {
    used_mib: u64,
    limit_mib: u64,
    /// The limit and the page files' usable growth, less what is in use.
    free_mib: u64,
    /// What is missing to [`RUN_COMMIT_MIB`], in whole GiB rounded up.
    short_gib: u64,
}

/// What the start-up checks 3 and 4 found.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PageFileAdvice {
    low_disk: Option<LowDisk>,
    tight: Option<CommitTight>,
    /// When [`tight`] is set, the drive whose free space caps page-file growth
    /// (either via [`low_disk`] or by capping usable growth below the file's
    /// configured maximum), so the fix points to freeing space there.
    disk_fix: Option<u8>,
}

/// The first drive whose free space past
/// [`larp_core::commit::PAGE_FILE_DRIVE_RESERVE`] caps its growable page files
/// below what their configured maximum allows.
#[cfg(any(windows, test))]
fn disk_capped_drive(
    files: &[larp_core::commit::PageFile],
    free_for: &mut impl FnMut(u8) -> Option<u64>,
) -> Option<u8> {
    let mut per_drive: Vec<(u8, u64)> = Vec::new();
    for file in files {
        let Some(drive) = file.drive else { continue };
        let grows = file.most.saturating_sub(file.size);
        match per_drive.iter_mut().find(|d| d.0 == drive) {
            Some(d) => d.1 = d.1.saturating_add(grows),
            None => per_drive.push((drive, grows)),
        }
    }
    for (drive, grows) in per_drive {
        if grows == 0 {
            continue;
        }
        if free_for(drive).is_some_and(|free| {
            free.saturating_sub(larp_core::commit::PAGE_FILE_DRIVE_RESERVE) < grows
        }) {
            return Some(drive);
        }
    }
    None
}

/// Checks 3 and 4 from what the system said: its `commit`, its page
/// `files` (`None`: not read), the system drive's letter and each drive's
/// free space (`free_for`, in bytes; `None`: unknown, never warned of).
///
/// A drive is warned of when a page file on it can still grow; without the
/// page files, the system drive, where Windows puts a page file it manages.
/// The commit is warned of only with the page files read: without their
/// growth a system-managed page file that grows on demand would be.
#[cfg(any(windows, test))]
fn page_file_advice(
    commit: Option<larp_core::commit::SystemCommit>,
    files: Option<&[larp_core::commit::PageFile]>,
    system_drive: Option<u8>,
    mut free_for: impl FnMut(u8) -> Option<u64>,
) -> PageFileAdvice {
    let mut low_disk_on = |drive: u8| {
        let free_mib = free_for(drive)? >> 20;
        (free_mib < DISK_RESERVE_MIB).then_some(LowDisk { drive, free_mib })
    };
    let low_disk = match files {
        // A page file at its maximum (a fixed size) asks no growth of its drive.
        Some(files) => files
            .iter()
            .filter(|f| f.most > f.size)
            .find_map(|f| low_disk_on(f.drive?)),
        None => system_drive.and_then(low_disk_on),
    };
    let tight = match (commit, files) {
        (Some(commit), Some(files)) => {
            let growth = larp_core::commit::usable_growth(
                files,
                &mut free_for,
                larp_core::commit::PAGE_FILE_DRIVE_RESERVE,
            );
            commit_headroom_warning(commit, growth)
        }
        _ => None,
    };
    let disk_fix = if tight.is_some() {
        low_disk
            .map(|low| low.drive)
            .or_else(|| files.and_then(|files| disk_capped_drive(files, &mut free_for)))
    } else {
        None
    };
    PageFileAdvice { low_disk, tight, disk_fix }
}

/// The commit at the start when what is free, counting `growth` bytes of
/// page file growth, is less than a run commits ([`RUN_COMMIT_MIB`]).
#[cfg(any(windows, test))]
fn commit_headroom_warning(
    commit: larp_core::commit::SystemCommit,
    growth: u64,
) -> Option<CommitTight> {
    let free_mib = commit
        .limit
        .saturating_add(growth)
        .saturating_sub(commit.used)
        >> 20;
    (free_mib < RUN_COMMIT_MIB).then(|| CommitTight {
        used_mib: commit.used >> 20,
        limit_mib: commit.limit >> 20,
        free_mib,
        short_gib: (RUN_COMMIT_MIB - free_mib).div_ceil(1 << 10),
    })
}

#[cfg(test)]
mod tests {
    use super::parse_smbios_ram_below_rated;

    use super::{ADVISED_HEAP_MB, HeapTarget, nv_heap_command};

    #[test]
    fn no_advisor_switch_words_silence_the_advisor() {
        for word in ["1", "on", "ON", "true", "True", "yes", " YES "] {
            assert!(
                super::silenced_for(Some(std::ffi::OsStr::new(word))),
                "{word:?} should silence the advisor"
            );
        }
        for word in ["0", "off", "OFF", "false", "no", ""] {
            assert!(
                !super::silenced_for(Some(std::ffi::OsStr::new(word))),
                "{word:?} should not silence the advisor"
            );
        }
        assert!(
            !super::silenced_for(None),
            "unset should not silence the advisor"
        );
    }

    #[test]
    fn heap_command_is_the_bare_path_when_no_quoting_is_needed() {
        assert_eq!(
            nv_heap_command(r"D:\Games\Larp\bin\larp.exe", 2048, false),
            r"D:\Games\Larp\bin\larp.exe nv-profile --mb 2048"
        );
    }

    #[test]
    fn heap_command_single_quotes_a_path_with_a_space() {
        assert_eq!(
            nv_heap_command(r"C:\Games\My Larp\Larp\bin\larp.exe", 2048, false),
            r"& 'C:\Games\My Larp\Larp\bin\larp.exe' nv-profile --mb 2048"
        );
    }

    #[test]
    fn heap_command_keeps_dollar_literal_and_doubles_single_quotes() {
        assert_eq!(
            nv_heap_command(r"D:\$old\O'Neil\larp.exe", 2048, false),
            r"& 'D:\$old\O''Neil\larp.exe' nv-profile --mb 2048"
        );
        assert_eq!(
            nv_heap_command("D:\\a`b\\O\u{2019}s\\larp.exe", 2048, false),
            "& 'D:\\a`b\\O\u{2019}\u{2019}s\\larp.exe' nv-profile --mb 2048"
        );
    }

    /// The opt-in goes after the size, in the quoted form too, as
    /// `larp nv-profile` takes it (`main.rs`'s parser tests).
    #[test]
    fn heap_command_appends_the_existing_profile_opt_in_and_the_size() {
        assert_eq!(
            nv_heap_command(r"D:\Games\Larp\bin\victory.exe", 1024, true),
            r"D:\Games\Larp\bin\victory.exe nv-profile --mb 1024 --allow-existing-profile"
        );
        assert_eq!(
            nv_heap_command(r"C:\My Games\victory.exe", 2048, true),
            r"& 'C:\My Games\victory.exe' nv-profile --mb 2048 --allow-existing-profile"
        );
    }

    #[test]
    fn heap_fix_without_a_path_still_gives_a_command() {
        let fix = super::nv_heap_fix(None, &HeapTarget::Ours, ADVISED_HEAP_MB);
        assert_eq!(fix.len(), 1, "{fix:?}");
        assert!(fix[0].ends_with("larp.exe nv-profile --mb 2048"), "{fix:?}");
    }

    #[test]
    fn heap_fix_for_prefers_pre_alias_path() {
        let own = std::path::Path::new(r"D:\Games\Larp\bin\larp.exe");
        let fix = super::heap_fix_for(Some(own), &HeapTarget::Ours, ADVISED_HEAP_MB);
        assert!(fix[0].ends_with(r"D:\Games\Larp\bin\larp.exe nv-profile --mb 2048"), "{fix:?}");
    }

    /// An executable the driver lists in another program's profile: the
    /// plain command is refused there (`nvprofile::install_with`), so the
    /// advisor names the profile and gives the opt-in as a separate choice
    /// instead of only the refused command.
    #[test]
    fn heap_fix_in_an_existing_profile_names_it_and_gives_both_choices() {
        let own = std::path::Path::new(r"D:\Games\Larp\bin\victory.exe");
        let target = HeapTarget::Existing("Some Other Game".to_owned());
        let fix = super::nv_heap_fix(Some(own), &target, ADVISED_HEAP_MB);
        assert_eq!(fix.len(), 3, "{fix:?}");
        assert!(fix[0].contains("\"Some Other Game\""), "{fix:?}");
        assert!(
            fix[1].ends_with(r"D:\Games\Larp\bin\victory.exe nv-profile --mb 2048"),
            "the plain command, after a reassignment: {fix:?}"
        );
        assert!(fix[1].contains("NVIDIA Profile Inspector"), "{fix:?}");
        assert!(fix[2].contains("\"Some Other Game\""), "{fix:?}");
        assert!(
            fix[2].ends_with(r"D:\Games\Larp\bin\victory.exe nv-profile --mb 2048 --allow-existing-profile"),
            "the opt-in, said as one: {fix:?}"
        );
        assert_eq!(
            fix.iter().filter(|line| line.contains("--allow-existing-profile")).count(),
            1,
            "only the explicit choice opts in: {fix:?}"
        );
    }

    /// larp's own profile (control): one plain command, no opt-in.
    #[test]
    fn heap_fix_in_larps_own_profile_never_opts_in() {
        let own = std::path::Path::new(r"D:\Games\Larp\bin\larp.exe");
        let fix = super::nv_heap_fix(Some(own), &HeapTarget::Ours, ADVISED_HEAP_MB);
        assert_eq!(fix.len(), 1, "{fix:?}");
        assert!(!fix[0].contains("--allow-existing-profile"), "{fix:?}");
    }

    /// A full-path match `nv-profile` cannot write gets no command at all.
    #[test]
    fn heap_fix_for_a_profile_matched_by_path_gives_no_command() {
        let own = std::path::Path::new(r"D:\Games\Larp\bin\larp.exe");
        assert!(super::nv_heap_fix(Some(own), &HeapTarget::ByPath, ADVISED_HEAP_MB).is_empty());
    }

    fn type17(mem_size: u16, rated: u16, configured: u16, strings: &[u8]) -> Vec<u8> {
        let mut t = vec![0u8; 0x28];
        t[0] = 17;
        t[1] = t.len() as u8;
        t[0x0C..0x0E].copy_from_slice(&mem_size.to_le_bytes());
        t[0x15..0x17].copy_from_slice(&rated.to_le_bytes());
        t[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
        if strings.is_empty() {
            t.extend_from_slice(&[0, 0]);
        } else {
            t.extend_from_slice(strings);
            t.push(0);
        }
        t
    }

    #[test]
    fn detects_xmp_off_and_picks_slowest_populated_dimm() {
        let mut table = Vec::new();
        // Type 0 header with a string section before Type 17 entries.
        table.extend_from_slice(&[0, 8, 0, 0, 0, 0, 0, 0]);
        table.extend_from_slice(b"BIOS\0\0");
        // Populated DIMM at rated speed (3200/3200): no warning.
        table.extend_from_slice(&type17(16384, 3200, 3200, b"DIMM_A1\0"));
        assert_eq!(parse_smbios_ram_below_rated(&table), None);

        // Add two underclocked DIMMs: 2666/3600 and 2133/3200 -> reports slowest (2133, 3200).
        table.extend_from_slice(&type17(16384, 3600, 2666, b"DIMM_A2\0"));
        table.extend_from_slice(&type17(16384, 3200, 2133, b"DIMM_B2\0"));
        assert_eq!(parse_smbios_ram_below_rated(&table), Some((2133, 3200)));
    }

    #[test]
    fn ignores_empty_and_unknown_size_slots() {
        let mut table = Vec::new();
        table.extend_from_slice(&type17(0, 3200, 2133, &[]));
        table.extend_from_slice(&type17(0xFFFF, 3200, 2133, &[]));
        assert_eq!(parse_smbios_ram_below_rated(&table), None);
    }

    #[test]
    fn ignores_out_of_range_configured_speeds_without_overflowing() {
        for configured in [u16::MAX - 100, u16::MAX] {
            let table = type17(16384, 3200, configured, &[]);
            assert_eq!(parse_smbios_ram_below_rated(&table), None);
        }
    }

    #[test]
    fn handles_truncated_and_malformed_tables_without_panicking() {
        assert_eq!(parse_smbios_ram_below_rated(&[]), None);
        assert_eq!(parse_smbios_ram_below_rated(&[17, 2, 0, 0]), None);
        assert_eq!(parse_smbios_ram_below_rated(&[17, 0x28, 0, 0, 0, 0]), None);
        // Valid Type 17 header without double-NUL terminator terminates cleanly.
        let mut unterminated = type17(16384, 3200, 2133, &[]);
        unterminated.pop();
        assert_eq!(parse_smbios_ram_below_rated(&unterminated), Some((2133, 3200)));
    }

    use super::{CommitTight, LowDisk, PageFileAdvice, commit_headroom_warning, page_file_advice};
    use larp_core::commit::{PageFile, SystemCommit};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn commit(used_mib: u64, limit_mib: u64) -> SystemCommit {
        SystemCommit {
            used: used_mib * MIB,
            limit: limit_mib * MIB,
        }
    }

    fn file(drive: u8, size: u64, most: u64) -> PageFile {
        PageFile {
            drive: Some(drive),
            size,
            most,
        }
    }

    /// Both checks with `free` as each drive's free space; a drive not
    /// listed is unknown.
    fn advice(
        commit: Option<SystemCommit>,
        files: Option<&[PageFile]>,
        system_drive: Option<u8>,
        free: &[(u8, u64)],
    ) -> PageFileAdvice {
        page_file_advice(commit, files, system_drive, |drive| {
            free.iter().find(|f| f.0 == drive).map(|f| f.1)
        })
    }

    #[test]
    fn a_full_system_drive_and_a_tight_limit_are_both_warned_of() {
        // 16 GB of memory, a system-managed page file on a full C:, a
        // 31,656 MiB limit with 9,200 MiB in use: 22,456 MiB free and no
        // usable growth, 2,120 MiB short of 24 GiB.
        let files = [file(b'C', 16 * GIB, 48 * GIB)];
        let got = advice(
            Some(commit(9_200, 31_656)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 0)],
        );
        assert_eq!(
            got.low_disk,
            Some(LowDisk {
                drive: b'C',
                free_mib: 0
            })
        );
        assert_eq!(
            got.tight,
            Some(CommitTight {
                used_mib: 9_200,
                limit_mib: 31_656,
                free_mib: 22_456,
                short_gib: 3
            })
        );
        assert_eq!(got.disk_fix, Some(b'C'));
    }

    #[test]
    fn a_system_managed_page_file_with_room_to_grow_is_not_warned_of() {
        // 16 GB of memory, the page file small now (a 20 GiB limit) but
        // able to grow 28 GiB on a drive with 100 GiB free: 14 + 28 = 42 GiB.
        let files = [file(b'C', 4 * GIB, 32 * GIB)];
        let got = advice(
            Some(commit(6 << 10, 20 << 10)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 100 * GIB)],
        );
        assert_eq!(got, PageFileAdvice::default());
    }

    #[test]
    fn a_small_fixed_page_file_is_warned_of_on_a_drive_with_room() {
        // A fixed 8 GB page file on 16 GB: a 24 GiB limit, 8 GiB in use,
        // no growth: 16 GiB free, 8 GiB short. The drive is not the cause.
        let files = [file(b'C', 8 * GIB, 8 * GIB)];
        let got = advice(
            Some(commit(8 << 10, 24 << 10)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 100 * GIB)],
        );
        assert_eq!(got.low_disk, None);
        assert_eq!(got.disk_fix, None);
        assert_eq!(
            got.tight.map(|t| (t.free_mib, t.short_gib)),
            Some((16 << 10, 8))
        );
    }

    #[test]
    fn disk_limited_growth_above_reserve_points_to_freeing_space_on_that_drive() {
        // Limit 20 GiB, used 8 GiB, system-managed 4 -> 32 GiB on C: with 4 GiB
        // free: above the 2 GiB drive warning, so low_disk is None, yet disk
        // space caps usable growth to 2 GiB (14 GiB headroom < 24 GiB).
        let files = [file(b'C', 4 * GIB, 32 * GIB)];
        let got = advice(
            Some(commit(8 << 10, 20 << 10)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 4 * GIB)],
        );
        assert_eq!(got.low_disk, None);
        assert_eq!(
            got.tight,
            Some(CommitTight {
                used_mib: 8 << 10,
                limit_mib: 20 << 10,
                free_mib: 14 << 10,
                short_gib: 10
            })
        );
        assert_eq!(got.disk_fix, Some(b'C'));

        // Control: a growable page file whose own maximum (not disk free space)
        // limits headroom points to page-file size instead.
        let small_max = [file(b'C', 4 * GIB, 6 * GIB)];
        let size_limited = advice(
            Some(commit(8 << 10, 20 << 10)),
            Some(&small_max),
            Some(b'C'),
            &[(b'C', 50 * GIB)],
        );
        assert_eq!(size_limited.low_disk, None);
        assert_eq!(size_limited.disk_fix, None);
        assert_eq!(
            size_limited.tight.map(|t| (t.free_mib, t.short_gib)),
            Some((14 << 10, 10))
        );
    }

    #[test]
    fn a_32_gb_pc_with_a_large_limit_is_not_warned_of() {
        // 48,453 - 18,700 = 29,753 MiB free without any growth.
        let files = [file(b'C', 16 * GIB, 16 * GIB)];
        let got = advice(
            Some(commit(18_700, 48_453)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 200 * GIB)],
        );
        assert_eq!(got, PageFileAdvice::default());
    }

    #[test]
    fn the_commit_warning_starts_one_mib_below_what_a_run_needs() {
        assert_eq!(commit_headroom_warning(commit(0, 24 << 10), 0), None);
        assert_eq!(
            commit_headroom_warning(commit(1, 24 << 10), 0).map(|t| (t.free_mib, t.short_gib)),
            Some(((24 << 10) - 1, 1))
        );
        // Growth counts as free commit.
        assert_eq!(commit_headroom_warning(commit(1, 24 << 10), MIB), None);
        // More in use than the limit (the limit read a moment later) is none free.
        assert_eq!(
            commit_headroom_warning(commit(40 << 10, 30 << 10), 0)
                .map(|t| (t.free_mib, t.short_gib)),
            Some((0, 24))
        );
        assert_eq!(
            commit_headroom_warning(
                SystemCommit {
                    used: 0,
                    limit: u64::MAX
                },
                u64::MAX
            ),
            None
        );
    }

    #[test]
    fn the_drive_warning_starts_below_two_gib_and_only_where_a_file_can_grow() {
        let grows = [file(b'C', GIB, 2 * GIB)];
        let low = |free: u64| advice(None, Some(&grows), None, &[(b'C', free)]).low_disk;
        assert_eq!(low(2 * GIB), None);
        assert_eq!(
            low(2 * GIB - 1),
            Some(LowDisk {
                drive: b'C',
                free_mib: (2 << 10) - 1
            })
        );
        // A full drive whose page file is at its maximum is not asked to grow it.
        let fixed = [file(b'D', GIB, GIB)];
        assert_eq!(
            advice(None, Some(&fixed), None, &[(b'D', 0)]).low_disk,
            None
        );
        // The fixed file's full drive is passed over for the one that must grow.
        let files = [
            file(b'D', GIB, GIB),
            file(b'E', GIB, 5 * GIB),
            file(b'C', GIB, 9 * GIB),
        ];
        let free = [(b'D', 0), (b'E', GIB), (b'C', 50 * GIB)];
        assert_eq!(
            advice(None, Some(&files), None, &free).low_disk,
            Some(LowDisk {
                drive: b'E',
                free_mib: 1 << 10
            })
        );
        // No page file, a growable one without a drive letter, or a drive
        // whose free space is unknown: nothing to warn of.
        assert_eq!(
            advice(None, Some(&[]), Some(b'C'), &[(b'C', 0)]).low_disk,
            None
        );
        let unnamed = [PageFile {
            drive: None,
            size: GIB,
            most: 4 * GIB,
        }];
        assert_eq!(advice(None, Some(&unnamed), None, &[]).low_disk, None);
        assert_eq!(advice(None, Some(&grows), None, &[]).low_disk, None);
    }

    #[test]
    fn without_the_page_files_the_system_drive_is_checked_and_the_commit_is_not() {
        // Page files unread: the system drive alone decides the drive warning,
        // and even a tight commit is not warned of (its growth is unknown).
        let got = advice(
            Some(commit(9_200, 16 << 10)),
            None,
            Some(b'C'),
            &[(b'C', GIB)],
        );
        assert_eq!(
            got.low_disk,
            Some(LowDisk {
                drive: b'C',
                free_mib: 1 << 10
            })
        );
        assert_eq!(got.tight, None);
        assert_eq!(
            advice(None, None, Some(b'C'), &[(b'C', 100 * GIB)]),
            PageFileAdvice::default()
        );
        assert_eq!(
            advice(None, None, None, &[(b'C', 0)]),
            PageFileAdvice::default()
        );
        // Page files read but the commit not: no commit warning either.
        let files = [file(b'C', 8 * GIB, 8 * GIB)];
        assert_eq!(
            advice(None, Some(&files), Some(b'C'), &[(b'C', 100 * GIB)]),
            PageFileAdvice::default()
        );
    }

    #[test]
    fn growth_counts_per_drive_and_keeps_two_gib_free_on_each() {
        // C: may grow 28 GiB but has 7 GiB free: 5 GiB usable past the 2 GiB
        // reserve. D: may grow 2 GiB with 100 GiB free: all of it. E: full
        // (1 GiB < 2 GiB), F: fixed. 7 GiB of growth on a 20 GiB limit with
        // 4 GiB in use: 23 GiB free, 1 short.
        let files = [
            file(b'C', 4 * GIB, 32 * GIB),
            file(b'D', GIB, 3 * GIB),
            file(b'E', GIB, 9 * GIB),
            file(b'F', 8 * GIB, 8 * GIB),
        ];
        let free = [
            (b'C', 7 * GIB),
            (b'D', 100 * GIB),
            (b'E', GIB),
            (b'F', 500 * GIB),
        ];
        let got = advice(
            Some(commit(4 << 10, 20 << 10)),
            Some(&files),
            Some(b'C'),
            &free,
        );
        assert_eq!(
            got.low_disk,
            Some(LowDisk {
                drive: b'E',
                free_mib: 1 << 10
            })
        );
        assert_eq!(
            got.tight.map(|t| (t.free_mib, t.short_gib)),
            Some((23 << 10, 1))
        );
    }

    #[test]
    fn the_reserve_is_larps_page_file_drive_reserve_and_a_run_needs_24_gib() {
        assert_eq!(super::DISK_RESERVE_MIB, 2 << 10);
        assert_eq!(super::RUN_COMMIT_MIB >> 10, 24);
    }
}
