//! NVIDIA's shader heap for this executable, as the app read it from the
//! driver profile at the start, kept for the device-removal report: with the
//! heap at the driver's 512 MiB a removal minutes into play is the known one
//! (#2925), and the report is where a reader looks for the cause.

use std::sync::OnceLock;

/// NVIDIA's PCI vendor id, as a DXGI adapter's `VendorId`.
const NVIDIA: u32 = 0x10DE;

/// Whether `larp nv-profile --mb`, which writes by executable name, changes
/// the profile the driver applies to larp's executable (as the app found it
/// at the start).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// larp's own profile applies, or none yet: the command raises the heap
    /// when the executable that was started runs it, since it writes for its
    /// own name (a renamed copy asking through `larp.exe` would change
    /// `larp.exe`'s profile and leave its own name out). Inside: how an
    /// Administrator PowerShell runs that executable, if its path is known.
    Ours(Option<String>),
    /// Another program's profile, by its name: the plain command is refused
    /// there, and with `--allow-existing-profile` it changes that profile for
    /// every program in it.
    Existing(String),
    /// The driver matches the executable by its full path to another profile
    /// than its name finds: the command's write does not reach it.
    ByPath,
}

/// The heap in MiB as read at the start (`None` inside: the profile sets
/// none, the driver's 512 MiB) and whose profile it is. Not set: nobody read
/// it (no NVIDIA driver).
static HEAP: OnceLock<(Option<u32>, Target)> = OnceLock::new();

/// The size from which the heap is not the suspect.
const ROOMY_MB: u32 = 1024;

/// The card memory, MiB, from which the larger heap is advised (as the
/// first-start advice has it).
const LARGE_CARD_MB: u64 = 11000;

/// Told once by the app when it has read the driver profile.
pub fn shader_heap_is(mb: Option<u32>, target: Target) {
    let _ = HEAP.set((mb, target));
}

/// Whether the heap read at the start is the one the host device runs on:
/// the profile is read from NVIDIA's Windows driver, so only an NVIDIA
/// adapter under native Windows (not Wine, where another card or driver may
/// stand behind the same vendor id) has it.
fn heap_applies(vendor: u32, wine: bool) -> bool {
    vendor == NVIDIA && !wine
}

/// The line for a device removal: none when the heap was not read or is at
/// least [`ROOMY_MB`]; else what it is and, for a card with `card_mb` of
/// memory, how to raise it. Only larp's own profile gets the plain command,
/// with the started executable named in full; for another one the words are
/// those of the start's advice and the menu.
fn note(heap: Option<&(Option<u32>, Target)>, card_mb: u64) -> Option<String> {
    let (mb, target) = heap?;
    if mb.is_some_and(|mb| mb >= ROOMY_MB) {
        return None;
    }
    let is = mb.map_or_else(|| "the driver's default 512 MiB".to_owned(), |mb| format!("{mb} MiB"));
    let advised = if card_mb < LARGE_CARD_MB { 1024 } else { 2048 };
    let fix = match target {
        Target::Ours(Some(run)) => format!(
            "`{run} nv-profile --mb {advised}` from an Administrator PowerShell raises it (takes \
             effect at the next start)"
        ),
        Target::Ours(None) => format!(
            "`nv-profile --mb {advised}`, run as Administrator with the executable larp was \
             started from (not another copy or name), raises it (takes effect at the next start)"
        ),
        Target::Existing(name) => format!(
            "larp's executable is in the NVIDIA profile \"{name}\" of other programs, where larp \
             nv-profile changes nothing unless asked to; the [advisor] lines at the start give the choices"
        ),
        Target::ByPath => "the driver matches larp's executable by its full path to a profile larp \
             nv-profile does not write; change that profile's shader heap in NVIDIA Profile Inspector"
            .to_owned(),
    };
    Some(format!(
        "device removal with NVIDIA's shader heap at {is}: a known cause of 0x887A0005 minutes \
         into play; {fix}"
    ))
}

/// Called once when the host device is found removed, with the card's
/// memory in bytes and the host adapter's vendor id: says [`note`] in the
/// log, if there is one and the heap is the host's ([`heap_applies`]).
pub(crate) fn note_removal(card_bytes: u64, vendor: u32, wine: bool) {
    if !heap_applies(vendor, wine) {
        return;
    }
    if let Some(line) = note(HEAP.get(), card_bytes >> 20) {
        tracing::error!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LARP: &str = r"D:\Games\Larp\bin\larp.exe";

    fn ours(mb: Option<u32>) -> Option<(Option<u32>, Target)> {
        Some((mb, Target::Ours(Some(LARP.to_owned()))))
    }

    #[test]
    fn a_heap_nobody_read_says_nothing() {
        assert_eq!(note(None, 8192), None);
    }

    #[test]
    fn a_roomy_heap_says_nothing() {
        assert_eq!(note(ours(Some(1024)).as_ref(), 8192), None);
        assert_eq!(note(ours(Some(2048)).as_ref(), 24576), None);
        assert_eq!(note(Some(&(Some(2048), Target::ByPath)), 8192), None);
    }

    #[test]
    fn the_default_heap_is_named_with_the_size_for_the_card() {
        let small = note(ours(None).as_ref(), 8192).unwrap();
        assert!(small.contains("default 512 MiB") && small.contains("--mb 1024"), "{small}");
        let large = note(ours(None).as_ref(), 24576).unwrap();
        assert!(large.contains("--mb 2048"), "{large}");
    }

    #[test]
    fn a_heap_set_too_small_is_named_by_its_size() {
        let line = note(ours(Some(768)).as_ref(), 12288).unwrap();
        assert!(line.contains("at 768 MiB") && line.contains("--mb 2048"), "{line}");
    }

    /// The command writes for the name of the executable that runs it, so
    /// the report names the one that was started: `larp.exe` in the ordinary
    /// case, and a renamed copy by its own path, never through `larp.exe`
    /// (which would change that name's profile and leave the copy's out).
    #[test]
    fn the_command_names_the_executable_that_was_started() {
        let line = note(ours(None).as_ref(), 8192).unwrap();
        assert!(line.contains(&format!("`{LARP} nv-profile --mb 1024`")), "{line}");

        let copy = r"D:\Games\Larp\bin\unlisted.exe";
        let read = (None, Target::Ours(Some(copy.to_owned())));
        let line = note(Some(&read), 8192).unwrap();
        assert!(line.contains(&format!("`{copy} nv-profile --mb 1024`")), "{line}");
        assert!(!line.contains("larp.exe") && !line.contains("`larp nv-profile"), "{line}");

        let quoted = (None, Target::Ours(Some(r"& 'C:\My Games\unlisted.exe'".to_owned())));
        let line = note(Some(&quoted), 24576).unwrap();
        assert!(line.contains(r"`& 'C:\My Games\unlisted.exe' nv-profile --mb 2048`"), "{line}");
    }

    /// No path to name: the report says which executable has to run it,
    /// and gives no line that a shell would resolve to `larp.exe`.
    #[test]
    fn an_unknown_executable_gets_no_bare_larp_command() {
        let line = note(Some(&(None, Target::Ours(None))), 8192).unwrap();
        assert!(line.contains("`nv-profile --mb 1024`") && line.contains("started from"), "{line}");
        assert!(!line.contains("larp nv-profile") && !line.contains("larp.exe"), "{line}");
    }

    /// Another program's profile: the plain command is refused there, so it
    /// is not offered; the start's advice is.
    #[test]
    fn an_existing_profile_gets_no_plain_command() {
        let read = (None, Target::Existing("Some Other Game".to_owned()));
        let line = note(Some(&read), 8192).unwrap();
        assert!(line.contains("default 512 MiB"), "{line}");
        assert!(line.contains("\"Some Other Game\"") && line.contains("[advisor]"), "{line}");
        assert!(!line.contains("--mb"), "{line}");
    }

    /// A full-path profile at 768 MiB: `--mb` would write the name's
    /// profile and leave this one as it is, so it is not offered.
    #[test]
    fn a_profile_matched_by_path_gets_no_plain_command() {
        let line = note(Some(&(Some(768), Target::ByPath)), 8192).unwrap();
        assert!(line.contains("at 768 MiB") && line.contains("NVIDIA Profile Inspector"), "{line}");
        assert!(!line.contains("--mb"), "{line}");
    }

    #[test]
    fn the_heap_is_the_hosts_only_on_nvidia_under_windows() {
        assert!(heap_applies(NVIDIA, false), "the control: NVIDIA on Windows");
        assert!(!heap_applies(NVIDIA, true), "NVIDIA's id under Wine");
        for other in [0x1002, 0x8086, 0] {
            assert!(!heap_applies(other, false), "{other:#06x}");
            assert!(!heap_applies(other, true), "{other:#06x} under Wine");
        }
    }
}
