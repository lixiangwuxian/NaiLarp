//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry's name is split into its first two hex digits and the rest.
//!   Native Windows uses a directory for the adapter, driver and PIX mode,
//!   or keeps blobs in process if that identity is unavailable.
//!   Each file has a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by two writer threads below normal priority
//!   fed by one queue ([`WriterQueue`]), to a temporary name and renamed
//!   when complete: a file under an entry's name is always whole. Two
//!   entries are written at once, never two of one name, and the list of
//!   the title's creations is saved only once every entry queued before it
//!   is written. Admission to [`WriterQueue`] is bounded at
//!   [`PENDING_WRITE_BYTES_CAP`] across queued and in-flight writes
//!   independently of compile pacing: [`keep_in`] never blocks, latency-sensitive
//!   producers skip disk persistence with a counter when full (keeping the
//!   pipeline usable), and background pipeline selection paces itself via
//!   [`writer_pace`] at [`PENDING_WRITE_PACE_BYTES`] inside `make::next_paced_in`
//!   instead of parking worker threads on a separate condvar — so every idle
//!   worker remains available for urgent work across membership changes and
//!   bounded background progress resumes after [`WRITER_STALL_TIMEOUT`] if disk
//!   writes stall completely. The locks shared with creation are the map of
//!   blobs still queued and the queue's own, each held for a lookup, an insert
//!   or a removal and never over a disk call. What the queue holds when the
//!   process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
#[cfg(test)]
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_DRIVER_INTERNAL_ERROR,
};
use windows::core::{Error, HRESULT};

/// The saturating decimal parser shared with the other numeric env
/// readers.
use larp_core::config::parse_saturating_u128;

#[cfg(test)]
#[path = "blobs/hardware_test.rs"]
mod hardware_test;
#[cfg(test)]
#[path = "blobs/tests.rs"]
pub(super) mod tests;

/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
    pub(crate) pix: bool,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device and its capture mode have been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

enum Scope<'a> {
    NativeWindows(Option<WindowsIdentity>),
    Wine { pix: bool, vkd3d: Option<&'a str> },
}

type Pending = Mutex<HashMap<String, Arc<[u8]>>>;

struct Store {
    entries: Option<PathBuf>,
    /// Entries awaiting the writer, or retained for this process when the
    /// native device's identity could not be established.
    pending: Arc<Pending>,
    /// What `pending` retains for this process, with no `entries`
    /// ([`retain`]): untouched while there is a writer. Always locked after
    /// `pending`.
    retained: Mutex<Retained>,
    /// The most bytes `retained` holds ([`retain`]): [`retained_cap_now`]
    /// for the run's store, given outright by tests so that none of them
    /// depends on `LARP_PIPELINE_BLOBS_MEMORY_MB` in the environment.
    retained_cap: u64,
}

/// The blobs retained in process with no folder for them ([`retain`]):
/// their names oldest first with their sizes, and the sum of those.
#[derive(Default)]
struct Retained {
    order: VecDeque<(String, usize)>,
    bytes: u64,
}

/// What [`retain`] holds at most when `LARP_PIPELINE_BLOBS_MEMORY_MB` is not set.
const RETAINED_MB_DEFAULT: u64 = 1024;

/// What the blobs retained in process may take, in bytes
/// (`LARP_PIPELINE_BLOBS_MEMORY_MB`, [`RETAINED_MB_DEFAULT`] if unset or
/// not a number; 0 retains none). Unbounded, a run of 94,000 pipelines
/// kept 4.9 GB of blobs it would mostly never read again.
///
/// No upper bound is documented for an explicit value, and the
/// `saturating_mul` this already had makes an enormous one saturate to
/// `u64::MAX` bytes -- effectively unbounded, which the explicit value
/// asked for. Parsed as `u128` and capped there, so such a value past
/// `u64` megabytes saturates the same way instead of reading as the
/// default.
fn retained_cap(value: Option<&str>) -> u64 {
    let mb = value
        .and_then(parse_saturating_u128)
        .unwrap_or(u128::from(RETAINED_MB_DEFAULT));
    mb.saturating_mul(1 << 20).min(u128::from(u64::MAX)) as u64
}



fn retained_cap_now() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| retained_cap(std::env::var("LARP_PIPELINE_BLOBS_MEMORY_MB").ok().as_deref()))
}

/// Retains `blob` under `name` in `map` for this process, the oldest
/// evicted first to keep at most `cap` bytes of blobs; one already under
/// `name` (a refused blob replaced) leaves first, so each name is counted
/// once. A blob larger than `cap` is not retained (and with `cap` 0 none
/// is): it is made again when asked for.
fn retain(map: &mut HashMap<String, Arc<[u8]>>, retained: &mut Retained, name: &str, blob: Arc<[u8]>, cap: u64) {
    if map.remove(name).is_some()
        && let Some(at) = retained.order.iter().position(|(n, _)| n == name)
        && let Some((_, len)) = retained.order.remove(at)
    {
        retained.bytes -= len as u64;
    }
    let len = blob.len();
    if cap == 0 || len as u64 > cap {
        return;
    }
    map.insert(name.to_owned(), blob);
    retained.order.push_back((name.to_owned(), len));
    retained.bytes += len as u64;
    while retained.bytes > cap {
        let Some((oldest, len)) = retained.order.pop_front() else { break };
        map.remove(&oldest);
        retained.bytes -= len as u64;
    }
}

impl Store {
    fn new(root: &Path, scope: Scope<'_>, retained_cap: u64) -> Self {
        let entries = match scope {
            Scope::NativeWindows(Some(identity)) => {
                let adapter = blake3::Hash::from_bytes(identity.adapter);
                let mode = if identity.pix { "pix" } else { "plain" };
                Some(root.join(format!("blobs-windows-v1-{adapter}-{:016x}-{mode}", identity.driver)))
            }
            Scope::NativeWindows(None) => None,
            Scope::Wine { pix: true, .. } => Some(root.join("blobs-pix")),
            Scope::Wine { pix: false, vkd3d: Some(host) } => Some(root.join(format!("blobs-{host}"))),
            Scope::Wine { pix: false, vkd3d: None } => Some(root.join("blobs")),
        };
        Self { entries, pending: Arc::default(), retained: Mutex::default(), retained_cap }
    }

    fn on_disk(&self, name: &str) -> bool {
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name) {
            return true;
        }
        self.entries.as_ref().is_some_and(|dir| {
            std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
        })
    }
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Store> = OnceLock::new();
    let dir = DIR.get()?;
    if !blobs_on() {
        return None;
    }
    let native = if crate::host::on_wine() { None } else { Some(WINDOWS_IDENTITY.get()?) };
    Some(STORE.get_or_init(|| {
        let scope = match native {
            Some(identity) => Scope::NativeWindows(*identity),
            None => {
                let pix = crate::pix::capturing();
                let vkd3d = if pix { None } else { vkd3d_host() };
                Scope::Wine { pix, vkd3d }
            }
        };
        let store = Store::new(dir, scope, retained_cap_now());
        if let Some(entries) = &store.entries {
            tracing::debug!(folder = %entries.display(), "pipeline blobs: scoped entries");
        } else {
            tracing::warn!("pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
        }
        store
    }))
}

/// Whether compiled pipelines are kept on disk and loaded from there
/// (`LARP_PIPELINE_BLOBS=0` turns that off). Off, every pipeline is made
/// without a blob and none is kept, while the lists of the title's
/// creations are still read and written. Under Wine with Mesa RADV on
/// RDNA2, pipelines made from their blobs drew corrupted geometry and hung
/// the GPU where the same pipelines made anew did not (#732).
fn blobs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = blobs_switch(std::env::var("LARP_PIPELINE_BLOBS").ok().as_deref());
        if !on {
            tracing::info!("pipeline blobs: off (LARP_PIPELINE_BLOBS=0), every pipeline is made anew");
        }
        on
    })
}

/// `LARP_PIPELINE_BLOBS`: `0` or `off` turns the blobs off; unset or any
/// other value keeps them.
fn blobs_switch(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Builds a byte slice from a raw blob pointer and length: empty when `ptr` is null, `len` is
/// 0, or `len` is over `isize::MAX` (more than a slice may hold).
///
/// # Safety
/// When `ptr` is non-null and `0 < len <= isize::MAX as usize`, `ptr` must point to `len`
/// readable, initialized bytes valid for `'a`.
unsafe fn raw_blob_bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        &[]
    } else {
        // SAFETY: caller guarantees `ptr` is valid for `len` initialized bytes.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// `blob`'s bytes, for as long as `blob` is borrowed: empty when its pointer is null or its
/// size is 0 or over `isize::MAX`. Callers treat empty as no blob.
///
/// # Safety
/// The blob's pointer and size, where they pass those checks, describe bytes the blob keeps
/// readable and unmoved while it is alive (the `ID3DBlob` contract).
unsafe fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> &[u8] {
    // SAFETY: caller ensures `blob` is live; null/zero/oversize pointers yield an empty slice.
    unsafe { raw_blob_bytes(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes = unsafe { blob_bytes(&blob) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
    match super::manifest::flush() {
        Some(Ok(entries)) => tracing::debug!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
fn vkd3d_app_cache_config(has_dir: bool, on_wine: bool, blobs_enabled: bool, existing: &str) -> Option<String> {
    if !has_dir || !on_wine || !blobs_enabled {
        return None;
    }
    if existing.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return None;
    }
    Some(if existing.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{existing},{APP_CACHE}") })
}

pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let existing = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    let Some(config) = vkd3d_app_cache_config(true, true, blobs_on(), &existing) else {
        return;
    };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds. The serialized root signature `root` and its static
/// samplers' places (`super::samplers::places`) are one part.
pub(crate) fn name(
    kind: &str,
    root: &[u8],
    places: &super::samplers::Places,
    code: &[&[u8]],
    state: &str,
) -> String {
    let mut h = blake3::Hasher::new();
    let mut part = |bytes: &[&[u8]]| {
        let len: usize = bytes.iter().map(|b| b.len()).sum();
        h.update(&(len as u64).to_le_bytes());
        for b in bytes {
            h.update(b);
        }
    };
    part(&[kind.as_bytes()]);
    part(&[root, places.bytes()]);
    for c in code {
        part(&[c]);
    }
    part(&[state.as_bytes()]);
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// The last pipeline this thread created ([`pipeline_in`]): from its
    /// blob or compiled without one, and the time in the driver's creation
    /// call. Read by [`in_play`].
    static LAST_CREATED: std::cell::Cell<Option<(bool, Duration)>> = const { std::cell::Cell::new(None) };
    /// The name of the pipeline [`pipeline`] was last asked for on this
    /// thread ([`take_last_name`]).
    static LAST_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The name on disk of the pipeline [`pipeline`] was last asked for on this
/// thread, made, loaded or passed over, taken (so `None` until it is asked
/// for another): what `super::manifest` keeps against a title pipeline's key.
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|name| name.borrow_mut().take())
}

/// The folder this run's blobs are kept in: `None` with the blobs off
/// ([`blobs_on`]), without a cache folder, or with blobs kept in process.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    store()?.entries.as_deref()
}

/// Whether the blob named `name` is queued for the writer or on disk
/// ([`Store::on_disk`]): what [`unless_on_disk`] passes a pipeline over for.
pub(crate) fn on_disk(name: &str) -> bool {
    store().is_some_and(|store| store.on_disk(name))
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Runs `f`, which makes one pipeline, and counts the creation it did (if
/// any) towards the in-play split when `waited` says, once it is made, that
/// a title thread waited for it ([`super::make::ready`]). Checked after the
/// creation, so a title thread that started waiting while a worker was
/// already in the driver's call counts too: fresh compiles in play are
/// mostly made by workers while a title thread waits on another thread.
pub(crate) fn in_play<R>(waited: impl FnOnce() -> bool, f: impl FnOnce() -> R) -> R {
    LAST_CREATED.set(None);
    let made = f();
    if let Some((from_blob, driver)) = LAST_CREATED.take()
        && waited()
    {
        let counts = if from_blob {
            &COUNTS.in_play_from_blob
        } else {
            &COUNTS.in_play_compiled
        };
        counts.add(driver);
    }
    made
}

/// Notes a creation for [`in_play`]: with its blob or compiled without one,
/// and the time in the driver's creation call.
fn note_created(from_blob: bool, driver: Duration) {
    LAST_CREATED.set(Some((from_blob, driver)));
}

/// What [`read`] found for a pipeline.
#[derive(Debug)]
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(store: &Store, name: &str) -> Found {
    if let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = &store.entries else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let bytes = std::fs::read(path_of(dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() > HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if whole { Found::Blob(Arc::from(&bytes[HEADER..])) } else { Found::Damaged }
        }
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed; entries skipped from disk
    /// persistence because the writer queue reached its byte cap or because
    /// a single blob exceeded that cap.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    write_skipped_full: AtomicU64,
    write_skipped_oversized: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    /// The most bytes of blobs queued or being written at once.
    pending_bytes_peak: AtomicU64,
    /// Waits of pipeline workers for the writers ([`note_pace_wait`]).
    backpressure_waits: Timed,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// Creation of a pipeline a title thread waited for, by that thread or
    /// a worker ([`in_play`]): with its blob, and compiled without one.
    in_play_from_blob: Timed,
    in_play_compiled: Timed,
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    write_skipped_full: AtomicU64::new(0),
    write_skipped_oversized: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    pending_bytes_peak: AtomicU64::new(0),
    backpressure_waits: Timed::new(),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    in_play_from_blob: Timed::new(),
    in_play_compiled: Timed::new(),
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// In-play creations of one kind (with a blob or compiled without one), with
/// the time in the driver's creation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InPlay {
    pub(crate) n: u64,
    pub(crate) total_ms: f64,
    pub(crate) longest_ms: f64,
}

/// In-play creations from their blob and compiled without one ([`in_play`]).
pub(crate) fn in_play_counts() -> (InPlay, InPlay) {
    let one = |timed: &Timed| InPlay {
        n: timed.n(),
        total_ms: timed.0[1].load(Relaxed) as f64 / 1e3,
        longest_ms: timed.0[2].load(Relaxed) as f64 / 1e3,
    };
    (one(&COUNTS.in_play_from_blob), one(&COUNTS.in_play_compiled))
}

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`])
/// and nothing asked for them: counted by `super::make` once released, so one
/// a draw asked for meanwhile, and that is made after all, is not counted.
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Errors that make further creation attempts on the same device futile.
pub(super) fn device_lost(code: HRESULT) -> bool {
    matches!(
        code,
        DXGI_ERROR_DEVICE_HUNG
            | DXGI_ERROR_DEVICE_REMOVED
            | DXGI_ERROR_DEVICE_RESET
            | DXGI_ERROR_DRIVER_INTERNAL_ERROR
    )
}

/// D3D12 can return a generic error from creation after removing its device.
fn creation_failure(error: Error, removed_reason: impl FnOnce() -> windows::core::Result<()>) -> Error {
    if device_lost(error.code()) {
        return error;
    }
    match removed_reason() {
        Ok(()) => error,
        Err(reason) if device_lost(reason.code()) => reason,
        Err(reason) => {
            tracing::debug!(
                creation_error = %error,
                removal_reason = %reason,
                "pipeline creation: unrecognized GetDeviceRemovedReason result, keeping creation error"
            );
            error
        }
    }
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses the blob) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    device: &ID3D12Device,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(
        store(),
        name,
        kind,
        |blob| {
            // SAFETY: this reads the status of the device that just rejected creation.
            create(blob).map_err(|error| creation_failure(error, || unsafe { device.GetDeviceRemovedReason() }))
        },
        cached_blob,
    )
}

fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    pipeline_in_with(store, writers(), PENDING_WRITE_BYTES_CAP, name, kind, create, cached_blob)
}

fn pipeline_in_with<T>(
    store: Option<&Store>,
    queue: Option<&WriterQueue>,
    cap: u64,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if WARMING.get().0 && kind != "compute" && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, true));
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    let driver = created.elapsed();
                    COUNTS.with_blob[kind].add(driver);
                    note_created(true, driver);
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) if device_lost(e.code()) => return Err(e),
                Err(e) => {
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    let driver = created.elapsed();
    COUNTS.without[kind].add(driver);
    note_created(false, driver);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let Some(store) = store else { return Ok(pso) };
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(&pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => {
            keep_in(store, queue, cap, name, blob, replace);
        }
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    // SAFETY: the blob's own bytes, alive until it is released.
    Ok(Arc::from(unsafe { blob_bytes(&blob) }))
}

/// What the writers are given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { dir: PathBuf, pending: Arc<Pending>, name: String, blob: Arc<[u8]>, replace: bool },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Hard ceiling on bytes of blobs queued for the writers or currently being
/// written ([`WriterQueue::try_push_entry`]): bounds retained blob memory
/// independently of compile pacing even during a burst of urgent or inline
/// misses while the writers are stalled.
const PENDING_WRITE_BYTES_CAP: u64 = 256 << 20;

/// Bytes of queued and in-flight blobs at which background pipeline selection
/// pauses ([`writer_pace`]), leaving 64 MiB of headroom under
/// [`PENDING_WRITE_BYTES_CAP`] for in-flight background compiles and
/// urgent/inline bursts before any blob skips disk.
const PENDING_WRITE_PACE_BYTES: u64 = 192 << 20;

/// How long the writer backlog may stay continuously at or above
/// [`PENDING_WRITE_PACE_BYTES`] before background selection switches to bounded
/// progress (one background compile at a time) so warmup and world entry cannot
/// hang if disk writes stall indefinitely.
const WRITER_STALL_TIMEOUT: Duration = Duration::from_secs(2);

/// The threads writing entries: one slow write (a folder's first entry, a
/// scanner holding a file) does not hold every other.
const WRITERS: usize = 2;

/// Backpressure state reported by the blob writers to background pipeline
/// selection (`super::make::next_paced_in`). Urgent (asked-for) pipelines are
/// never paced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriterPace {
    /// Backlog is below the pacing threshold (or shutdown released pacing):
    /// background workers run up to their full share.
    Open,
    /// Backlog is at or above the pacing threshold and within the stall window:
    /// pause new background job selection for at most this remaining duration
    /// while staying awake for urgent work on the main queue condvar.
    Wait(Duration),
    /// Backlog stayed at or above the pacing threshold past the stall timeout:
    /// allow bounded background progress (one compile at a time) while
    /// [`WriterQueue::try_push_entry`] keeps enforcing [`PENDING_WRITE_BYTES_CAP`].
    Stalled,
}

/// Current pacing state for background pipeline selection ([`WriterQueue::pace`]).
/// Never emits log output so callers holding `make::QUEUE` (and worker threads)
/// cannot block on a slow log sink; if a stall occurs, [`WriterQueue::pace_at`]
/// records it for [`report_writer_warnings`].
pub(crate) fn writer_pace() -> WriterPace {
    QUEUE.pace()
}

/// Emits any pending once-only writer warnings (stall, queue-full skip,
/// oversized-blob skip) recorded by [`writer_pace`] and
/// [`WriterQueue::try_push_entry`]. Called only from reporting and shutdown
/// paths (`make::progress`, [`end`]) outside both `make::QUEUE` and
/// `WriterQueue::state` — never from [`save_soon`] (host submission) or
/// compile workers.
pub(crate) fn report_writer_warnings() {
    QUEUE.emit_pending_warnings();
}

/// Records time a background pipeline worker waited in `super::make` for the
/// blob writers to drop below [`PENDING_WRITE_PACE_BYTES`].
pub(crate) fn note_pace_wait(waited: Duration) {
    COUNTS.backpressure_waits.add(waited);
}

/// Outcome of trying to admit a blob entry into [`WriterQueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admitted {
    /// Bytes reserved in `QueueState::bytes` and entry queued for the writers.
    Queued,
    /// Skipped because adding this entry would exceed the byte cap.
    Full,
    /// Skipped because this single entry is larger than the byte cap.
    Oversized,
    /// Skipped because the queue is closed.
    Closed,
}

/// The writers' queue and what they are doing.
struct QueueState {
    /// Jobs not started, in the order given.
    jobs: VecDeque<Job>,
    /// The names of the entries being written now: a later entry of one of
    /// these names waits, so that the later blob is the one left on disk.
    writing: Vec<String>,
    /// A writer is saving the list ([`Job::Created`]): no job starts meanwhile.
    saving: bool,
    /// Bytes of the blobs queued or being written (reserved on admission,
    /// released only on [`finished`]).
    bytes: u64,
    /// When the backlog first reached the pacing threshold without yet dipping
    /// back below it (or being released/closed).
    paced_since: Option<Instant>,
    /// Entries rejected on this queue because adding them would exceed `cap`.
    skipped_full: u64,
    /// Entries rejected on this queue because a single blob exceeded `cap`.
    skipped_oversized: u64,
    /// The run is ending ([`end`]): no worker paces for the writers any more.
    released: bool,
    /// No job is queued any more; the writers leave once none is left.
    closed: bool,
}

impl QueueState {
    const fn new() -> Self {
        Self {
            jobs: VecDeque::new(),
            writing: Vec::new(),
            saving: false,
            bytes: 0,
            paced_since: None,
            skipped_full: 0,
            skipped_oversized: 0,
            released: false,
            closed: false,
        }
    }
}

/// Whether background pipeline selection paces for the writers: the queue
/// holds `cap` bytes or more (non-zero, and not once the run is ending).
fn must_wait(s: &QueueState, cap: u64) -> bool {
    !s.released && !s.closed && s.bytes > 0 && s.bytes >= cap
}

/// Takes the job a writer may start now, if any, and marks it started:
/// entries in the order given, as many at once as there are writers but
/// never two of one name; the save of the list once every entry before it
/// is written, and nothing after it before it is done.
fn next_job(s: &mut QueueState) -> Option<Job> {
    if s.saving {
        return None;
    }
    match s.jobs.front()? {
        Job::Created if !s.writing.is_empty() => None,
        Job::Created => {
            s.saving = true;
            s.jobs.pop_front()
        }
        Job::Entry { name, .. } if s.writing.contains(name) => None,
        Job::Entry { name, .. } => {
            let name = name.clone();
            s.writing.push(name);
            s.jobs.pop_front()
        }
    }
}

/// Marks `job`, taken by [`next_job`], done: written (or failed), or the
/// list saved.
fn finished(s: &mut QueueState, job: &Job) {
    match job {
        Job::Entry { name, blob, .. } => {
            if let Some(at) = s.writing.iter().position(|n| n == name) {
                s.writing.swap_remove(at);
            }
            s.bytes = s.bytes.saturating_sub(blob.len() as u64);
        }
        Job::Created => s.saving = false,
    }
}

/// What [`WriterQueue::now`] reads: for the counts' line and tests.
struct QueueNow {
    bytes: u64,
    paced: bool,
    #[cfg(test)]
    skipped_full: u64,
    #[cfg(test)]
    skipped_oversized: u64,
}

/// The jobs for the writer threads ([`run_writer`]), and the pacing state read
/// by background pipeline selection (`super::make::next_paced_in`). Its lock is
/// held for a push, a pace check, a take or a finish, never over a disk call or
/// a creation.
///
/// Lock order:
/// - `Store::pending` -> `WriterQueue::state` (in [`keep_in`])
/// - `super::make::QUEUE` -> `WriterQueue::state` (when `next_paced_in` checks
///   [`writer_pace`])
/// - `WriterQueue::state` is always released before calling `on_room`
///   (`super::make::wake_workers`), which locks and releases `super::make::QUEUE`.
pub(super) struct WriterQueue {
    state: Mutex<QueueState>,
    /// Backlog threshold at which background pipeline selection pauses.
    pace_cap: u64,
    /// How long `bytes >= pace_cap` may persist before bounded progress resumes.
    stall_timeout: Duration,
    /// Fast-path mirror of `must_wait(&state, self.pace_cap)` so workers skip
    /// locking when below the pacing threshold. Release stores under `state`
    /// pair with the Acquire load in [`WriterQueue::pace_at`].
    full: AtomicBool,
    /// Pending once-only stall warning recorded by [`WriterQueue::pace_at`] and
    /// emitted by [`WriterQueue::emit_pending_warnings`] outside all locks:
    /// `0` = none recorded, `1..u64::MAX` = queued bytes + 1 waiting to be
    /// logged, `u64::MAX` = already emitted.
    stall_warning: AtomicU64,
    /// Pending once-only queue-full skip warning recorded by
    /// [`WriterQueue::try_push_entry`] and emitted by
    /// [`WriterQueue::emit_pending_warnings`] outside all locks:
    /// `0` = none recorded, `1..u64::MAX` = `cap + 1` waiting to be logged,
    /// `u64::MAX` = already emitted.
    full_warning: AtomicU64,
    /// Pending once-only oversized-blob skip warning recorded by
    /// [`WriterQueue::try_push_entry`] and emitted by
    /// [`WriterQueue::emit_pending_warnings`] outside all locks:
    /// `0` = none recorded, `1..u64::MAX` = `bytes + 1` waiting to be logged,
    /// `u64::MAX` = already emitted.
    oversized_warning: AtomicU64,
    /// Cap in MiB accompanying [`WriterQueue::oversized_warning`]; written once
    /// under `state` before the Release publication on `oversized_warning`.
    oversized_cap_mib: AtomicU64,
    /// Wakes writers: a job queued, a job finished, or closed.
    work: Condvar,
}

impl WriterQueue {
    const fn new() -> Self {
        Self::with_pacing_config(PENDING_WRITE_PACE_BYTES, WRITER_STALL_TIMEOUT)
    }

    const fn with_pacing_config(pace_cap: u64, stall_timeout: Duration) -> Self {
        Self {
            state: Mutex::new(QueueState::new()),
            pace_cap,
            stall_timeout,
            full: AtomicBool::new(false),
            stall_warning: AtomicU64::new(0),
            full_warning: AtomicU64::new(0),
            oversized_warning: AtomicU64::new(0),
            oversized_cap_mib: AtomicU64::new(0),
            work: Condvar::new(),
        }
    }

    #[cfg(test)]
    pub(super) const fn with_pacing(pace_cap: u64, stall_timeout: Duration) -> Self {
        Self::with_pacing_config(pace_cap, stall_timeout)
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reserves `blob.len()` bytes against `cap` and queues an entry job, or
    /// rejects it without blocking when closed, oversized (`len > cap`), or
    /// full (`bytes + len > cap`). Bytes remain reserved across in-flight
    /// writes until [`WriterQueue::finish_with`].
    fn try_push_entry(&self, job: Job, cap: u64) -> Admitted {
        let len = match &job {
            Job::Entry { blob, .. } => blob.len() as u64,
            Job::Created => 0,
        };
        let mut s = self.lock();
        if s.closed {
            return Admitted::Closed;
        }
        if len > cap {
            s.skipped_oversized += 1;
            if self.oversized_warning.load(Relaxed) == 0 {
                let encoded = len.saturating_add(1).min(u64::MAX - 1);
                // Single writer under `self.state`: written once before the
                // Release CAS on `oversized_warning` so `emit_pending_warnings`
                // reads it after Acquire/AcqRel without locking.
                self.oversized_cap_mib.store(cap >> 20, Relaxed);
                // Release: pairs with Acquire/AcqRel in `emit_pending_warnings`.
                let _ = self
                    .oversized_warning
                    .compare_exchange(0, encoded, Release, Relaxed);
            }
            return Admitted::Oversized;
        }
        if len > cap.saturating_sub(s.bytes) {
            s.skipped_full += 1;
            let encoded = cap.saturating_add(1).min(u64::MAX - 1);
            // Release: pairs with Acquire/AcqRel in `emit_pending_warnings`.
            let _ = self
                .full_warning
                .compare_exchange(0, encoded, Release, Relaxed);
            return Admitted::Full;
        }
        s.bytes = s.bytes.saturating_add(len);
        COUNTS.pending_bytes_peak.fetch_max(s.bytes, Relaxed);
        s.jobs.push_back(job);
        let full = must_wait(&s, self.pace_cap);
        if full && s.paced_since.is_none() {
            s.paced_since = Some(Instant::now());
        }
        // Release: pairs with the Acquire load in `pace_at`.
        self.full.store(full, Release);
        drop(s);
        self.work.notify_all();
        Admitted::Queued
    }

    /// Queues a [`Job::Created`] barrier (carries no blob bytes and is not
    /// subject to the blob byte cap); returns `false` once closed.
    fn push_created(&self) -> bool {
        let mut s = self.lock();
        if s.closed {
            return false;
        }
        s.jobs.push_back(Job::Created);
        drop(s);
        self.work.notify_all();
        true
    }

    /// Current pacing state for background pipeline selection at `now`.
    fn pace_at(&self, now: Instant) -> WriterPace {
        // Acquire: pairs with Release stores in `try_push_entry`, `finish_with`,
        // `release_with`, and `close_with`.
        if !self.full.load(Acquire) {
            return WriterPace::Open;
        }
        let mut s = self.lock();
        if !must_wait(&s, self.pace_cap) {
            s.paced_since = None;
            self.full.store(false, Release);
            return WriterPace::Open;
        }
        let since = *s.paced_since.get_or_insert(now);
        let elapsed = now.saturating_duration_since(since);
        if elapsed >= self.stall_timeout {
            let encoded = s.bytes.saturating_add(1).min(u64::MAX - 1);
            // Release: pairs with Acquire/AcqRel in `emit_pending_warnings`.
            let _ = self
                .stall_warning
                .compare_exchange(0, encoded, Release, Relaxed);
            WriterPace::Stalled
        } else {
            WriterPace::Wait(self.stall_timeout - elapsed)
        }
    }

    /// Emits any pending once-only writer warnings (stall, queue-full skip,
    /// oversized-blob skip) recorded by [`WriterQueue::pace_at`] and
    /// [`WriterQueue::try_push_entry`], outside both `make::QUEUE` and
    /// `WriterQueue::state`. Returns how many warnings were emitted.
    pub(super) fn emit_pending_warnings(&self) -> usize {
        let mut emitted = 0;
        // Acquire/AcqRel: pairs with the Release CAS in `pace_at`.
        let cur = self.stall_warning.load(Acquire);
        if cur != 0
            && cur != u64::MAX
            && self
                .stall_warning
                .compare_exchange(cur, u64::MAX, AcqRel, Relaxed)
                .is_ok()
        {
            let bytes = cur - 1;
            tracing::warn!(
                queued_mib = bytes >> 20,
                stall_ms = self.stall_timeout.as_millis() as u64,
                "pipeline blobs: writers made no room, continuing background pipelines one at a time \
                 while keeping the write byte cap (said once)"
            );
            emitted += 1;
        }
        // Acquire/AcqRel: pairs with the Release CAS in `try_push_entry`.
        let cur = self.full_warning.load(Acquire);
        if cur != 0
            && cur != u64::MAX
            && self
                .full_warning
                .compare_exchange(cur, u64::MAX, AcqRel, Relaxed)
                .is_ok()
        {
            let cap = cur - 1;
            tracing::warn!(
                cap_mib = cap >> 20,
                "pipeline blobs: writer queue full, skipping disk persistence for a blob (said once); \
                 the pipeline remains usable and will compile again on a later run"
            );
            emitted += 1;
        }
        // Acquire/AcqRel: pairs with the Release CAS in `try_push_entry`, which
        // writes `oversized_cap_mib` once under `self.state` before publishing.
        let cur = self.oversized_warning.load(Acquire);
        if cur != 0
            && cur != u64::MAX
            && self
                .oversized_warning
                .compare_exchange(cur, u64::MAX, AcqRel, Relaxed)
                .is_ok()
        {
            let bytes = cur - 1;
            let cap_mib = self.oversized_cap_mib.load(Relaxed);
            tracing::warn!(
                bytes,
                cap_mib,
                "pipeline blobs: a blob exceeds the writer queue cap, skipping disk persistence \
                 (said once); the pipeline remains usable and will compile again on a later run"
            );
            emitted += 1;
        }
        emitted
    }

    /// Current pacing state for background pipeline selection.
    pub(super) fn pace(&self) -> WriterPace {
        self.pace_at(Instant::now())
    }

    /// The next job for a writer, waiting until one may start ([`next_job`]);
    /// `None` once closed with none left.
    fn take(&self) -> Option<Job> {
        let mut s = self.lock();
        loop {
            if let Some(job) = next_job(&mut s) {
                return Some(job);
            }
            if s.closed && s.jobs.is_empty() {
                return None;
            }
            s = self.work.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// A writer is done with `job`, taken by [`WriterQueue::take`]; calls
    /// `on_room` outside the lock if the backlog just dropped below `pace_cap`.
    fn finish_with(&self, job: &Job, on_room: impl FnOnce()) {
        let wake = {
            let mut s = self.lock();
            finished(&mut s, job);
            let now_full = must_wait(&s, self.pace_cap);
            if !now_full {
                s.paced_since = None;
            }
            // Release: pairs with Acquire load in `pace_at`; `on_room` then
            // synchronizes under `make::QUEUE` before notifying workers.
            let was_full = self.full.swap(now_full, Release);
            was_full && !now_full
        };
        self.work.notify_all();
        if wake {
            on_room();
        }
    }

    /// Convenience wrapper for unit tests that ignore the room wakeup.
    #[cfg(test)]
    fn finish(&self, job: &Job) {
        self.finish_with(job, || {});
    }

    /// The run is ending: no worker paces for the writers any more, and
    /// `on_room` wakes any waiting workers outside the lock. Jobs that fit the
    /// hard cap are still queued and written.
    fn release_with(&self, on_room: impl FnOnce()) {
        let mut s = self.lock();
        s.released = true;
        s.paced_since = None;
        self.full.store(false, Release);
        drop(s);
        on_room();
    }

    /// Production [`WriterQueue::release_with`].
    fn release(&self) {
        self.release_with(super::make::wake_workers);
    }

    /// No job is queued any more: the writers leave once the queue is empty,
    /// and `on_room` wakes any waiting workers outside the lock.
    #[cfg(test)]
    fn close_with(&self, on_room: impl FnOnce()) {
        let mut s = self.lock();
        s.closed = true;
        s.paced_since = None;
        self.full.store(false, Release);
        drop(s);
        self.work.notify_all();
        on_room();
    }

    #[cfg(test)]
    fn close(&self) {
        self.close_with(|| {});
    }

    fn now(&self) -> QueueNow {
        let s = self.lock();
        QueueNow {
            bytes: s.bytes,
            paced: must_wait(&s, self.pace_cap),
            #[cfg(test)]
            skipped_full: s.skipped_full,
            #[cfg(test)]
            skipped_oversized: s.skipped_oversized,
        }
    }

    #[cfg(test)]
    pub(super) fn push_mock_entry(&self, name: &str, len: usize, cap: u64) -> bool {
        let job = Job::Entry {
            dir: PathBuf::new(),
            pending: Arc::default(),
            name: name.to_owned(),
            blob: Arc::from(vec![0u8; len]),
            replace: false,
        };
        self.try_push_entry(job, cap) == Admitted::Queued
    }

    #[cfg(test)]
    pub(super) fn test_stats(&self) -> (u64, u64, u64) {
        let snap = self.now();
        (snap.bytes, snap.skipped_full, snap.skipped_oversized)
    }

    #[cfg(test)]
    pub(super) fn run_mock_writer(&self, on_room: impl Fn(), mut run: impl FnMut(&str, usize)) {
        run_writer_with(self, on_room, |job| {
            if let Job::Entry { name, blob, .. } = job {
                run(name, blob.len());
            }
        });
    }

    #[cfg(test)]
    pub(super) fn run_store_writer(&self, on_room: impl Fn(), mut run: impl FnMut(&str, usize)) {
        run_writer_with(self, on_room, |job| {
            if let Job::Entry { pending, name, blob, .. } = job {
                run(name, blob.len());
                forget(pending, name, blob);
            }
        });
    }

    #[cfg(test)]
    pub(super) fn close_and_wake(&self, on_room: impl FnOnce()) {
        self.close_with(on_room);
    }
}

#[cfg(test)]
pub(super) struct TestBlobStore {
    dir: PathBuf,
    store: Store,
}

#[cfg(test)]
impl TestBlobStore {
    pub(super) fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-blobs-{label}-{}-{}", std::process::id(), SEQ.fetch_add(1, Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = Store::new(&dir, Scope::Wine { pix: false, vkd3d: None }, 0);
        Self { dir, store }
    }

    /// Runs the production `pipeline_in_with` -> `keep_in` cold-miss admission
    /// path against `queue` and `cap`, returning the created marker on success.
    pub(super) fn make_cold_pipeline(
        &self,
        queue: &WriterQueue,
        cap: u64,
        name: &str,
        kind: &str,
        blob_len: usize,
    ) -> windows::core::Result<String> {
        pipeline_in_with(
            Some(&self.store),
            Some(queue),
            cap,
            name,
            kind,
            |cached| {
                assert!(cached.is_none(), "{name} should compile cold");
                Ok(name.to_owned())
            },
            |_| Ok(Arc::from(vec![0x5Au8; blob_len])),
        )
    }

    pub(super) fn pending_count(&self) -> usize {
        self.store.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

#[cfg(test)]
impl Drop for TestBlobStore {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A writer thread's loop: runs each job `queue` gives it with `run` until
/// the queue is closed, calling `on_room` whenever a completion drops backlog
/// below `pace_cap`. A job that panics is counted done, so that no save of the
/// list and no waiting worker waits for it.
fn run_writer_with(queue: &WriterQueue, on_room: impl Fn(), mut run: impl FnMut(&Job)) {
    static PANICKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    while let Some(job) = queue.take() {
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&job)));
        if ran.is_err() && !PANICKED.swap(true, Relaxed) {
            tracing::error!("pipeline blobs: a writer's job panicked, the writers go on (said once)");
        }
        queue.finish_with(&job, &on_room);
    }
}

fn run_writer(queue: &WriterQueue, run: impl FnMut(&Job)) {
    run_writer_with(queue, super::make::wake_workers, run);
}

/// What a writer thread does with a job.
fn run_job(job: &Job) {
    match job {
        Job::Entry { dir, pending, name, blob, replace } => {
            let written = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                write(dir, name, blob, *replace);
            }));
            // Always drop the entry from `pending` and decrement `COUNTS.queue`
            // even if `write` panics, so `end()` does not stall waiting for it.
            forget(pending, name, blob);
            if let Err(payload) = written {
                std::panic::resume_unwind(payload);
            }
        }
        Job::Created => {
            save_created();
            say("a save of the list");
        }
    }
}

/// The run's writers' queue.
static QUEUE: WriterQueue = WriterQueue::new();

/// The writers' queue, its [`WRITERS`] threads started on first use; `None`
/// if not one of them could be.
fn writers() -> Option<&'static WriterQueue> {
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        let mut started = 0;
        for index in 0..WRITERS {
            let spawned = std::thread::Builder::new().name(format!("larp-pipeline-blobs-{index}")).spawn(|| {
                // Below the title's threads and ours that it waits for.
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                run_writer(&QUEUE, run_job);
            });
            match spawned {
                Ok(_) => started += 1,
                Err(e) => tracing::warn!(error = %e, writer = index, "pipeline blobs: a writer thread was not started"),
            }
        }
        if started == 0 {
            tracing::warn!("pipeline blobs: no thread to write them, pipelines are not kept");
        }
        started > 0
    });
    started.then_some(&QUEUE)
}

/// Publishes the blob for this process and, when scoped, queues it for disk
/// within `cap` bytes ([`WriterQueue::try_push_entry`]); with no folder for
/// them, retained in process within `store.retained_cap` ([`retain`]).
/// Never blocks: when the writer queue is full or the single blob exceeds
/// `cap`, disk persistence is skipped with a counter while leaving any
/// existing pending record of `name` intact, and the pipeline remains usable.
fn keep_in(
    store: &Store,
    queue: Option<&WriterQueue>,
    cap: u64,
    name: &str,
    blob: Arc<[u8]>,
    replace: bool,
) -> Admitted {
    let Some(dir) = &store.entries else {
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut retained = store.retained.lock().unwrap_or_else(|e| e.into_inner());
        retain(&mut pending, &mut retained, name, blob, store.retained_cap);
        return Admitted::Queued;
    };
    let Some(queue) = queue else {
        return Admitted::Closed;
    };
    // Lock order: `store.pending` before `WriterQueue::state` (never reversed).
    // Holding `pending` across `try_push_entry` prevents a writer from calling
    // `forget` before an admitted entry is recorded, and guarantees a rejected
    // entry never mutates or removes an earlier in-flight pending record for
    // the same name.
    let outcome = {
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        let job = Job::Entry {
            dir: dir.clone(),
            pending: store.pending.clone(),
            name: name.to_owned(),
            blob: blob.clone(),
            replace,
        };
        let outcome = queue.try_push_entry(job, cap);
        if outcome == Admitted::Queued {
            pending.insert(name.to_owned(), blob);
            COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
        }
        outcome
    };
    // Update counters immediately; once-only warnings were recorded on `queue`
    // inside `try_push_entry` and are emitted by `make::progress` / `end()` so
    // urgent compile workers and inline title threads never block on logging.
    match outcome {
        Admitted::Queued | Admitted::Closed => {}
        Admitted::Full => {
            COUNTS.write_skipped_full.fetch_add(1, Relaxed);
        }
        Admitted::Oversized => {
            COUNTS.write_skipped_oversized.fetch_add(1, Relaxed);
        }
    }
    outcome
}

/// Entries whose disk persistence was skipped because the writer queue was
/// at its byte cap or because a single blob exceeded that cap.
pub(crate) fn skipped_full() -> u64 {
    COUNTS.write_skipped_full.load(Relaxed) + COUNTS.write_skipped_oversized.load(Relaxed)
}

/// The entries given to the writer and not written yet.
pub(crate) fn queued_writes() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// The most entries given to the writer and not written yet at once, since
/// the start.
pub(crate) fn queue_peak() -> u64 {
    COUNTS.queue_peak.load(Relaxed)
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

/// Sends a [`Job::Created`] barrier to the writers, started on first use;
/// whether it went.
fn send_created() -> bool {
    writers().is_some_and(WriterQueue::push_created)
}

/// Writes `blob` to `dir` under `name` via a temporary file and rename,
/// returning `Ok(true)` if written, `Ok(false)` if already present and
/// `!replace`, or the underlying I/O error after removing any temporary file.
fn write_entry(dir: &Path, name: &str, blob: &[u8], replace: bool) -> std::io::Result<bool> {
    let path = path_of(dir, name);
    if !replace && path.is_file() {
        return Ok(false);
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&header(blob))?;
            #[cfg(test)]
            pause_mid_write(&tmp);
            file.write_all(blob)?;
            #[cfg(test)]
            pause_before_publish(&tmp);
            Ok(())
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written.map(|()| true)
}

/// Writes the entry named `name` (the writer's thread): to a temporary
/// name beside it, renamed over it when whole.
fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let began = Instant::now();
    let written = write_entry(dir, name, blob, replace);
    match written {
        Ok(true) => {
            COUNTS.write.add(began.elapsed());
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Ok(false) => {}
        Err(e) => {
            COUNTS.write.add(began.elapsed());
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    error = %e,
                    path = %path_of(dir, name).display(),
                    "pipeline blobs: an entry was not written"
                );
            }
        }
    }
}

#[cfg(test)]
static MID_WRITE_NOTIFY: OnceLock<Mutex<Option<Sender<PathBuf>>>> = OnceLock::new();

#[cfg(test)]
fn pause_mid_write_with(notify: Sender<PathBuf>) {
    *MID_WRITE_NOTIFY
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(notify);
}

#[cfg(test)]
fn pause_mid_write(tmp: &Path) {
    let Some(slot) = MID_WRITE_NOTIFY.get() else {
        return;
    };
    let notify = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(notify) = notify {
        let _ = notify.send(tmp.to_path_buf());
        loop {
            std::thread::park();
        }
    }
}

#[cfg(test)]
static BEFORE_PUBLISH_NOTIFY: OnceLock<Mutex<Option<Sender<PathBuf>>>> = OnceLock::new();

#[cfg(test)]
fn pause_before_publish_with(notify: Sender<PathBuf>) {
    *BEFORE_PUBLISH_NOTIFY
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(notify);
}

#[cfg(test)]
fn pause_before_publish(tmp: &Path) {
    let Some(slot) = BEFORE_PUBLISH_NOTIFY.get() else {
        return;
    };
    let notify = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(notify) = notify {
        let _ = notify.send(tmp.to_path_buf());
        loop {
            std::thread::park();
        }
    }
}

/// Called once a second by the host's sweep (on the GPU submission thread, so
/// it never emits deferred writer warnings): at most every 20 s, when the title
/// created pipelines the list lacks or entries were written since the last
/// time, the writer appends to the list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send_created();
}

/// At the end (`end_title`): no pipeline worker waits for the writers any
/// more ([`WriterQueue::release`]); waits up to 2 s for the writers' queue
/// to be written, emits any deferred writer warnings, then says the counts.
pub(crate) fn end() {
    QUEUE.release();
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    report_writer_warnings();
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    let queue = QUEUE.now();
    let mb = |bytes: u64| format!("{:.1}", bytes as f64 / 1e6);
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        write_skipped_full = COUNTS.write_skipped_full.load(Relaxed),
        write_skipped_oversized = COUNTS.write_skipped_oversized.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queue_mb_now = %mb(queue.bytes),
        queue_mb_peak = %mb(COUNTS.pending_bytes_peak.load(Relaxed)),
        writers_pacing_now = queue.paced,
        worker_waits = %COUNTS.backpressure_waits.text(),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         threads and their MB, their queue now and at most (entries and MB), pipeline workers waiting for \
         room now and their waits, and the times: writes, GetCachedBlob, reads, creation with a blob and \
         without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

/// The writers' queue ([`WriterQueue`]): the order its jobs start in and the
/// pipeline workers' wait for room. No disk: jobs are only taken and
/// finished, or run by a recording stand-in.
#[cfg(test)]
mod writer_tests {
    use std::sync::mpsc;

    use super::*;

    /// How long a thread that should go on may take before the test calls
    /// it hung: only a guard, nothing asserts how soon a thread goes on.
    const HANG_GUARD: Duration = Duration::from_secs(60);

    /// A cap of a few bytes, so that the tests' blobs stay small.
    const CAP: u64 = 100;

    fn entry(name: &str, len: usize) -> Job {
        Job::Entry {
            dir: PathBuf::new(),
            pending: Arc::default(),
            name: name.to_owned(),
            blob: Arc::from(vec![0u8; len]),
            replace: false,
        }
    }

    /// An entry's name, or `created` for the save of the list.
    fn label(job: Option<&Job>) -> Option<String> {
        job.map(|job| match job {
            Job::Entry { name, .. } => name.clone(),
            Job::Created => "created".to_owned(),
        })
    }

    /// Spins until `done`, failing past [`HANG_GUARD`] instead of hanging.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let began = Instant::now();
        while !done() {
            assert!(began.elapsed() < HANG_GUARD, "still waiting for {what} after {HANG_GUARD:?}");
            std::thread::yield_now();
        }
    }

    /// Closes the queue when dropped, also when the test fails, so that no
    /// writer or waiting worker of a failed test is left for the scope to
    /// join forever.
    struct CloseOnDrop<'a>(&'a WriterQueue);

    impl Drop for CloseOnDrop<'_> {
        fn drop(&mut self) {
            self.0.close();
        }
    }

    #[test]
    fn pace_waits_at_the_threshold_escapes_after_stall_and_reopens_on_finish() {
        let stall = Duration::from_secs(2);
        let queue = WriterQueue::with_pacing(CAP, stall);
        let t0 = Instant::now();
        // Below the pacing cap background selection stays open.
        assert_eq!(queue.try_push_entry(entry("a", 60), CAP), Admitted::Queued);
        assert_eq!(queue.pace_at(t0), WriterPace::Open);
        assert!(!queue.now().paced);

        // Reaching the pacing cap switches to Wait with a bounded remainder.
        assert_eq!(queue.try_push_entry(entry("b", 40), CAP), Admitted::Queued);
        assert!(queue.now().paced);
        let t1 = Instant::now();
        match queue.pace_at(t1) {
            WriterPace::Wait(rem) => assert!(rem > Duration::ZERO && rem <= stall),
            other => panic!("expected Wait at pacing cap, got {other:?}"),
        }

        // Once the stall timeout elapses with no room freed, pacing allows
        // bounded progress instead of hanging forever.
        assert_eq!(queue.pace_at(t1 + stall), WriterPace::Stalled);

        // Taking entry `a` keeps in-flight bytes charged until `finish_with`.
        let a = queue.take().expect("entry a");
        assert_eq!(label(Some(&a)).as_deref(), Some("a"));
        assert_eq!(queue.now().bytes, 100);
        assert_eq!(queue.pace_at(t1 + stall), WriterPace::Stalled);

        // Finishing `a` drops backlog below the pacing cap and fires `on_room`.
        let mut woke = 0usize;
        queue.finish_with(&a, || woke += 1);
        assert_eq!(woke, 1);
        assert_eq!(queue.now().bytes, 40, "entry b is still queued");
        assert!(!queue.now().paced);
        assert_eq!(queue.pace_at(Instant::now()), WriterPace::Open);
    }

    #[test]
    fn pushing_over_the_cap_skips_without_blocking_and_bounds_bytes() {
        let queue = WriterQueue::new();
        assert_eq!(queue.try_push_entry(entry("a", 60), CAP), Admitted::Queued);
        // 60 + 50 > 100: rejected immediately without blocking or charging bytes.
        assert_eq!(queue.try_push_entry(entry("b", 50), CAP), Admitted::Full);
        assert_eq!(queue.now().bytes, 60);
        assert_eq!(queue.now().skipped_full, 1);
        // A smaller entry that fits is still admitted up to the exact cap.
        assert_eq!(queue.try_push_entry(entry("c", 40), CAP), Admitted::Queued);
        assert_eq!(queue.now().bytes, 100);
        assert_eq!(queue.try_push_entry(entry("d", 1), CAP), Admitted::Full);
        assert_eq!(queue.now().bytes, 100);
        assert_eq!(queue.now().skipped_full, 2);
    }

    #[test]
    fn oversized_blob_is_rejected_explicitly_without_charging_bytes_or_clobbering_pending() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-blobs-oversized-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let store = Store::new(&dir, Scope::Wine { pix: false, vkd3d: None }, 0);
        let queue = WriterQueue::new();

        // Oversized entry on an empty queue: explicitly rejected, bytes stay 0,
        // pipeline still publishes cleanly.
        let pso = pipeline_in_with(
            Some(&store),
            Some(&queue),
            CAP,
            "aa00000000000000",
            "graphics",
            |blob| {
                assert!(blob.is_none());
                Ok("oversized-empty-pso")
            },
            |_| Ok(Arc::from(vec![0xABu8; CAP as usize + 1])),
        );
        assert_eq!(pso.unwrap(), "oversized-empty-pso");
        assert_eq!(queue.now().bytes, 0);
        assert_eq!(queue.now().skipped_oversized, 1);
        assert!(store.pending.lock().unwrap().is_empty());

        // Seed an in-flight/queued pending blob for `same`, then reject an
        // oversized replacement of `same`: the existing pending record survives.
        let orig = Arc::<[u8]>::from(vec![0x11u8; 40]);
        assert_eq!(
            keep_in(&store, Some(&queue), CAP, "bb00000000000000", orig.clone(), false),
            Admitted::Queued
        );
        assert_eq!(
            keep_in(&store, Some(&queue), CAP, "bb00000000000000", Arc::from(vec![0x22u8; CAP as usize + 5]), true),
            Admitted::Oversized
        );
        assert_eq!(queue.now().bytes, 40);
        assert_eq!(queue.now().skipped_oversized, 2);
        {
            let pending = store.pending.lock().unwrap();
            let kept = pending.get("bb00000000000000").expect("earlier pending entry must survive");
            assert!(Arc::ptr_eq(kept, &orig));
        }
        // Drain the admitted entry so global `COUNTS.queue` stays balanced.
        let job = queue.take().expect("admitted entry");
        run_job(&job);
        queue.finish(&job);
        assert_eq!(queue.now().bytes, 0);
        assert!(store.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn the_end_lets_waiting_workers_go_on() {
        let queue = WriterQueue::with_pacing(CAP, Duration::from_secs(60));
        assert_eq!(queue.try_push_entry(entry("a", CAP as usize), CAP), Admitted::Queued);
        assert!(matches!(queue.pace(), WriterPace::Wait(_)));
        let mut woke = 0usize;
        queue.release_with(|| woke += 1);
        assert_eq!(woke, 1, "release wakes waiting workers");
        assert_eq!(queue.pace(), WriterPace::Open);
        // Released, not closed: admission still enforces `cap`, while no
        // worker paces for entries any more.
        assert_eq!(queue.try_push_entry(entry("over", 1), CAP), Admitted::Full);
        assert!(!must_wait(&queue.lock(), CAP), "no worker waits after the end");
        let a = queue.take().expect("entry a");
        assert_eq!(label(Some(&a)).as_deref(), Some("a"));
        queue.finish(&a);
        assert_eq!(queue.try_push_entry(entry("b", CAP as usize), CAP), Admitted::Queued);
        assert!(!must_wait(&queue.lock(), CAP));
        assert_eq!(queue.pace(), WriterPace::Open);
        let b = queue.take().expect("entry b");
        assert_eq!(label(Some(&b)).as_deref(), Some("b"));
        queue.finish(&b);
    }

    #[test]
    fn stalled_writers_bound_retained_bytes_for_urgent_and_inline_misses_and_recover() {
        const TEST_CAP: u64 = 128;
        const TEST_PACE: u64 = 96;
        const BLOB_LEN: usize = 32;
        const PER_PRODUCER: usize = 20;

        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-blobs-stalled-{}-{}", std::process::id(), SEQ.fetch_add(1, Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let store = Store::new(&dir, Scope::Wine { pix: false, vkd3d: None }, 0);
        let queue = WriterQueue::with_pacing(TEST_PACE, Duration::from_secs(60));
        let skipped_full_before = COUNTS.write_skipped_full.load(Relaxed);
        let skipped_oversized_before = COUNTS.write_skipped_oversized.load(Relaxed);

        let stalled = Mutex::new(true);
        let resume = Condvar::new();
        let in_flight = AtomicU64::new(0);
        let room_wakes = AtomicU64::new(0);
        let write_errors: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

        let make_cold = |name: &str, byte: u8, len: usize| {
            pipeline_in_with(
                Some(&store),
                Some(&queue),
                TEST_CAP,
                name,
                "graphics",
                |cached| {
                    assert!(cached.is_none(), "{name} should compile cold");
                    Ok(name.to_owned())
                },
                |_| Ok(Arc::from(vec![byte; len])),
            )
            .expect("pipeline must publish even when writer queue is full")
        };

        let pending_bytes = || -> u64 {
            store.pending.lock().unwrap().values().map(|b| b.len() as u64).sum()
        };

        struct ResumeOnDrop<'a>(&'a Mutex<bool>, &'a Condvar);
        impl Drop for ResumeOnDrop<'_> {
            fn drop(&mut self) {
                let mut hold = self.0.lock().unwrap_or_else(|e| e.into_inner());
                *hold = false;
                self.1.notify_all();
            }
        }

        std::thread::scope(|scope| {
            let _close = CloseOnDrop(&queue);
            let _resume = ResumeOnDrop(&stalled, &resume);
            for _ in 0..WRITERS {
                let queue = &queue;
                let stalled = &stalled;
                let resume = &resume;
                let in_flight = &in_flight;
                let room_wakes = &room_wakes;
                let write_errors = &write_errors;
                scope.spawn(move || {
                    run_writer_with(
                        queue,
                        || {
                            room_wakes.fetch_add(1, Release);
                        },
                        |job| {
                            match job {
                                Job::Entry { dir, pending, name, blob, replace } => {
                                    in_flight.fetch_add(1, Relaxed);
                                    let mut hold = stalled.lock().unwrap();
                                    while *hold {
                                        hold = resume.wait(hold).unwrap();
                                    }
                                    drop(hold);
                                    if let Err(err) = write_entry(dir, name, blob, *replace) {
                                        write_errors
                                            .lock()
                                            .unwrap()
                                            .push((name.clone(), format!("{err} (kind={:?})", err.kind())));
                                    }
                                    forget(pending, name, blob);
                                }
                                Job::Created => run_job(job),
                            }
                        },
                    );
                });
            }

            // Fill both writers with 2 in-flight blobs (64 B) and verify they
            // stall mid-write while remaining charged in `queue` and `pending`.
            assert_eq!(make_cold("01inflight0", 0x01, BLOB_LEN), "01inflight0");
            assert_eq!(make_cold("02inflight1", 0x02, BLOB_LEN), "02inflight1");
            wait_until("both writers to stall in flight", || in_flight.load(Relaxed) == 2);
            assert_eq!(queue.now().bytes, 64, "in-flight writes must remain charged until finish");
            assert_eq!(pending_bytes(), 64);

            // Queue 2 more blobs (total 128 B == TEST_CAP, above TEST_PACE = 96 B).
            assert_eq!(make_cold("03queued0", 0x03, BLOB_LEN), "03queued0");
            assert_eq!(make_cold("04queued1", 0x04, BLOB_LEN), "04queued1");
            assert_eq!(queue.now().bytes, TEST_CAP);
            assert_eq!(pending_bytes(), TEST_CAP);
            assert!(matches!(queue.pace(), WriterPace::Wait(_)));

            let orig_inflight0 = store
                .pending
                .lock()
                .unwrap()
                .get("01inflight0")
                .expect("in-flight blob still pending")
                .clone();

            // Hammer the full, stalled queue from both an urgent worker thread
            // and an inline title thread with distinct cold pipelines, plus a
            // same-name retry and an oversized entry. None may block on disk.
            let urgent_thread = scope.spawn(|| {
                for i in 0..PER_PRODUCER {
                    let name = format!("10urgent{i:02}");
                    assert_eq!(make_cold(&name, 0x10 + i as u8, BLOB_LEN), name);
                    assert!(queue.now().bytes <= TEST_CAP);
                    assert!(pending_bytes() <= TEST_CAP);
                }
            });
            let inline_thread = scope.spawn(|| {
                for i in 0..PER_PRODUCER {
                    let name = format!("20inline{i:02}");
                    assert_eq!(make_cold(&name, 0x40 + i as u8, BLOB_LEN), name);
                    assert!(queue.now().bytes <= TEST_CAP);
                    assert!(pending_bytes() <= TEST_CAP);
                }
            });
            urgent_thread.join().unwrap();
            inline_thread.join().unwrap();

            // Rejected same-name replacement and oversized entry must leave
            // existing pending entries intact and still publish pipelines.
            assert_eq!(
                keep_in(&store, Some(&queue), TEST_CAP, "01inflight0", Arc::from(vec![0xFFu8; BLOB_LEN]), true),
                Admitted::Full
            );
            assert_eq!(make_cold("30oversized", 0xEE, TEST_CAP as usize + 1), "30oversized");

            let snap = queue.now();
            assert_eq!(snap.bytes, TEST_CAP);
            assert_eq!(pending_bytes(), TEST_CAP);
            assert_eq!(snap.skipped_full, (2 * PER_PRODUCER + 1) as u64);
            assert_eq!(snap.skipped_oversized, 1);
            assert!(COUNTS.write_skipped_full.load(Relaxed) >= skipped_full_before + (2 * PER_PRODUCER + 1) as u64);
            assert!(COUNTS.write_skipped_oversized.load(Relaxed) >= skipped_oversized_before + 1);
            assert!(
                store
                    .pending
                    .lock()
                    .unwrap()
                    .get("01inflight0")
                    .is_some_and(|kept| Arc::ptr_eq(kept, &orig_inflight0)),
                "rejected same-name job must not undo an earlier pending record"
            );
            assert!(
                matches!(queue.pace(), WriterPace::Wait(_)),
                "pacing stays active while writers stall inside the timeout window"
            );

            // Resume both writers: all 4 admitted entries flush to disk, bytes
            // and `pending` drain to 0, and `on_room` wakes background selection.
            {
                let mut hold = stalled.lock().unwrap();
                *hold = false;
                resume.notify_all();
            }
            wait_until("stalled queue to drain and fire room wakeup", || {
                queue.now().bytes == 0
                    && store.pending.lock().unwrap().is_empty()
                    && room_wakes.load(Acquire) >= 1
            });
            assert_eq!(queue.pace(), WriterPace::Open);
            assert!(
                write_errors.lock().unwrap().is_empty(),
                "unexpected writer I/O errors during drain: {:?}",
                *write_errors.lock().unwrap()
            );

            for (name, byte) in [
                ("01inflight0", 0x01u8),
                ("02inflight1", 0x02),
                ("03queued0", 0x03),
                ("04queued1", 0x04),
            ] {
                match read(&store, name) {
                    Found::Blob(got) => assert_eq!(&got[..], &vec![byte; BLOB_LEN][..], "{name} on disk"),
                    other => panic!(
                        "{name} should have been persisted to disk (found={other:?}, write_errors={:?})",
                        *write_errors.lock().unwrap()
                    ),
                }
            }
            assert!(matches!(read(&store, "10urgent00"), Found::Absent));
            assert!(matches!(read(&store, "20inline00"), Found::Absent));
            assert!(matches!(read(&store, "30oversized"), Found::Absent));

            // Recovery: once writers drained, previously skipped and new cold
            // pipelines persist cleanly to disk again.
            assert_eq!(make_cold("10urgent00", 0x91, BLOB_LEN), "10urgent00");
            assert_eq!(make_cold("40recovered", 0x92, BLOB_LEN), "40recovered");
            wait_until("recovered entries to persist", || {
                queue.now().bytes == 0 && store.pending.lock().unwrap().is_empty()
            });
            assert!(
                write_errors.lock().unwrap().is_empty(),
                "unexpected writer I/O errors during recovery: {:?}",
                *write_errors.lock().unwrap()
            );
            match read(&store, "10urgent00") {
                Found::Blob(got) => assert_eq!(&got[..], &vec![0x91u8; BLOB_LEN][..]),
                other => panic!(
                    "previously skipped urgent pipeline should persist after recovery (found={other:?}, write_errors={:?})",
                    *write_errors.lock().unwrap()
                ),
            }
            match read(&store, "40recovered") {
                Found::Blob(got) => assert_eq!(&got[..], &vec![0x92u8; BLOB_LEN][..]),
                other => panic!(
                    "new pipeline should persist after recovery (found={other:?}, write_errors={:?})",
                    *write_errors.lock().unwrap()
                ),
            }
            queue.close();
        });
    }

    #[test]
    fn the_list_is_saved_only_after_every_entry_before_it_and_before_any_after_it() {
        let mut s = QueueState::new();
        for job in [entry("a", 1), entry("b", 1), Job::Created, entry("c", 1)] {
            s.jobs.push_back(job);
        }
        let a = next_job(&mut s);
        let b = next_job(&mut s);
        assert_eq!(label(a.as_ref()).as_deref(), Some("a"));
        assert_eq!(label(b.as_ref()).as_deref(), Some("b"), "two entries are written at once");
        assert_eq!(label(next_job(&mut s).as_ref()), None, "the save waits for a and b");
        finished(&mut s, &a.expect("entry a"));
        assert_eq!(label(next_job(&mut s).as_ref()), None, "the save waits for b");
        finished(&mut s, &b.expect("entry b"));
        let created = next_job(&mut s);
        assert_eq!(label(created.as_ref()).as_deref(), Some("created"));
        assert_eq!(label(next_job(&mut s).as_ref()), None, "c waits for the save");
        finished(&mut s, &created.expect("the save"));
        assert_eq!(label(next_job(&mut s).as_ref()).as_deref(), Some("c"));
        assert_eq!(label(next_job(&mut s).as_ref()), None);
    }

    #[test]
    fn an_entry_waits_for_the_write_of_an_earlier_one_of_its_name() {
        let mut s = QueueState::new();
        for job in [entry("x", 1), entry("x", 2), entry("y", 1)] {
            s.jobs.push_back(job);
        }
        let first = next_job(&mut s);
        assert_eq!(label(first.as_ref()).as_deref(), Some("x"));
        // The second x waits, and y behind it with it: they start in order.
        assert_eq!(label(next_job(&mut s).as_ref()), None, "two writes of x at once");
        finished(&mut s, &first.expect("the first x"));
        let second = next_job(&mut s);
        assert!(
            matches!(&second, Some(Job::Entry { name, blob, .. }) if name == "x" && blob.len() == 2),
            "the second x, the later blob, is written after the first"
        );
        assert_eq!(label(next_job(&mut s).as_ref()).as_deref(), Some("y"));
    }

    #[test]
    fn two_writer_threads_write_entries_at_once_and_save_the_list_after_both() {
        let queue = WriterQueue::new();
        for job in [entry("a", 1), entry("b", 1)] {
            assert_eq!(queue.try_push_entry(job, CAP), Admitted::Queued);
        }
        assert!(queue.push_created());
        let events = Mutex::new(Vec::<String>::new());
        let (started, starts) = mpsc::channel::<String>();
        let (go, gate) = mpsc::channel::<()>();
        let gate = Mutex::new(gate);
        std::thread::scope(|scope| {
            let _close = CloseOnDrop(&queue);
            let run = |job: &Job| match job {
                Job::Entry { name, .. } => {
                    started.send(name.clone()).expect("the test waits for this");
                    gate.lock().unwrap().recv_timeout(HANG_GUARD).expect("the test opens the gate");
                    events.lock().unwrap().push(format!("{name} written"));
                }
                Job::Created => events.lock().unwrap().push("saved".to_owned()),
            };
            for _ in 0..WRITERS {
                let queue = &queue;
                scope.spawn(move || run_writer(queue, run));
            }
            // Both entries are being written at once, one on each writer.
            let mut both = [starts.recv_timeout(HANG_GUARD), starts.recv_timeout(HANG_GUARD)]
                .map(|start| start.expect("each writer started an entry"));
            both.sort();
            assert_eq!(both, ["a".to_owned(), "b".to_owned()]);
            assert!(events.lock().unwrap().is_empty(), "the list was saved while both entries were written");
            go.send(()).expect("a writer waits for this");
            go.send(()).expect("a writer waits for this");
            wait_until("the save of the list", || events.lock().unwrap().len() == 3);
            queue.close();
        });
        let events = events.into_inner().unwrap();
        assert_eq!(events[2], "saved", "the save ran after both entries: {events:?}");
        let mut written = events[..2].to_vec();
        written.sort();
        assert_eq!(written, ["a written", "b written"]);
        assert_eq!(queue.now().bytes, 0);
    }

    #[test]
    fn save_lists_soon_does_not_emit_writer_warnings_when_log_sink_is_blocked() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Clone)]
        struct BlockingWarnSubscriber {
            entered: Arc<AtomicUsize>,
            hold: Arc<(Mutex<bool>, Condvar)>,
            stop: Arc<AtomicBool>,
        }

        impl tracing::Subscriber for BlockingWarnSubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.level() <= &tracing::Level::WARN
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().level() <= &tracing::Level::WARN {
                    self.entered.fetch_add(1, Release);
                    let (lock, cv) = &*self.hold;
                    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while *held && !self.stop.load(Acquire) {
                        held = cv.wait(held).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        struct RestoreGlobalQueue {
            added_bytes: u64,
            added_full_skips: u64,
            added_oversized_skips: u64,
            log_hold: Arc<(Mutex<bool>, Condvar)>,
            stop: Arc<AtomicBool>,
        }

        impl Drop for RestoreGlobalQueue {
            fn drop(&mut self) {
                self.stop.store(true, Release);
                {
                    let mut held = self.log_hold.0.lock().unwrap_or_else(|e| e.into_inner());
                    *held = false;
                    self.log_hold.1.notify_all();
                }
                let mut s = QUEUE.lock();
                s.bytes = s.bytes.saturating_sub(self.added_bytes);
                s.skipped_full = s.skipped_full.saturating_sub(self.added_full_skips);
                s.skipped_oversized = s.skipped_oversized.saturating_sub(self.added_oversized_skips);
                let now_full = must_wait(&s, QUEUE.pace_cap);
                if !now_full {
                    s.paced_since = None;
                }
                QUEUE.full.store(now_full, Release);
                QUEUE.stall_warning.store(0, Release);
                QUEUE.full_warning.store(0, Release);
                QUEUE.oversized_warning.store(0, Release);
                QUEUE.oversized_cap_mib.store(0, Relaxed);
            }
        }

        let warn_entered = Arc::new(AtomicUsize::new(0));
        let log_hold = Arc::new((Mutex::new(true), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let sub = BlockingWarnSubscriber {
            entered: warn_entered.clone(),
            hold: log_hold.clone(),
            stop: stop.clone(),
        };

        // Prime `QUEUE` to the 192 MiB / 2 s stall state (leaving 64 MiB of
        // headroom so any parallel test writes to `QUEUE` still succeed) and
        // arm all three once-only warnings through the production paths.
        {
            let mut s = QUEUE.lock();
            s.bytes = s.bytes.saturating_add(PENDING_WRITE_PACE_BYTES);
            s.paced_since = Some(Instant::now() - WRITER_STALL_TIMEOUT);
            QUEUE.full.store(true, Release);
            QUEUE.stall_warning.store(0, Release);
            QUEUE.full_warning.store(0, Release);
            QUEUE.oversized_warning.store(0, Release);
            QUEUE.oversized_cap_mib.store(0, Relaxed);
        }
        let mut guard = RestoreGlobalQueue {
            added_bytes: PENDING_WRITE_PACE_BYTES,
            added_full_skips: 0,
            added_oversized_skips: 0,
            log_hold: log_hold.clone(),
            stop: stop.clone(),
        };

        assert_eq!(writer_pace(), WriterPace::Stalled);
        assert_eq!(QUEUE.try_push_entry(entry("sweep-full", 16), PENDING_WRITE_PACE_BYTES), Admitted::Full);
        guard.added_full_skips = 1;
        assert_eq!(QUEUE.try_push_entry(entry("sweep-oversized", 16), 8), Admitted::Oversized);
        guard.added_oversized_skips = 1;

        struct ReleaseLogOnDrop<'a> {
            log_hold: &'a (Mutex<bool>, Condvar),
            stop: &'a AtomicBool,
        }

        impl Drop for ReleaseLogOnDrop<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Release);
                let mut held = self.log_hold.0.lock().unwrap_or_else(|e| e.into_inner());
                *held = false;
                self.log_hold.1.notify_all();
            }
        }

        let sweep_done = AtomicBool::new(false);
        let report_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let _release_log = ReleaseLogOnDrop { log_hold: &log_hold, stop: &stop };

            // The host submission sweep wrapper must return immediately even
            // while all three writer warnings are pending and the log sink is
            // blocked.
            let sweep_sub = sub.clone();
            let sweep_done_ref = &sweep_done;
            scope.spawn(move || {
                tracing::subscriber::with_default(sweep_sub, || {
                    super::super::save_lists_soon();
                });
                sweep_done_ref.store(true, Release);
            });
            wait_until("save_lists_soon to return while log sink stays blocked", || {
                sweep_done.load(Acquire)
            });
            assert_eq!(warn_entered.load(Acquire), 0, "save_lists_soon must not emit writer warnings");

            // Reporting/shutdown path (`make::progress` / `blobs::end`) still
            // owns and emits all three once-only warnings cleanly.
            let report_sub = sub.clone();
            let report_done_ref = &report_done;
            scope.spawn(move || {
                tracing::subscriber::with_default(report_sub, || {
                    report_writer_warnings();
                });
                report_done_ref.store(true, Release);
            });
            wait_until("reporting path to block on first deferred warning", || {
                warn_entered.load(Acquire) == 1
            });
            assert!(!report_done.load(Acquire), "log sink is still held");
            {
                let mut held = log_hold.0.lock().unwrap();
                *held = false;
                log_hold.1.notify_all();
            }
            wait_until("reporting path to finish emitting all three warnings", || {
                report_done.load(Acquire)
            });
            assert_eq!(warn_entered.load(Acquire), 3, "stall, full, and oversized warnings emitted once each");
            assert_eq!(QUEUE.emit_pending_warnings(), 0, "warnings are strictly once-only");
        });
        drop(guard);
    }
}
