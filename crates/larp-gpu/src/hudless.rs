//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present attempt. A skipped present
//! discards its target's submitted copies without tagging a frame.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), and the capture has not been
/// switched off with `LARP_FG_HUDLESS=0` (the escape hatch if the composite
/// detection ever misbehaves on a machine: frame generation then works
/// exactly as it did before this capture existed).
#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let disabled = std::env::var("LARP_FG_HUDLESS").is_ok_and(|v| {
            larp_core::switch::match_word(&v, &["0", "off", "false", "no"]).is_some()
        });
        OFF.store(disabled, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if disabled {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
    }
    !OFF.load(Ordering::Relaxed) && crate::dlssfg::generated_each() != 0
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
pub(crate) struct Copied<T = ID3D12Resource> {
    /// The recording's identifier on the command list.
    pub(crate) id: u64,
    /// The host texture copied (its address).
    pub(crate) target: usize,
    /// The colour captured before the interface draw.
    pub(crate) texture: T,
}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: [ID3D12Resource; 4],
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Lock-free fast-path cache classifying `HostPipeline` pointers seen drawing
/// into a presented texture so hot-path draws skip shader-hash slice scanning
/// and `SEEN` mutex acquisition.
struct PipelineCache {
    /// Pointer of the matched [`INTERFACE_COMPOSITE`] pipeline (`0` until seen).
    composite: AtomicUsize,
    /// Direct-mapped cache of non-composite pipeline pointers already checked
    /// against `SEEN` (`0` = empty slot).
    non_composite: [AtomicUsize; 64],
    /// True once `SEEN` has logged its cap of 24 unique non-composite pipelines.
    seen_full: AtomicBool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipelineKind {
    Composite,
    CachedNonComposite,
    UncachedNonComposite,
}

impl PipelineCache {
    const fn new() -> Self {
        Self {
            composite: AtomicUsize::new(0),
            non_composite: [const { AtomicUsize::new(0) }; 64],
            seen_full: AtomicBool::new(false),
        }
    }

    #[inline]
    const fn slot(key: usize) -> usize {
        key.wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> (usize::BITS - 6)
    }

    #[inline]
    fn classify(&self, key: usize, is_composite: impl FnOnce() -> bool) -> PipelineKind {
        if key != 0 && self.composite.load(Ordering::Relaxed) == key {
            return PipelineKind::Composite;
        }
        let slot = Self::slot(key);
        if key != 0 && self.non_composite[slot].load(Ordering::Relaxed) == key {
            return PipelineKind::CachedNonComposite;
        }
        if is_composite() {
            if key != 0 {
                self.composite.store(key, Ordering::Relaxed);
            }
            PipelineKind::Composite
        } else {
            PipelineKind::UncachedNonComposite
        }
    }

    #[inline]
    fn mark_non_composite(&self, key: usize) {
        if key != 0 {
            self.non_composite[Self::slot(key)].store(key, Ordering::Relaxed);
        }
    }
}

static PIPELINE_CACHE: PipelineCache = PipelineCache::new();

#[inline]
fn matches_interface_composite(pipeline: &HostPipeline) -> bool {
    pipeline.stages.len() >= INTERFACE_COMPOSITE.len()
        && INTERFACE_COMPOSITE
            .iter()
            .all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash))
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(list: &HostList, target: This, pipeline: &HostPipeline, triangle: bool) {
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    let key = std::ptr::from_ref(pipeline) as usize;
    let kind = PIPELINE_CACHE.classify(key, || matches_interface_composite(pipeline));
    let composite = triangle && kind == PipelineKind::Composite;
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        if kind == PipelineKind::CachedNonComposite {
            return;
        }
        if !PIPELINE_CACHE.seen_full.load(Ordering::Relaxed) {
            static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut seen = lock(&SEEN);
            if !seen.contains(&key) && seen.len() < 24 {
                seen.push(key);
                if seen.len() >= 24 {
                    PIPELINE_CACHE.seen_full.store(true, Ordering::Relaxed);
                }
                let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
                tracing::info!(
                    pipeline = %pipeline.name,
                    state = %pipeline.state,
                    triangle,
                    hashes = ?hashes,
                    after_the_copy_in_its_list = list.hudless() != 0,
                    "frame generation: this pipeline draws into the texture the title presents (the scene's \
                     composite does; an interface drawn here before the interface composite would be in the \
                     colour without the interface)"
                );
            } else if seen.len() >= 24 {
                PIPELINE_CACHE.seen_full.store(true, Ordering::Relaxed);
            }
        }
        if kind == PipelineKind::UncachedNonComposite {
            PIPELINE_CACHE.mark_non_composite(key);
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let Some(copy) = hudless_texture(texture, id) else { return };
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw uses (`before_shown_target` runs inside `if ran` after `prepare`
    // and before the draw call; `targets_used` emits no barriers for
    // title-owned presented textures, so `layout_now` is unchanged).
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// One of the four textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown, or all four
/// are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&HUD_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let textures = (0..4)
            .map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect::<Option<Vec<_>>>()?;
        let textures: [ID3D12Resource; 4] = textures.try_into().ok()?;
        *slot = Some(HudlessTextures { size, format: format.0, textures });
    }
    let textures = &slot.as_ref()?.textures;
    // A texture a copy still to be presented names is not written over.
    let pending = lock(&HUD_PENDING);
    let submitted = lock(&HUD_SUBMITTED);
    let busy = |t: &ID3D12Resource| {
        let at = t.as_raw() as usize;
        pending.iter().chain(submitted.iter()).any(|c| c.texture.as_raw() as usize == at)
    };
    for i in 0..4 {
        let pick = (id as usize + i) % 4;
        if !busy(&textures[pick]) {
            return Some(textures[pick].clone());
        }
    }
    drop((pending, submitted));
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    // Same lock order as hudless_texture: pending, then submitted.
    let mut pending = lock(&HUD_PENDING);
    let mut submitted = lock(&HUD_SUBMITTED);
    submit_copy(&mut pending, &mut submitted, id);
}

/// Move a recorded copy to the end of the bounded submission queue.
pub(crate) fn submit_copy<T>(pending: &mut Vec<Copied<T>>, submitted: &mut Vec<Copied<T>>, id: u64) {
    if let Some(i) = pending.iter().position(|c| c.id == id) {
        let copied = pending.swap_remove(i);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// Remove just this target's copies, in order, for release outside the queue lock.
pub(crate) fn discard_submitted_for_target<T>(submitted: &mut Vec<Copied<T>>, target: usize) -> Vec<Copied<T>> {
    submitted.extract_if(.., |c| c.target == target).collect()
}

/// A skipped frame never reaches `presented`. Retire its submitted colours
/// without registering the target as shown or consuming pending recordings.
pub(crate) fn discard_skipped_present(shown: &ID3D12Resource) {
    let discarded = {
        let mut submitted = lock(&HUD_SUBMITTED);
        discard_submitted_for_target(&mut submitted, shown.as_raw() as usize)
    };
    drop(discarded);
}

/// Take the first submitted colour and return any duplicates for release after unlocking.
pub(crate) fn take_presented_copy<T>(
    submitted: &mut Vec<Copied<T>>,
    target: usize,
) -> (Option<T>, Vec<Copied<T>>) {
    let mut matches = submitted.extract_if(.., |c| c.target == target);
    (matches.next().map(|c| c.texture), matches.collect())
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let (first, duplicates) = take_presented_copy(&mut lock(&HUD_SUBMITTED), shown_addr);
    drop(duplicates);
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run with `cargo test -p larp-gpu --lib --locked -- --ignored --exact hudless::tests::discard_on_hardware`.
    #[test]
    #[ignore = "requires a hardware D3D12 device"]
    fn discard_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory4,
        };

        crate::host::alone_in_process::alone(module_path!(), "discard_on_hardware", &[], || {
            let adapter = crate::host::host().and_then(|host| {
                // SAFETY: query the live device's adapter through a local DXGI factory.
                unsafe {
                    CreateDXGIFactory1::<IDXGIFactory4>().ok()?
                        .EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()).ok()?
                        .GetDesc1().ok()
                }
            });
            let Some(card) = adapter.filter(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0) else {
                eprintln!("skipped: no host GPU here");
                return;
            };
            println!("hudless: {}", String::from_utf16_lossy(&card.Description).trim_end_matches('\0'));
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let make = || crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COPY_DEST).expect("test texture");
            let (a, b, copy_b, future) = (make(), make(), make(), make());
            let record = |id, target: &ID3D12Resource, texture| Copied { id, target: target.as_raw() as usize, texture };
            let recordings = [
                record(20, &a, make()),
                record(21, &b, copy_b.clone()),
                record(22, &a, future.clone()),
                record(23, &a, make()),
            ];
            lock(&HUD_PENDING).extend(recordings);
            for id in [20, 21, 23] {
                submitted(id);
            }
            let queued = || lock(&HUD_SUBMITTED).iter().map(|c| c.id).collect::<Vec<_>>();
            assert_eq!(queued(), [20, 21, 23]);
            let stats = || HUD_COUNTS.each_ref().map(|n| n.load(Ordering::Relaxed));
            let shown = || (SHOWN_NEXT.load(Ordering::Relaxed), SHOWN.each_ref().map(|s| s.load(Ordering::Relaxed)));
            let before = (stats(), shown());
            discard_skipped_present(&a);
            assert_eq!((stats(), shown()), before);
            assert_eq!(queued(), [21]);
            assert_eq!(presented(&a), None);
            assert_eq!(presented(&b), Some(copy_b));
            submitted(22);
            assert_eq!(presented(&a), Some(future));
            assert!(lock(&HUD_PENDING).is_empty());
            assert!(lock(&HUD_SUBMITTED).is_empty());
        });
    }

    #[test]
    fn submission_order_survives_eviction_presentation_and_discard() {
        let mut pending: Vec<_> = (1..=10).map(|id| Copied { id, target: id as usize % 3, texture: id }).collect();
        let mut submitted = Vec::new();
        for id in [2, 1, 4, 3, 5, 6, 8, 7, 9, 4, 42] {
            submit_copy(&mut pending, &mut submitted, id);
        }
        assert_eq!(pending.iter().map(|c| c.id).collect::<Vec<_>>(), [10]);
        let ids = |copies: &[Copied<u64>]| copies.iter().map(|c| c.texture).collect::<Vec<_>>();
        assert_eq!(ids(&submitted), [1, 4, 3, 5, 6, 8, 7, 9]);
        let (first, extras) = take_presented_copy(&mut submitted, 1);
        assert_eq!(first, Some(1));
        assert_eq!(ids(&extras), [4, 7]);
        assert_eq!(ids(&submitted), [3, 5, 6, 8, 9]);
        assert_eq!(ids(&discard_submitted_for_target(&mut submitted, 0)), [3, 6, 9]);
        assert_eq!(ids(&submitted), [5, 8]);
        assert_eq!(take_presented_copy(&mut submitted, 0).0, None);
    }

    #[test]
    fn hudless_off_words_are_case_insensitive() {
        for value in [
            "0", "off", "OFF", "Off", "oFf", " off ", "false", "FALSE", "False", "fAlSe",
            " FALSE ", "no", "NO", "No", "nO",
        ] {
            assert!(
                larp_core::switch::match_word(value, &["0", "off", "false", "no"]).is_some(),
                "{value:?} should switch the capture off"
            );
        }
        for value in ["", "1", "on", "true", "yes", "offf", "nop"] {
            assert!(
                larp_core::switch::match_word(value, &["0", "off", "false", "no"]).is_none(),
                "{value:?} should leave the capture on"
            );
        }
    }

    #[test]
    fn pipeline_cache_skips_stage_scan_for_known_composite_and_non_composite_keys() {
        let cache = PipelineCache::new();
        let composite_key = 0x1000_0040usize;
        let other_key = 0x1000_0080usize;
        let mut scans = 0usize;

        // First lookup of non-composite scans once, then caches after `mark_non_composite`.
        assert_eq!(
            cache.classify(other_key, || {
                scans += 1;
                false
            }),
            PipelineKind::UncachedNonComposite
        );
        assert_eq!(scans, 1);
        cache.mark_non_composite(other_key);
        assert_eq!(
            cache.classify(other_key, || {
                scans += 1;
                panic!("cached non-composite pipeline must not rescan stages");
            }),
            PipelineKind::CachedNonComposite
        );
        assert_eq!(scans, 1);

        // First lookup of composite scans once, then hits lock-free fast path.
        assert_eq!(
            cache.classify(composite_key, || {
                scans += 1;
                true
            }),
            PipelineKind::Composite
        );
        assert_eq!(scans, 2);
        assert_eq!(
            cache.classify(composite_key, || {
                scans += 1;
                panic!("cached composite pipeline must not rescan stages");
            }),
            PipelineKind::Composite
        );
        assert_eq!(scans, 2);
    }
}
