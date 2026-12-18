//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`) and the buffers of streamed geometry's pieces (`crate::pieces`), named by
//! addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for [`IDLE_US`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers ([`Class::Geometry`]) are written from the copy queue (a piece's bytes
//! going up, `Host::pieces_send`), and their tile mappings/unmappings are also routed onto
//! `copy_queue` (`Host::geometry_tiles_send`) so `UpdateTileMappings` and `CopyBufferRegion`
//! execute on the same queue timeline without cross-queue write hazards (`ID 1047`). Geometry
//! unmaps wait behind any in-flight `GRAPHICS` / `COMPUTE` work before clearing mappings, and
//! `COPIES_UNSIGNALLED` ensures subsequent `GRAPHICS` / `COMPUTE` submits wait behind the copy
//! queue via `signal_copies` / `behind_copies`. A copy queued for a piece released since
//! may run with its chunk unmapped, and is dropped there: such a buffer is reserved only from
//! tier 2, where "writes to NULL mappings are discarded" and reads of them give zeros (a read
//! rounded up past a piece's end may reach a chunk with no memory).
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it) and under `crate::pieces`' state (a piece's
//! span taken and dropped), never before one; under it only the heaps'
//! lock is taken (a chunk's piece taken or given back), and under that the list of what was
//! made (`crate::made`, a new heap). The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
const IDLE_US: u64 = 2_000_000;

/// Relaxed idle window for [`Class::Structures`] when the card has abundant VRAM
/// headroom (> [`STRUCTURES_RELAX_HEADROOM`]), in microseconds (30 seconds).
const STRUCTURES_RELAXED_IDLE_US: u64 = 30_000_000;

/// Card memory headroom (`target - used`) strictly above which [`Class::Structures`]
/// uses [`STRUCTURES_RELAXED_IDLE_US`] instead of [`IDLE_US`]: 8 GiB.
const STRUCTURES_RELAX_HEADROOM: u64 = 8 << 30;

/// How long an idle mapped chunk of `class` waits before unmapping given current
/// card memory `figures`. Tight-VRAM GPUs (or unknown budget) stay at [`IDLE_US`]
/// so memory is returned promptly; high-headroom GPUs relax [`Class::Structures`]
/// to avoid `UpdateTileMappings` unmap churn and cross-queue stalls while driving.
#[inline]
fn idle_us_for(class: Class, figures: Option<crate::cardmem::Figures>) -> u64 {
    if class == Class::Structures
        && let Some(f) = figures
        && f.target().saturating_sub(f.used) > STRUCTURES_RELAX_HEADROOM
    {
        return STRUCTURES_RELAXED_IDLE_US;
    }
    IDLE_US
}

/// What a buffer is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 3;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
        }
    }

    /// The least tiled resources tier a buffer of it is reserved at: where nothing touches a
    /// chunk that is not mapped, the first; where a read or a late write may (module comment,
    /// the pieces' buffers), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and since when it
/// has had no user (the time its last user went, in [`crate::host::now_us`]'s microseconds).
struct Chunk {
    users: u32,
    tiles: crate::heaps::Tiles,
    mapped: bool,
    idle_at: Option<u64>,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry {
    resource: ID3D12Resource,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk>,
    dead: bool,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// whose last user went (per class, oldest first; one used again since is passed over), and
/// buffers ended with chunks mapped.
struct Registry {
    buffers: BTreeMap<u64, Entry>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: [VecDeque<(u64, u64, u32)>; CLASSES],
    dead: Vec<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Registry {}

static SPARSE: Mutex<Registry> = Mutex::new(Registry {
    buffers: BTreeMap::new(),
    next: 0,
    to_map: BTreeSet::new(),
    idle: [const { VecDeque::new() }; CLASSES],
    dead: Vec::new(),
});

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`send`] has work: set under [`SPARSE`]'s lock, read without it.
static PENDING: AtomicBool = AtomicBool::new(false);

/// Whether `idle[Class::Structures as usize]` is non-empty: set/cleared under
/// [`SPARSE`]'s lock so [`send`] only queries `cardmem::figures()` (outside the
/// lock) when `Structures` has idle chunks to evaluate.
static STRUCTURES_IDLE: AtomicBool = AtomicBool::new(false);

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// Whether `LARP_WINE_NO_SPARSE`'s value `value` asks for no reserved
/// buffers: any value other than `0` (the only off word this variable
/// documents) once its surrounding whitespace is gone -- which cmd keeps,
/// so `set LARP_WINE_NO_SPARSE=0 && ...` stores `"0 "` and must still undo
/// the workaround. `None` -- unset, or not text, which `env::var` reports
/// as `Err` too and the caller folds into `None` -- is the caller's
/// `default` (on Wine, except on an AMD card), as before: trimming touches
/// only the readable value.
fn wine_no_sparse(value: Option<&str>, default: bool) -> bool {
    match value {
        Some(v) => v.trim() != "0",
        None => default,
    }
}

/// The device's tiled resources tier (0 where it is not known).
fn tier(device: &ID3D12Device) -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    let mut tier = if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 };
    // `LARP_RT_WHOLE`: the buffers are made whole whatever the device has, for a frame
    // capture: a replay builds the structures again in buffers it maps itself, and one of a
    // capture with reserved buffers stopped the card in a structure build (NVIDIA Nsight
    // Graphics 2026.4 under Proton; whether the mappings are why is not shown).
    // `LARP_WINE_NO_SPARSE` (on by default under Wine; `=0` turns it off): no reserved
    // buffers. A session on an RTX 5070 Ti (driver 620.73, Proton + vkd3d) ended with the
    // whole PC down, the kernel saying `intermapRegisterDmaMapping: Failed to insert new
    // mapping node` and `gpu_vaspace.c:1846/4155` asserts: the GPU virtual address space
    // map/unmap paths that vkd3d's sparse binding (UpdateTileMappings -> vkQueueBindSparse)
    // drives at every chunk map/unmap. Whole buffers take no such path.
    let no_sparse = wine_no_sparse(
        std::env::var("LARP_WINE_NO_SPARSE").ok().as_deref(),
        crate::host::on_wine() && !crate::host::host().is_some_and(|h| h.is_amd()),
    );
    // Read `LARP_RT_WHOLE` before either early return below: behind them
    // it was never read (and never warned on an unknown word) when the
    // tier was below 1.0 or `no_sparse` already made the buffers whole.
    let rt_whole = larp_core::switch::on("LARP_RT_WHOLE");
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && no_sparse {
        tracing::warn!(
            tier,
            "LARP_WINE_NO_SPARSE: no reserved buffers (NVIDIA GPU VA mapping crash under Wine); ray tracing's \
             structure memory, positions' pool and streamed geometry's buffers are made whole (LARP_WINE_NO_SPARSE=0 to undo)"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && rt_whole {
        tracing::info!(
            tier,
            "LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole although the host \
             device has tiled resources"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    TIER.store(tier, Ordering::Relaxed);
    if tier < D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::warn!(
            tier,
            "no tiled resources on the host device: ray tracing's structure memory and positions' pool and the buffers of \
             streamed geometry are made whole"
        );
    } else {
        tracing::info!(
            tier,
            "tiled resources on the host device: ray tracing's structure memory and positions' pool are reserved buffers, \
             mapped where they are used; the buffers of streamed geometry too from tier 2"
        );
    }
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

/// Round a non-empty byte width up to whole chunks without overflowing.
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    let remainder = size % chunk;
    if remainder == 0 {
        Some(size)
    } else {
        size.checked_add(chunk - remainder)
    }
}

/// The inclusive chunk range touched by a byte span, clamped to the buffer.
fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    // A zero-length use still holds the byte at `at`. Saturation makes an
    // oversized range cover the remaining buffer instead of wrapping back
    // to an earlier chunk.
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

/// Dedicated VRAM threshold for committing streamed geometry buffers whole:
/// 14 GiB.
///
/// Using 14 GiB instead of an exact `16 << 30` includes 16 GB GPUs whose
/// driver/OS reserves a few dozen MiB (for example, cards reporting ~16,064 to
/// 16,338 MiB instead of 16,384 MiB), while keeping 8–12 GB GPUs on sparse
/// tile-mapped buffers.
const GEOMETRY_WHOLE_VRAM: u64 = 14 << 30;

/// Physical system RAM threshold for committing streamed geometry buffers
/// whole: 20 GiB.
///
/// Under WDDM a committed `D3D12_HEAP_TYPE_DEFAULT` buffer is charged 1:1 to
/// Windows commit (so it can be paged out on eviction), even while it is
/// resident in VRAM: `Evict` does not lower the charge, only releasing the
/// resource does. A whole buffer therefore charges every byte of its width,
/// where a tile-mapped one charges only the chunks that hold live pieces.
/// 20 GiB includes 24 GB and larger systems (firmware and integrated GPU
/// reserve keep the reported size below 24 GiB, as `GEOMETRY_WHOLE_VRAM` sits
/// below 16 GiB) and keeps 16 GB systems, and an unknown size (0), on
/// tile-mapped buffers.
const GEOMETRY_WHOLE_RAM: u64 = 20 << 30;

/// Minimum active card memory budget required to commit streamed geometry
/// buffers whole: 13.5 GiB.
///
/// A 16 GB card sharing Windows with OBS, browsers, or a `--card-budget` cap
/// can receive an active DXGI process budget around 11.2 GiB despite reporting
/// 16 GiB dedicated VRAM. Committing streamed geometry whole under a tight
/// budget pushes VRAM past 98% and triggers WDDM eviction/paging stalls. When
/// DXGI budget figures are available, require at least 13.5 GiB of active
/// budget; when unavailable (`None`), fall back to the VRAM + RAM check.
const GEOMETRY_WHOLE_BUDGET: u64 = (13 << 30) + (512 << 20);

/// Whether a host with `dedicated_vram` bytes of dedicated VRAM,
/// `physical_ram` bytes of physical system RAM, and current DXGI memory
/// `figures` commits streamed geometry buffers whole instead of tile-mapping
/// them.
#[inline]
fn geometry_whole_fits(
    dedicated_vram: u64,
    physical_ram: u64,
    figures: Option<crate::cardmem::Figures>,
) -> bool {
    if dedicated_vram < GEOMETRY_WHOLE_VRAM || physical_ram < GEOMETRY_WHOLE_RAM {
        return false;
    }
    figures
        .filter(|f| f.budget != 0)
        .is_none_or(|f| f.budget >= GEOMETRY_WHOLE_BUDGET)
}

/// Dedicated VRAM threshold for committing ray tracing's positions pool whole:
/// 20 GiB.
///
/// The positions pool defaults to 512 MiB (`LARP_RT_POSITIONS_MB`), so
/// committing it whole on >= 20 GiB cards costs <= 2.5% of VRAM and eliminates
/// its `UpdateTileMappings` graphics-queue stalls, while keeping 8–16 GB cards
/// on sparse tile-mapped buffers.
const POSITIONS_WHOLE_VRAM: u64 = 20 << 30;

/// Maximum positions pool size eligible for automatic whole-buffer commit
/// (1 GiB). Oversized explicit `LARP_RT_POSITIONS_MB` pools remain sparse.
const POSITIONS_WHOLE_MAX_BYTES: u64 = 1 << 30;

/// Minimum card budget (allowing OS/DXGI margin below 20 GiB and honouring
/// `--card-budget`) required to commit the positions pool whole.
const POSITIONS_WHOLE_BUDGET: u64 = 18 << 30;

/// Whether an adapter with `dedicated_vram` bytes and current card memory
/// `figures` has enough VRAM headroom to commit a [`Class::Positions`] pool of
/// `size` bytes whole instead of tile-mapping it. Stays sparse when `figures`
/// is unavailable so `--card-budget` caps and VRAM headroom are never bypassed.
#[inline]
fn positions_whole_fits(dedicated_vram: u64, size: u64, figures: Option<crate::cardmem::Figures>) -> bool {
    if dedicated_vram < POSITIONS_WHOLE_VRAM || size == 0 || size > POSITIONS_WHOLE_MAX_BYTES {
        return false;
    }
    let Some(f) = figures else {
        return false;
    };
    f.budget >= POSITIONS_WHOLE_BUDGET
        && f.used.saturating_add(size).saturating_add(f.reserve()) <= f.target()
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]), for streamed geometry on hosts with at least 14 GiB dedicated VRAM,
    /// 20 GiB physical RAM, and 13.5 GiB active DXGI budget (when reported), for ray tracing's
    /// positions pool on GPUs with at least 20 GiB dedicated VRAM and headroom, or where it cannot
    /// be made (said once): the caller makes the buffer whole.
    pub(crate) fn new(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        // Streamed geometry on a host with >= 14 GiB dedicated VRAM and >= 20 GiB
        // physical RAM: commit whole instead of tile-mapping so the large
        // geometry buffers avoid per-chunk tile-map overhead. `pieces` commits
        // a DEFAULT buffer whole when `None` is returned, and WDDM charges all of it
        // to Windows commit although it lies in VRAM (`GEOMETRY_WHOLE_RAM`), so with
        // less RAM the buffers stay tile-mapped and charge only their mapped chunks.
        let (vram, ram, figures) = if class == Class::Geometry {
            (host.adapter_memory(), crate::hwinfo::ram_bytes(), crate::cardmem::figures())
        } else {
            (0, 0, None)
        };
        if class == Class::Geometry && geometry_whole_fits(vram, ram, figures) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    vram_mb = vram >> 20,
                    ram_mb = ram >> 20,
                    budget_mb = figures.map_or(0, |f| f.budget >> 20),
                    "streamed geometry: buffers committed whole, not tile-mapped \
                     (dedicated VRAM >= 14 GiB, physical RAM >= 20 GiB, budget >= 13.5 GiB)"
                );
            });
            return None;
        }
        // Ray tracing's positions pool (512 MiB default) on a card with >= 20 GiB
        // dedicated VRAM and healthy budget headroom: commit whole in VRAM instead
        // of tile-mapping to eliminate `UpdateTileMappings` graphics-queue stalls.
        if class == Class::Positions {
            let vram = host.adapter_memory();
            if positions_whole_fits(vram, size, crate::cardmem::figures()) {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::info!(
                        vram_mb = vram >> 20,
                        size_mb = size >> 20,
                        "ray tracing positions' pool: committed whole in VRAM, not tile-mapped \
                         (dedicated VRAM >= 20 GiB)"
                    );
                });
                return None;
            }
        }
        if tier(&host.device) < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
        let Some(resource) = r.as_ref().ok().and(made) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(error = ?r.err(), size, "a reserved buffer could not be made: made whole instead (said once)");
            });
            return None;
        };
        // Said only once a reserved buffer exists, so it never contradicts a
        // whole buffer made for another reason (tier, `LARP_WINE_NO_SPARSE`,
        // `LARP_RT_WHOLE`, a failed creation).
        if class == Class::Geometry && vram >= GEOMETRY_WHOLE_VRAM {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                let budget_mb = figures.map_or(0, |f| f.budget >> 20);
                let why = if ram < GEOMETRY_WHOLE_RAM {
                    "physical RAM < 20 GiB"
                } else {
                    "DXGI VRAM budget < 13.5 GiB"
                };
                tracing::info!(
                    vram_mb = vram >> 20,
                    ram_mb = ram >> 20,
                    budget_mb,
                    "streamed geometry: buffers tile-mapped, not committed whole \
                     (dedicated VRAM >= 14 GiB but {why})"
                );
            });
        }
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry { resource: resource.clone(), chunk, width, class, chunks: BTreeMap::new(), dead: false },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (counted, said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it).
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let host = crate::host::host()?;
        let mut r = registry();
        let Registry { buffers, to_map, .. } = &mut *r;
        let entry = buffers.get_mut(&self.id)?;
        for c in first..=last {
            if let Some(k) = entry.chunks.get_mut(&c) {
                k.users += 1;
                k.idle_at = None;
                continue;
            }
            match crate::heaps::tiles(&host.device, crate::heaps::Kind::Card, self.class.pool(), self.chunk) {
                Some(tiles) => {
                    entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
                    to_map.insert((self.id, c));
                    HELD[self.class as usize].fetch_add(self.chunk, Ordering::Relaxed);
                }
                None => {
                    if c > first {
                        release(&mut r, self.id, first, c - 1);
                    }
                    REFUSED[self.class as usize].fetch_add(1, Ordering::Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            bytes = self.chunk,
                            "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                             counted)"
                        );
                    });
                    return None;
                }
            }
        }
        if !r.to_map.is_empty() {
            PENDING.store(true, Ordering::Release);
        }
        Some(Span { sparse: self.clone(), first, last })
    }
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            let before = entry.chunks.len() as u64;
            entry.chunks.retain(|_, k| k.mapped);
            let freed = before - entry.chunks.len() as u64;
            HELD[self.class as usize].fetch_sub(freed * self.chunk, Ordering::Relaxed);
            if entry.chunks.is_empty() {
                RESERVED[self.class as usize].fetch_sub(self.width, Ordering::Relaxed);
                BUFFERS[self.class as usize].fetch_sub(1, Ordering::Relaxed);
                r.buffers.remove(&self.id).map(|e| e.resource)
            } else {
                entry.dead = true;
                r.dead.push(self.id);
                PENDING.store(true, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire(resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        release(&mut registry(), self.sparse.id, self.first, self.last);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now.
fn release(r: &mut Registry, id: u64, first: u32, last: u32) {
    let Registry { buffers, to_map, idle, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    let now = crate::host::now_us();
    let class = entry.class;
    let class_idle = &mut idle[class as usize];
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            k.idle_at = Some(now);
            class_idle.push_back((now, id, c));
            if class == Class::Structures {
                STRUCTURES_IDLE.store(true, Ordering::Release);
            }
            PENDING.store(true, Ordering::Release);
        } else {
            entry.chunks.remove(&c);
            to_map.remove(&(id, c));
            HELD[class as usize].fetch_sub(entry.chunk, Ordering::Relaxed);
        }
    }
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
struct Op {
    resource: ID3D12Resource,
    tile: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every chunk idle for
/// [`IDLE_US`], and every mapped chunk of a buffer that ended, mapped to NULL, its piece going
/// back once this submission has finished (and an ended buffer with it).
pub(crate) fn send(host: &crate::host::Host) {
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    // Capture `now` before checking `STRUCTURES_IDLE` so any `Structures` chunk
    // pushed concurrently after a `false` read has `at >= now` (cannot expire
    // prematurely even across preemption). Query `cardmem::figures()` outside
    // `SPARSE`'s lock to preserve lock ordering.
    let now = crate::host::now_us();
    let figures = if STRUCTURES_IDLE.load(Ordering::Acquire) { crate::cardmem::figures() } else { None };
    let idle_limits = [
        idle_us_for(Class::Positions, figures),
        idle_us_for(Class::Structures, figures),
        idle_us_for(Class::Geometry, figures),
    ];
    let (mut maps, mut unmaps, mut geom_maps, mut geom_unmaps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, dead, .. } = &mut *r;
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            let tiles = (e.chunk / TILE) as u32;
            let op = Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            };
            if uses_copy_queue(e.class) {
                geom_maps.push(op);
            } else {
                maps.push(op);
            }
            MAPPED[e.class as usize].fetch_add(1, Ordering::Relaxed);
            MAPS[e.class as usize].fetch_add(1, Ordering::Relaxed);
        }
        for (class_idx, queue) in idle.iter_mut().enumerate() {
            let limit = idle_limits[class_idx];
            while let Some(&(at, id, c)) = queue.front() {
                if now.saturating_sub(at) < limit {
                    break;
                }
                queue.pop_front();
                let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
                if !e.chunks.get(&c).is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at)) {
                    continue;
                }
                let Some(k) = e.chunks.remove(&c) else { continue };
                let tiles = (e.chunk / TILE) as u32;
                let op = Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None };
                if uses_copy_queue(e.class) {
                    geom_unmaps.push(op);
                } else {
                    unmaps.push(op);
                }
                back.push(k.tiles);
                let class = e.class as usize;
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            }
        }
        for id in std::mem::take(dead) {
            let Some(e) = buffers.remove(&id) else { continue };
            let (tiles, class) = ((e.chunk / TILE) as u32, e.class as usize);
            let to_copy = uses_copy_queue(e.class);
            for (c, k) in e.chunks {
                let op = Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None };
                if to_copy {
                    geom_unmaps.push(op);
                } else {
                    unmaps.push(op);
                }
                back.push(k.tiles);
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            }
            RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
            BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
            ended.push(e.resource);
        }
        STRUCTURES_IDLE.store(!idle[Class::Structures as usize].is_empty(), Ordering::Release);
        PENDING.store(!to_map.is_empty() || idle.iter().any(|q| !q.is_empty()) || !dead.is_empty(), Ordering::Release);
    }
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, &mut unmaps));
    }
    if !maps.is_empty() {
        host.tiles_send(false, |queue| update(queue, &mut maps));
    }
    if !geom_unmaps.is_empty() {
        host.geometry_tiles_send(true, |queue| update(queue, &mut geom_unmaps));
    }
    if !geom_maps.is_empty() {
        host.geometry_tiles_send(false, |queue| update(queue, &mut geom_maps));
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if !back.is_empty() || !ended.is_empty() {
        crate::host::retire((ended, back));
    }
}

#[inline]
fn uses_copy_queue(class: Class) -> bool {
    class == Class::Geometry
}

/// `ops` on `queue`: one `UpdateTileMappings` a buffer and heap (to NULL: a buffer).
fn update(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    let key = |o: &Op| (o.resource.as_raw() as usize, o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize));
    ops.sort_by_key(key);
    for group in ops.chunk_by(|a, b| key(a) == key(b)) {
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
            group.iter().map(|o| D3D12_TILED_RESOURCE_COORDINATE { X: o.tile, Y: 0, Z: 0, Subresource: 0 }).collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> =
            group.iter().map(|o| D3D12_TILE_REGION_SIZE { NumTiles: o.tiles, UseBox: false.into(), ..Default::default() }).collect();
        let flags: Vec<D3D12_TILE_RANGE_FLAGS> = group
            .iter()
            .map(|o| if o.heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL })
            .collect();
        let offsets: Vec<u32> = group.iter().map(|o| o.heap.as_ref().map_or(0, |h| h.1)).collect();
        let counts: Vec<u32> = group.iter().map(|o| o.tiles).collect();
        let n = group.len() as u32;
        // SAFETY: our queue, a live reserved buffer and heap; arrays of `n` each; the regions lie
        // in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                &group[0].resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                group[0].heap.as_ref().map(|h| &h.0),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(test)]
mod span_tests {
    use super::{
        Class, IDLE_US, POSITIONS_WHOLE_MAX_BYTES, POSITIONS_WHOLE_VRAM, STRUCTURES_RELAX_HEADROOM,
        STRUCTURES_RELAXED_IDLE_US, geometry_whole_fits, idle_us_for, positions_whole_fits, round_up_to_chunk,
        span_chunks, wine_no_sparse,
    };
    use crate::cardmem::Figures;

    /// Ample system RAM, so only the VRAM side decides.
    const RAM_32GB: u64 = 32 << 30;

    #[test]
    fn geometry_whole_threshold_includes_16gb_cards_with_os_reserve_and_excludes_12gb() {
        let roomy_16g = Some(Figures { budget: 15 << 30, system: 15 << 30, used: 4 << 30 });
        // Unknown (0), 8 GB, and 12 GB cards stay sparse/tiled.
        assert!(!geometry_whole_fits(0, RAM_32GB, None));
        assert!(!geometry_whole_fits(8 << 30, RAM_32GB, None));
        assert!(!geometry_whole_fits(12 << 30, RAM_32GB, None));
        assert!(!geometry_whole_fits((14 << 30) - 1, RAM_32GB, roomy_16g));
        // 14 GiB boundary and 16 GB cards with slightly < 16,384 MiB reported VRAM.
        assert!(geometry_whole_fits(14 << 30, RAM_32GB, None));
        assert!(geometry_whole_fits(16_064 << 20, RAM_32GB, roomy_16g));
        assert!(geometry_whole_fits(16_338 << 20, RAM_32GB, roomy_16g));
        assert!(geometry_whole_fits(24 << 30, RAM_32GB, roomy_16g));
        // Tight DXGI budget on a 16 GB card (e.g. 11.2 GiB with OBS/desktop apps or
        // `--card-budget`) stays tile-mapped to avoid WDDM paging spikes.
        let tight_11_2g = Some(Figures { budget: 11_468 << 20, system: 11_468 << 20, used: 4 << 30 });
        let boundary_lo = Some(Figures { budget: super::GEOMETRY_WHOLE_BUDGET - 1, system: 15 << 30, used: 4 << 30 });
        let boundary_ok = Some(Figures { budget: super::GEOMETRY_WHOLE_BUDGET, system: 15 << 30, used: 4 << 30 });
        let zero_budget = Some(Figures { budget: 0, system: 0, used: 0 });
        assert!(!geometry_whole_fits(16_338 << 20, RAM_32GB, tight_11_2g));
        assert!(!geometry_whole_fits(16_338 << 20, RAM_32GB, boundary_lo));
        assert!(geometry_whole_fits(16_338 << 20, RAM_32GB, boundary_ok));
        assert!(geometry_whole_fits(16_338 << 20, RAM_32GB, zero_budget));
        assert!(!geometry_whole_fits(24 << 30, RAM_32GB, tight_11_2g));
    }

    #[test]
    fn geometry_whole_needs_20gib_ram_so_16gb_systems_stay_tiled() {
        // A whole DEFAULT buffer is charged to Windows commit in full, so a
        // 16 GB system keeps tile-mapped buffers whatever its card has.
        for vram in [16_338u64 << 20, 24 << 30] {
            // Unknown (0), 16 GB as installed, 16 GB as Windows reports it, and the boundary.
            assert!(!geometry_whole_fits(vram, 0, None), "vram {vram}: unknown RAM");
            assert!(
                !geometry_whole_fits(vram, 15_900 << 20, None),
                "vram {vram}: 16 GB reported"
            );
            assert!(!geometry_whole_fits(vram, 16 << 30, None), "vram {vram}: 16 GiB");
            assert!(
                !geometry_whole_fits(vram, (20 << 30) - 1, None),
                "vram {vram}: 20 GiB - 1"
            );
            // The boundary, 24 GB as Windows reports it, and 32 GB.
            assert!(geometry_whole_fits(vram, 20 << 30, None), "vram {vram}: 20 GiB");
            assert!(
                geometry_whole_fits(vram, 23_800 << 20, None),
                "vram {vram}: 24 GB reported"
            );
            assert!(geometry_whole_fits(vram, 32 << 30, None), "vram {vram}: 32 GiB");
        }
        // The failing configuration: a 16 GB card in a 16 GB PC stays tiled;
        // the same card with 24 or 32 GB of RAM commits whole.
        assert!(!geometry_whole_fits(16_338 << 20, 15_900 << 20, None));
        assert!(!geometry_whole_fits(16_338 << 20, 16 << 30, None));
        assert!(geometry_whole_fits(16_338 << 20, 24 << 30, None));
        assert!(geometry_whole_fits(16_338 << 20, 32 << 30, None));
        // Ample RAM does not lift a 12 GB card (control for the VRAM side).
        assert!(!geometry_whole_fits(12 << 30, 32 << 30, None));
    }

    #[test]
    fn positions_whole_threshold_requires_20gib_vram_bounded_size_and_budget_headroom() {
        let pool = 512 << 20;
        let roomy_24g = Some(Figures { budget: 23 << 30, system: 23 << 30, used: 8 << 30 });
        let roomy_32g = Some(Figures { budget: 31 << 30, system: 31 << 30, used: 9 << 30 });
        let roomy_20g = Some(Figures { budget: 19 << 30, system: 19 << 30, used: 7 << 30 });

        // Unknown, 8 GB, 12 GB, 16 GB, and just below 20 GiB stay sparse.
        assert!(!positions_whole_fits(0, pool, None));
        assert!(!positions_whole_fits(8 << 30, pool, None));
        assert!(!positions_whole_fits(12 << 30, pool, None));
        assert!(!positions_whole_fits(16 << 30, pool, None));
        assert!(!positions_whole_fits(POSITIONS_WHOLE_VRAM - 1, pool, roomy_20g));

        // >= 20 GiB dedicated VRAM with default 512 MiB pool commits whole when budget figures confirm headroom.
        assert!(positions_whole_fits(POSITIONS_WHOLE_VRAM, pool, roomy_20g));
        assert!(positions_whole_fits(24 << 30, pool, roomy_24g));
        assert!(positions_whole_fits(32 << 30, pool, roomy_32g));

        // Unavailable DXGI figures (`None`) stay sparse rather than bypassing `--card-budget` / headroom checks.
        assert!(!positions_whole_fits(24 << 30, pool, None));
        assert!(!positions_whole_fits(32 << 30, pool, None));

        // Zero or oversized (> 1 GiB explicit LARP_RT_POSITIONS_MB) pools stay sparse.
        assert!(!positions_whole_fits(32 << 30, 0, roomy_32g));
        assert!(positions_whole_fits(32 << 30, POSITIONS_WHOLE_MAX_BYTES, roomy_32g));
        assert!(!positions_whole_fits(32 << 30, POSITIONS_WHOLE_MAX_BYTES + 1, roomy_32g));

        // `--card-budget` capping below 18 GiB keeps the pool sparse even on a 32 GiB card.
        let capped_16g = Some(Figures { budget: 16 << 30, system: 31 << 30, used: 6 << 30 });
        assert!(!positions_whole_fits(32 << 30, pool, capped_16g));

        // Tight headroom (used + pool + reserve > target) keeps the pool sparse.
        let tight_24g = Some(Figures { budget: 23 << 30, system: 23 << 30, used: 21 << 30 });
        assert!(!positions_whole_fits(24 << 30, pool, tight_24g));
    }

    #[test]
    fn structures_idle_relaxes_only_above_8gib_headroom_and_keeps_other_classes_tight() {
        // Unknown figures stay at the default 2s idle window.
        assert_eq!(idle_us_for(Class::Structures, None), IDLE_US);

        // Exact 8 GiB headroom boundary stays at 2s; 1 byte above relaxes to 30s.
        let f = Figures { budget: 24 << 30, system: 24 << 30, used: 0 };
        let target = f.target();
        let at_boundary = Some(Figures { used: target - STRUCTURES_RELAX_HEADROOM, ..f });
        let above_boundary = Some(Figures { used: target - STRUCTURES_RELAX_HEADROOM - 1, ..f });
        let over_target = Some(Figures { used: target + (1 << 30), ..f });
        assert_eq!(idle_us_for(Class::Structures, at_boundary), IDLE_US);
        assert_eq!(idle_us_for(Class::Structures, above_boundary), STRUCTURES_RELAXED_IDLE_US);
        assert_eq!(idle_us_for(Class::Structures, over_target), IDLE_US);

        // Tight 12–16 GiB VRAM stays at 2s; roomy 24–32 GiB relaxes to 30s.
        let tight_16g = Some(Figures { budget: 15 << 30, system: 15 << 30, used: 10 << 30 });
        let roomy_32g = Some(Figures { budget: 31 << 30, system: 31 << 30, used: 9 << 30 });
        assert_eq!(idle_us_for(Class::Structures, tight_16g), IDLE_US);
        assert_eq!(idle_us_for(Class::Structures, roomy_32g), STRUCTURES_RELAXED_IDLE_US);

        // Other classes never relax even with abundant headroom.
        assert_eq!(idle_us_for(Class::Positions, roomy_32g), IDLE_US);
        assert_eq!(idle_us_for(Class::Geometry, roomy_32g), IDLE_US);
    }

    #[test]
    fn rounds_nonempty_width_without_overflow() {
        assert_eq!(round_up_to_chunk(0, 4), Some(4));
        assert_eq!(round_up_to_chunk(4, 4), Some(4));
        assert_eq!(round_up_to_chunk(5, 4), Some(8));
        assert_eq!(round_up_to_chunk(u64::MAX, 4), None);
        assert_eq!(round_up_to_chunk(1, 0), None);
    }

    #[test]
    fn span_uses_one_byte_for_zero_length_and_clamps_to_width() {
        assert_eq!(span_chunks(16, 4, 3, 0), Some((0, 0)));
        assert_eq!(span_chunks(16, 4, 3, 2), Some((0, 1)));
        assert_eq!(span_chunks(16, 4, 12, 100), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 16, 1), None);
    }

    #[test]
    fn overflowing_span_end_saturates_at_buffer_end() {
        assert_eq!(span_chunks(16, 4, 15, u64::MAX), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 8, u64::MAX), Some((2, 3)));
    }

    #[test]
    fn wine_no_sparse_is_off_only_for_trimmed_zero() {
        // Unset (or not text: `env::var` errors there too, folded into
        // `None` by the caller) keeps the Wine default, whatever it is.
        assert!(wine_no_sparse(None, true), "unset on Wine");
        assert!(!wine_no_sparse(None, false), "unset off Wine");
        // The literal `0` -- with the trailing space cmd keeps
        // (`set LARP_WINE_NO_SPARSE=0 && ...` stores `"0 "`) gone --
        // undoes the workaround on either default.
        for value in ["0", "0 ", " 0", " 0\r"] {
            assert!(!wine_no_sparse(Some(value), true), "{value:?} on Wine");
            assert!(!wine_no_sparse(Some(value), false), "{value:?} off Wine");
        }
        // `0` is the only off word here (see the variable's docs): any
        // other set value asks for no reserved buffers, `off` included --
        // the switch words are not widened to this variable.
        for value in ["1", "", "00", "off"] {
            assert!(wine_no_sparse(Some(value), false), "{value:?}");
        }
    }

    #[test]
    fn only_geometry_tile_mappings_route_to_copy_queue() {
        assert!(super::uses_copy_queue(super::Class::Geometry));
        assert!(!super::uses_copy_queue(super::Class::Positions));
        assert!(!super::uses_copy_queue(super::Class::Structures));
    }
}
