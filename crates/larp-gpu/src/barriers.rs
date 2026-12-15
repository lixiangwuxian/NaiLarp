//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
pub(crate) const SYNC_CLEAR_UNORDERED_ACCESS_VIEW: u32 = 0x8000;
const SYNC_VIDEO_DECODE: u32 = 0x10_0000;
const SYNC_VIDEO_PROCESS: u32 = 0x20_0000;
const SYNC_VIDEO_ENCODE: u32 = 0x40_0000;
pub(crate) const SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x80_0000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_STREAM_OUTPUT: u32 = 0x100;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_VIDEO_DECODE_READ: u32 = 0x2_0000;
const ACCESS_VIDEO_DECODE_WRITE: u32 = 0x4_0000;
const ACCESS_VIDEO_PROCESS_READ: u32 = 0x8_0000;
const ACCESS_VIDEO_PROCESS_WRITE: u32 = 0x10_0000;
const ACCESS_VIDEO_ENCODE_READ: u32 = 0x20_0000;
const ACCESS_VIDEO_ENCODE_WRITE: u32 = 0x40_0000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_VIDEO_DECODE_READ: u32 = 12;
const LAYOUT_VIDEO_DECODE_WRITE: u32 = 13;
const LAYOUT_VIDEO_PROCESS_READ: u32 = 14;
const LAYOUT_VIDEO_PROCESS_WRITE: u32 = 15;
const LAYOUT_VIDEO_ENCODE_READ: u32 = 16;
const LAYOUT_VIDEO_ENCODE_WRITE: u32 = 17;
const LAYOUT_DIRECT_QUEUE_COMMON: u32 = 18;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_QUEUE_COPY_SOURCE: u32 = 22;
const LAYOUT_DIRECT_QUEUE_COPY_DEST: u32 = 23;
const LAYOUT_COMPUTE_QUEUE_COMMON: u32 = 24;
const LAYOUT_COMPUTE_QUEUE_GENERIC_READ: u32 = 25;
const LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS: u32 = 26;
const LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE: u32 = 27;
const LAYOUT_COMPUTE_QUEUE_COPY_SOURCE: u32 = 28;
const LAYOUT_COMPUTE_QUEUE_COPY_DEST: u32 = 29;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// Sync bits legal on a `D3D12_BUFFER_BARRIER` (excludes texture-only scopes
/// DEPTH_STENCIL, RENDER_TARGET, RESOLVE).
const BUFFER_SYNC_MASK: u32 = SYNC_ALL
    | SYNC_DRAW
    | SYNC_INDEX_INPUT
    | SYNC_VERTEX_SHADING
    | SYNC_PIXEL_SHADING
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_EXECUTE_INDIRECT
    | SYNC_ALL_SHADING
    | SYNC_NON_PIXEL_SHADING
    | SYNC_CLEAR_UNORDERED_ACCESS_VIEW;

/// Access bits legal on a non-RTAS `D3D12_BUFFER_BARRIER` (excludes
/// texture-only accesses, RTAS-only accesses, and `ACCESS_NO_ACCESS`;
/// `ACCESS_COMMON` is 0).
///
/// Resting Enhanced `Shadow` buffer barriers MUST use explicit
/// `BUFFER_ACCESS_MASK` (never `ACCESS_COMMON = 0`): on NVIDIA Blackwell
/// (driver 610.74), `D3D12_BUFFER_BARRIER` with `AccessBefore = 0` or
/// `AccessAfter = 0` skips UAV/SRV/VB/IB/Indirect cache flush/invalidation,
/// corrupting terrain, GPU-culled geometry, and compute-skinned meshes.
pub(crate) const BUFFER_ACCESS_MASK: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_STREAM_OUTPUT
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(align_of::<Buffer>() == align_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever records
/// the barrier holds it), offset 0, and size `u64::MAX` (whole buffer, as
/// D3D12 Enhanced Barriers require).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Buffer {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

impl Buffer {
    /// A whole-buffer enhanced barrier on `resource` (`Offset = 0`, `Size = u64::MAX`).
    ///
    /// Both access masks must be explicit non-zero buffer access bits
    /// (use [`BUFFER_ACCESS_MASK`] for the resting full-buffer scope, never
    /// [`ACCESS_COMMON`]).
    pub(crate) fn whole(resource: &ID3D12Resource, sync: [u32; 2], access: [u32; 2]) -> Self {
        debug_assert!(
            access[0] != ACCESS_COMMON && access[1] != ACCESS_COMMON,
            "D3D12_BUFFER_BARRIER must use explicit access bits (BUFFER_ACCESS_MASK), not ACCESS_COMMON (0)"
        );
        Self { sync, access, resource: resource.as_raw(), offset: 0, size: u64::MAX }
    }

    /// Resting full-buffer enhanced barrier (`[SYNC_ALL, SYNC_ALL]` /
    /// `[BUFFER_ACCESS_MASK, BUFFER_ACCESS_MASK]`) on an Enhanced `Shadow`.
    pub(crate) fn resting(resource: &ID3D12Resource) -> Self {
        Self::whole(resource, [SYNC_ALL, SYNC_ALL], [BUFFER_ACCESS_MASK, BUFFER_ACCESS_MASK])
    }

    /// Opening copy-bracket enhanced barrier (`[SYNC_ALL, SYNC_COPY]` /
    /// `[BUFFER_ACCESS_MASK, access_after]`) on an Enhanced `Shadow`.
    pub(crate) fn open_copy(resource: &ID3D12Resource, access_after: u32) -> Self {
        Self::whole(resource, [SYNC_ALL, SYNC_COPY], [BUFFER_ACCESS_MASK, access_after])
    }

    /// Closing copy-bracket enhanced barrier (`[SYNC_COPY, SYNC_ALL]` /
    /// `[access_before, BUFFER_ACCESS_MASK]`) on an Enhanced `Shadow`.
    pub(crate) fn close_copy(resource: &ID3D12Resource, access_before: u32) -> Self {
        Self::whole(resource, [SYNC_COPY, SYNC_ALL], [access_before, BUFFER_ACCESS_MASK])
    }

    /// Whether two buffer barriers target the same host `ID3D12Resource`.
    #[inline]
    pub(crate) fn same_resource(&self, other: &Self) -> bool {
        self.resource == other.resource
    }
}

/// A legacy NULL UAV barrier (synchronizes all UAV / RTAS resources).
pub(crate) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// A legacy targeted UAV barrier on a single host resource.
///
/// The returned barrier borrows `resource` without incrementing its refcount
/// (matching [`crate::host::transition`]); the caller must keep `resource`
/// alive across the `ResourceBarrier` call.
pub(crate) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed COM pointer; `ManuallyDrop` never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// Whether title `LAYOUT_SHADER_RESOURCE` barriers must be widened to
/// `LAYOUT_GENERIC_READ` + `ACCESS_COPY_SOURCE` + `SYNC_COPY`.
///
/// Always `false`: all layer-internal copy sites that can read a title texture
/// in `LAYOUT_SHADER_RESOURCE` (`list::copy_into_block`, `texture::alias`,
/// `dlssfg::dispatched`, `copyback::build_brackets`, `hudless`, `capture`)
/// explicitly bracket their copies with Enhanced Barriers (`bracket_in_list` /
/// `bracket` / `around`), keeping title SRV transitions in compressed
/// `LAYOUT_SHADER_RESOURCE` (preserving DCC / Hi-Z) without `SYNC_COPY`.
#[inline]
fn widen_srv_for_copy() -> bool {
    false
}

/// Whether `layout` is any D3D12 unordered-access layout (generic, direct-queue,
/// or compute-queue).
#[inline]
fn is_uav_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_UNORDERED_ACCESS
            | LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
            | LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
    )
}

/// Ensures a depth-twin barrier side `(layout, access, sync)` covers `SYNC_COPY`
/// and non-`ACCESS_NO_ACCESS` (without illegally pairing `SYNC_CLEAR_UAV` with
/// `ACCESS_COMMON`), so `twin_in` / `twin_out` copies maintain D3D12 Enhanced
/// Barriers ordering and Sequential Barriers containment.
#[inline]
fn ensure_copy_scope(side: &mut (u32, u32, u32)) {
    if side.2 & (SYNC_ALL | SYNC_COPY) == 0 {
        side.2 |= SYNC_COPY;
    }
    if side.1 == ACCESS_NO_ACCESS {
        side.1 = ACCESS_COMMON;
    }
    if side.1 == ACCESS_COMMON && (side.2 & SYNC_CLEAR_UNORDERED_ACCESS_VIEW != 0) {
        side.2 = SYNC_ALL;
    }
}

/// Adjusts `(before, after)` of a depth-twin texture barrier for `action` so
/// every `TwinIn` / `TwinOut` / `UavBarrier` sequence satisfies D3D12
/// Sequential Barriers containment:
/// - `TwinIn`: `after` covers `SYNC_COPY` + non-`NO_ACCESS`; the closing
///   barrier right after `twin_in` preserves `after.2` as `SyncBefore` and
///   steps `SyncAfter` down to `SYNC_COPY`.
/// - `TwinOut`: `before` covers `SYNC_COPY` + non-`NO_ACCESS`, containing both
///   the `twin_in` closing `SYNC_COPY` and `depth_written`'s exit `SYNC_COPY`.
/// - `UavBarrier`: if leaving UAV (`from_uav`), `before` covers `SYNC_COPY` +
///   non-`NO_ACCESS`; if entering/staying UAV (`to_uav`), any non-`SYNC_NONE`
///   `after` is clamped to `(LAYOUT_COMMON, ACCESS_COMMON, SYNC_COPY)` so
///   `depth.texture` never leaves an uncontained `COMPUTE`/`SYNC_ALL` scope.
#[inline]
fn adjust_depth_twin_sides(
    action: TwinAction,
    from_uav: bool,
    to_uav: bool,
    before: &mut (u32, u32, u32),
    after: &mut (u32, u32, u32),
) {
    match action {
        TwinAction::None => {}
        TwinAction::TwinIn => {
            ensure_copy_scope(after);
        }
        TwinAction::TwinOut => {
            ensure_copy_scope(before);
        }
        TwinAction::UavBarrier => {
            if from_uav {
                ensure_copy_scope(before);
            }
            if to_uav && after.2 != SYNC_NONE {
                after.0 = LAYOUT_COMMON;
                after.1 = ACCESS_COMMON;
                after.2 = SYNC_COPY;
            }
        }
    }
}

/// Closing barrier emitted on `depth.texture` immediately after `twin_in`:
/// preserves `entry_sync_after` on `SyncBefore` (matching the entry barrier's
/// `SyncAfter`) and steps `SyncAfter` down to `SYNC_COPY` / `ACCESS_COMMON` so
/// subsequent `twin_out` copies are ordered and every `TwinOut` / `UavBarrier`
/// exit satisfies Sequential Barriers containment.
#[inline]
fn depth_twin_in_close(resource: *mut core::ffi::c_void, sub: [u32; 6], entry_sync_after: u32) -> Texture {
    Texture {
        sync: [entry_sync_after, SYNC_COPY],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [LAYOUT_COMMON, LAYOUT_COMMON],
        resource,
        sub,
        flags: 0,
    }
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for. `widen_srv`: whether shader-resource layouts
/// must also permit unbracketed `COPY_SOURCE` reads ([`widen_srv_for_copy`]).
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool, widen_srv: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS | LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
            if depth_unordered =>
        {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                // `D3D12Core.dll` rejects `SYNC_CLEAR_UNORDERED_ACCESS_VIEW` paired with `ACCESS_COMMON`.
                let sync = if sync & SYNC_CLEAR_UNORDERED_ACCESS_VIEW != 0 {
                    SYNC_ALL
                } else {
                    with_copy(sync)
                };
                (LAYOUT_COMMON, ACCESS_COMMON, sync)
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ if widen_srv => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync == SYNC_NONE && access != ACCESS_NO_ACCESS {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered, widen_srv_for_copy()).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(
            layout,
            LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_QUEUE_COPY_SOURCE | LAYOUT_COMPUTE_QUEUE_COPY_SOURCE
        ),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// Whether `layout` is a multi-access layout that already permits `access`
/// without a layout transition, so only a same-layout sync/access bracket is
/// needed to ensure D3D12 synchronization and cache visibility (e.g. when the
/// preceding barrier in the same `ExecuteCommandLists` only exposed
/// `ACCESS_SHADER_RESOURCE` / `SYNC_PIXEL_SHADING`).
#[inline]
fn same_layout_holds_copy(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_COPY_SOURCE => matches!(
            layout,
            LAYOUT_COMMON | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_QUEUE_COMMON | LAYOUT_DIRECT_GENERIC_READ
        ),
        ACCESS_COPY_DEST => matches!(layout, LAYOUT_COMMON | LAYOUT_DIRECT_QUEUE_COMMON),
        _ => false,
    }
}

/// Same-layout sync/access bracket on a multi-access copy-compatible layout
/// (`COMMON`, `GENERIC_READ`, `DIRECT_QUEUE_COMMON`, `DIRECT_GENERIC_READ`):
/// avoids any layout transition while guaranteeing `SYNC_ALL`/`ACCESS_COMMON`
/// Sequential Barriers containment into `SYNC_COPY`/`access` and restoring
/// [`layout_sync_access`]`(layout)` afterward.
fn same_layout_around_fields(layout: u32, access: u32) -> ([[u32; 2]; 2], [[u32; 2]; 2], [[u32; 2]; 2]) {
    let (sync_back, held_back) = layout_sync_access(layout);
    (
        [[SYNC_ALL, SYNC_COPY], [SYNC_COPY, sync_back]],
        [[ACCESS_COMMON, access], [access, held_back]],
        [[layout, layout], [layout, layout]],
    )
}

fn same_layout_around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let ([to_sync, back_sync], [to_access, back_access], [to_layout, back_layout]) =
        same_layout_around_fields(layout, access);
    [
        Texture { sync: to_sync, access: to_access, layout: to_layout, resource, sub, flags: 0 },
        Texture { sync: back_sync, access: back_access, layout: back_layout, resource, sub, flags: 0 },
    ]
}

/// Computes the optional `(there, back)` Enhanced Barrier pair needed to use
/// subresource range `sub` of `texture` (currently in `layout`) with `access`.
///
/// - Dedicated target layouts already synced for `access` return `None`.
/// - Multi-access layouts (`COMMON`, `GENERIC_READ`, and direct-queue variants)
///   use a zero-transition same-layout sync/access bracket for `ACCESS_COPY_SOURCE`
///   (and for `ACCESS_COPY_DEST` when `in_list` is true).
/// - All other layouts (including compressed `LAYOUT_SHADER_RESOURCE`) use
///   [`around`] to transition to `COPY_SOURCE` / `COPY_DEST` / `SHADER_RESOURCE`
///   and restore `layout`.
fn bracket_pair_for_layout(
    texture: &ID3D12Resource,
    sub: [u32; 6],
    layout: u32,
    access: u32,
    in_list: bool,
) -> Option<[Texture; 2]> {
    match access {
        ACCESS_COPY_SOURCE => {
            if matches!(
                layout,
                LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_QUEUE_COPY_SOURCE | LAYOUT_COMPUTE_QUEUE_COPY_SOURCE
            ) {
                None
            } else if same_layout_holds_copy(layout, access) {
                Some(same_layout_around(texture, sub, layout, access))
            } else {
                Some(around(texture, sub, layout, access))
            }
        }
        ACCESS_COPY_DEST => {
            if matches!(
                layout,
                LAYOUT_COPY_DEST | LAYOUT_DIRECT_QUEUE_COPY_DEST | LAYOUT_COMPUTE_QUEUE_COPY_DEST
            ) {
                None
            } else if same_layout_holds_copy(layout, access) {
                if in_list { Some(same_layout_around(texture, sub, layout, access)) } else { None }
            } else {
                Some(around(texture, sub, layout, access))
            }
        }
        _ => {
            if holds(layout, access) {
                None
            } else {
                Some(around(texture, sub, layout, access))
            }
        }
    }
}

/// Bounded per-list multi-subresource layout tracker (16 shards) so
/// [`bracket_in_list`] knows the exact in-list layout of multi-mip / array /
/// depth-stencil textures (`shape != [1, 1, 1]`) without touching `host.rs`.
const MULTI_LAYOUT_SHARDS: usize = 16;
const MULTI_LAYOUT_CAP: usize = 16;

struct MultiListEntry {
    list_id: u64,
    entries: Vec<(usize, [u32; 6], u32)>,
}

static MULTI_LIST_LAYOUTS: [std::sync::Mutex<Vec<MultiListEntry>>; MULTI_LAYOUT_SHARDS] =
    [const { std::sync::Mutex::new(Vec::new()) }; MULTI_LAYOUT_SHARDS];

#[inline]
fn multi_layout_shard(list_id: u64) -> usize {
    (list_id as usize) & (MULTI_LAYOUT_SHARDS - 1)
}

fn record_list_multi_layouts(list_id: u64, stated: &[StatedEntry]) {
    let mut any = false;
    for &(_, copy_ptr, _, _, _) in stated {
        // SAFETY: `copy_ptr` is alive for the duration of `title_groups`.
        if unsafe { &*copy_ptr }.shape() != [1, 1, 1] {
            any = true;
            break;
        }
    }
    if !any {
        return;
    }
    let mut shard = MULTI_LIST_LAYOUTS[multi_layout_shard(list_id)]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let slot = if let Some(pos) = shard.iter().position(|e| e.list_id == list_id) {
        &mut shard[pos]
    } else {
        if shard.len() >= MULTI_LAYOUT_CAP
            && let Some((oldest, _)) = shard.iter().enumerate().min_by_key(|(_, e)| e.list_id)
        {
            shard.swap_remove(oldest);
        }
        shard.push(MultiListEntry { list_id, entries: Vec::new() });
        shard.last_mut().unwrap()
    };
    for &(_, copy_ptr, sub, layout, _) in stated {
        // SAFETY: `copy_ptr` is alive for the duration of `title_groups`.
        if unsafe { &*copy_ptr }.shape() != [1, 1, 1] {
            slot.entries.push((copy_ptr as usize, sub, layout));
        }
    }
}

fn apply_subresource_layout(shape: [u32; 3], all: &mut u32, each: &mut Vec<u32>, sub: [u32; 6], layout: u32) {
    if sub[1] == 0 && sub[0] == ALL_SUBRESOURCES {
        *all = layout;
        each.clear();
        return;
    }
    let [mips, slices, planes] = shape;
    let Some(total) = (mips as usize)
        .checked_mul(slices as usize)
        .and_then(|n| n.checked_mul(planes as usize))
    else {
        return;
    };
    if total == 0 {
        return;
    }
    if sub[1] == 0 {
        let index = sub[0] as usize;
        if index >= total {
            return;
        }
        if each.is_empty() {
            if *all == layout {
                return;
            }
            *each = vec![*all; total];
        }
        if let Some(l) = each.get_mut(index) {
            *l = layout;
        }
    } else {
        let p_end = sub[4].saturating_add(sub[5]).min(planes);
        let s_end = sub[2].saturating_add(sub[3]).min(slices);
        let m_end = sub[0].saturating_add(sub[1]).min(mips);
        if sub[4] >= p_end || sub[2] >= s_end || sub[0] >= m_end {
            return;
        }
        if sub[4] == 0 && p_end == planes && sub[2] == 0 && s_end == slices && sub[0] == 0 && m_end == mips {
            *all = layout;
            each.clear();
            return;
        }
        if each.is_empty() {
            if *all == layout {
                return;
            }
            *each = vec![*all; total];
        }
        let mips_len = mips as usize;
        let plane_stride = mips_len * (slices as usize);
        for plane in sub[4]..p_end {
            for slice in sub[2]..s_end {
                let row = (slice as usize) * mips_len + (plane as usize) * plane_stride;
                for mip in sub[0]..m_end {
                    if let Some(l) = each.get_mut(row + (mip as usize)) {
                        *l = layout;
                    }
                }
            }
        }
    }
}

/// Computes `(there, back)` Enhanced Barriers for a layer-internal copy recorded
/// inside a live title command list `list` (`list::copy_into_block`,
/// `texture::alias`, `dlssfg::dispatched`).
///
/// - Layer-owned legacy textures (`copy.rest().is_some()`) return empty vectors
///   (they are managed via `HostList::own_use`).
/// - Single-subresource textures (`shape == [1, 1, 1]`) query `list.layout_now(copy)`
///   directly with zero locking.
/// - Multi-subresource textures replay any in-list transitions recorded on `list`
///   onto `copy.layouts()` and bracket either `sub_opt` (`Some(sub)`) or all
///   subresources (`None`).
pub(crate) fn bracket_in_list(
    list: &HostList,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    sub_opt: Option<u32>,
    access: u32,
) -> (Vec<Texture>, Vec<Texture>) {
    if copy.rest().is_some() {
        return (Vec::new(), Vec::new());
    }
    let mut there = Vec::new();
    let mut back = Vec::new();
    let shape = copy.shape();
    if shape == [1, 1, 1] {
        if let Some(layout) = list.layout_now(copy) {
            let sub = sub_opt.map_or(WHOLE, |i| [i, 0, 0, 0, 0, 0]);
            if let Some([to, from]) = bracket_pair_for_layout(&copy.texture, sub, layout, access, true) {
                there.push(to);
                back.push(from);
            }
        }
    } else {
        let initial = copy.layouts();
        let mut all = LAYOUT_COMMON;
        let mut each = Vec::new();
        if initial.len() == 1 && initial[0].0 == WHOLE {
            all = initial[0].1;
        } else {
            each = initial.iter().map(|&(_, l)| l).collect();
        }
        let list_id = list.id();
        let target = std::sync::Arc::as_ptr(copy) as usize;
        {
            let shard = MULTI_LIST_LAYOUTS[multi_layout_shard(list_id)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = shard.iter().find(|e| e.list_id == list_id) {
                for &(ptr, sub, layout) in &entry.entries {
                    if ptr == target {
                        apply_subresource_layout(shape, &mut all, &mut each, sub, layout);
                    }
                }
            }
        }
        if let Some(sub_idx) = sub_opt {
            let layout = if each.is_empty() {
                all
            } else {
                each.get(sub_idx as usize).copied().unwrap_or(all)
            };
            if let Some([to, from]) =
                bracket_pair_for_layout(&copy.texture, [sub_idx, 0, 0, 0, 0, 0], layout, access, true)
            {
                there.push(to);
                back.push(from);
            }
        } else if each.is_empty() {
            if let Some([to, from]) = bracket_pair_for_layout(&copy.texture, WHOLE, all, access, true) {
                there.push(to);
                back.push(from);
            }
        } else {
            for (idx, &layout) in each.iter().enumerate() {
                if let Some([to, from]) =
                    bracket_pair_for_layout(&copy.texture, [idx as u32, 0, 0, 0, 0, 0], layout, access, true)
                {
                    there.push(to);
                    back.push(from);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout already holds the access.
/// One in no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if let Some([to, from]) = bracket_pair_for_layout(&texture.texture, sub, layout, access, false) {
            there.push(to);
            back.push(from);
        }
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// Derives the tightest D3D12 Enhanced Barriers `(sync, access)` pair valid for
/// any texture subresource in host `layout`.
///
/// Single-access layouts map to their exact pipeline sync and access bits.
/// Multi-access layouts (`COMMON`, `GENERIC_READ`, and their queue-specific
/// variants) use `ACCESS_COMMON` with the exact union of sync scopes legal for
/// that layout so textures without depth/UAV/SRV creation flags never violate
/// D3D12 Debug Layer resource-flag checks. `UNDEFINED` maps to
/// `(SYNC_NONE, ACCESS_NO_ACCESS)`, and unrecognized layouts fall back
/// conservatively to `(SYNC_ALL, ACCESS_COMMON)`.
pub(crate) fn layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        // `COMMON` (0) permits UAV clears while `D3D12Core.dll` rejects
        // `SYNC_CLEAR_UNORDERED_ACCESS_VIEW` paired with `ACCESS_COMMON`,
        // matching `DIRECT_QUEUE_COMMON` and `COMPUTE_QUEUE_COMMON`.
        LAYOUT_COMMON => (SYNC_ALL, ACCESS_COMMON),
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            (SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE, ACCESS_COMMON)
        }
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS => {
            (SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW, ACCESS_UNORDERED_ACCESS)
        }
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_QUEUE_COPY_SOURCE | LAYOUT_COMPUTE_QUEUE_COPY_SOURCE => {
            (SYNC_COPY, ACCESS_COPY_SOURCE)
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_QUEUE_COPY_DEST | LAYOUT_COMPUTE_QUEUE_COPY_DEST => {
            (SYNC_COPY, ACCESS_COPY_DEST)
        }
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        LAYOUT_SHADING_RATE_SOURCE => (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        LAYOUT_VIDEO_DECODE_READ => (SYNC_VIDEO_DECODE, ACCESS_VIDEO_DECODE_READ),
        LAYOUT_VIDEO_DECODE_WRITE => (SYNC_VIDEO_DECODE, ACCESS_VIDEO_DECODE_WRITE),
        LAYOUT_VIDEO_PROCESS_READ => (SYNC_VIDEO_PROCESS, ACCESS_VIDEO_PROCESS_READ),
        LAYOUT_VIDEO_PROCESS_WRITE => (SYNC_VIDEO_PROCESS, ACCESS_VIDEO_PROCESS_WRITE),
        LAYOUT_VIDEO_ENCODE_READ => (SYNC_VIDEO_ENCODE, ACCESS_VIDEO_ENCODE_READ),
        LAYOUT_VIDEO_ENCODE_WRITE => (SYNC_VIDEO_ENCODE, ACCESS_VIDEO_ENCODE_WRITE),
        LAYOUT_COMPUTE_QUEUE_GENERIC_READ => (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY, ACCESS_COMMON),
        LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => {
            (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW, ACCESS_UNORDERED_ACCESS)
        }
        LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING, ACCESS_SHADER_RESOURCE),
        // `DIRECT_QUEUE_COMMON` (18), `COMPUTE_QUEUE_COMMON` (24) — which permit UAV clears
        // while `D3D12Core.dll` rejects `SYNC_CLEAR_UNORDERED_ACCESS_VIEW` with `ACCESS_COMMON` —
        // `VIDEO_QUEUE_COMMON` (30), and any unrecognized layout fall back conservatively.
        LAYOUT_DIRECT_QUEUE_COMMON | LAYOUT_COMPUTE_QUEUE_COMMON => (SYNC_ALL, ACCESS_COMMON),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// Whether a legacy `D3D12_RESOURCE_STATES` mask for a buffer is strictly
/// read-only (non-zero, with zero write / COMMON / RTAS bits), so a transition
/// where both `before` and `after` are read-only requires no GPU barrier.
pub(crate) fn is_readonly_buffer_state(state: u32) -> bool {
    // VERTEX_AND_CONSTANT_BUFFER (0x1) | INDEX_BUFFER (0x2)
    // | NON_PIXEL_SHADER_RESOURCE (0x40) | PIXEL_SHADER_RESOURCE (0x80)
    // | INDIRECT_ARGUMENT (0x200) | COPY_SOURCE (0x800).
    // Excludes COMMON (0x0), UNORDERED_ACCESS (0x8), STREAM_OUT (0x100),
    // COPY_DEST (0x400), and RAYTRACING_ACCELERATION_STRUCTURE (0x40_0000).
    const BUFFER_READ_ONLY: u32 = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800;
    state != 0 && (state & !BUFFER_READ_ONLY) == 0
}

/// Derives exact D3D12 Enhanced Barrier `(sync_after, access_after)` for a
/// legacy `D3D12_RESOURCE_STATES` buffer transition target on an Enhanced
/// `D3D12_BUFFER_BARRIER`. Falls back conservatively to `(SYNC_ALL, BUFFER_ACCESS_MASK)`
/// for `COMMON` (`0`), RTAS, or unrecognized/mixed write+read masks.
#[cfg(test)]
pub(crate) fn buffer_state_sync_access(state: u32) -> (u32, u32) {
    match state {
        0 => (SYNC_ALL, BUFFER_ACCESS_MASK),
        0x8 => (SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW, ACCESS_UNORDERED_ACCESS),
        0x100 => (SYNC_VERTEX_SHADING, ACCESS_STREAM_OUTPUT),
        0x400 => (SYNC_COPY, ACCESS_COPY_DEST),
        s if is_readonly_buffer_state(s) => {
            let mut sync = 0u32;
            let mut access = 0u32;
            if s & 0x1 != 0 {
                sync |= SYNC_ALL_SHADING;
                access |= ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE;
            }
            if s & 0x2 != 0 {
                sync |= SYNC_INDEX_INPUT | SYNC_ALL_SHADING;
                access |= ACCESS_INDEX_BUFFER | ACCESS_SHADER_RESOURCE;
            }
            if s & 0xc0 == 0xc0 {
                sync |= SYNC_ALL_SHADING;
                access |= ACCESS_SHADER_RESOURCE;
            } else if s & 0x40 != 0 {
                sync |= SYNC_NON_PIXEL_SHADING;
                access |= ACCESS_SHADER_RESOURCE;
            } else if s & 0x80 != 0 {
                sync |= SYNC_PIXEL_SHADING;
                access |= ACCESS_SHADER_RESOURCE;
            }
            if s & 0x200 != 0 {
                // Widen indirect-argument reads for our compute clamp pass.
                sync |= SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING;
                access |= ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE;
            }
            if s & 0x800 != 0 {
                sync |= SYNC_COPY;
                access |= ACCESS_COPY_SOURCE;
            }
            if sync & SYNC_ALL_SHADING != 0 {
                sync &= !(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_NON_PIXEL_SHADING);
            }
            (sync, access)
        }
        _ => (SYNC_ALL, BUFFER_ACCESS_MASK),
    }
}

/// Whether `shadow.buffer` was created under the Enhanced Barriers model
/// (`Host::owned_title_buffer` via `CreateCommittedResource3`/`CreatePlacedResource2`),
/// as opposed to a legacy-created buffer (`Shadow::pieces`, `fed_copy`, `uploaded_copy`,
/// `mirrored`) that may have been implicitly promoted and must not be named directly in
/// an Enhanced `D3D12_BUFFER_BARRIER`.
pub(crate) fn is_enhanced_shadow(shadow: &crate::shadow::Shadow) -> bool {
    shadow.owned() && !shadow.pieces_buffer()
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
///
/// The entry barrier keeps its before-side conservative (`SYNC_ALL` /
/// `ACCESS_COMMON`, or `SYNC_NONE` / `ACCESS_NO_ACCESS` for `LAYOUT_UNDEFINED`)
/// so D3D12 Sequential Barriers containment holds behind preceding
/// `title_transition()` or widened title barriers that ended with `SYNC_ALL` in
/// the same `ExecuteCommandLists` scope. The exit barrier narrows its after-side
/// to [`layout_sync_access`]`(layout)`.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let ([to_sync, back_sync], [to_access, back_access], [to_layout, back_layout]) = around_fields(layout, access);
    [
        Texture { sync: to_sync, access: to_access, layout: to_layout, resource, sub, flags: 0 },
        Texture { sync: back_sync, access: back_access, layout: back_layout, resource, sub, flags: 0 },
    ]
}

fn around_fields(layout: u32, access: u32) -> ([[u32; 2]; 2], [[u32; 2]; 2], [[u32; 2]; 2]) {
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let (sync_back, held_back) = layout_sync_access(layout);
    let (sync_in, held_in) = if layout == LAYOUT_UNDEFINED {
        (SYNC_NONE, ACCESS_NO_ACCESS)
    } else {
        (SYNC_ALL, ACCESS_COMMON)
    };
    (
        [[sync_in, used], [used, sync_back]],
        [[held_in, access], [access, held_back]],
        [[layout, to], [to, layout]],
    )
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x40 | 0x80 | 0xc0 if !widen_srv_for_copy() => LAYOUT_SHADER_RESOURCE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// One `Barrier` call of a single global barrier into `list7`.
pub(crate) fn record_global_7(list7: &ID3D12GraphicsCommandList7, sync: [u32; 2], access: [u32; 2]) {
    let g = Global { sync, access };
    record(list7, std::slice::from_ref(&g), &[], &[]);
}

/// Per-buffer Enhanced Barriers Sequential Barriers containment tracker.
///
/// Tracks the last emitted `(SyncAfter, AccessAfter)` for each Enhanced
/// `ID3D12Resource` buffer pointer across command lists and `ExecuteCommandLists`
/// scopes. Whenever a subsequent narrow `D3D12_BUFFER_BARRIER` on the same
/// buffer has a `SyncBefore` or `AccessBefore` that does not contain the
/// previous barrier's `(SyncAfter, AccessAfter)` (for example, right after a
/// `close_copy` or `Buffer::resting` barrier left `SyncAfter == SYNC_ALL`, or
/// after an indirect-clamped barrier widened `SyncAfter`), only its before-side
/// is widened to contain the previous after-side while its after-side stays
/// narrow.
const BUFFER_CONTAINMENT_SHARDS: usize = 16;
const BUFFER_CONTAINMENT_CAP: usize = 4096;

struct BufferContainmentTracker {
    shards: [std::sync::Mutex<Option<std::collections::HashMap<usize, (u32, u32)>>>; BUFFER_CONTAINMENT_SHARDS],
}

impl BufferContainmentTracker {
    const fn new() -> Self {
        Self {
            shards: [const { std::sync::Mutex::new(None) }; BUFFER_CONTAINMENT_SHARDS],
        }
    }

    #[inline]
    fn shard_idx(raw: usize) -> usize {
        ((raw >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> (usize::BITS - 4)) & (BUFFER_CONTAINMENT_SHARDS - 1)
    }

    /// Widens `b`'s before-side `(sync[0], access[0])` ONLY when required to
    /// contain the previous emitted `(SyncAfter, AccessAfter)` on `b.resource`,
    /// preserving `b`'s narrow after-side `(sync[1], access[1])`, and records
    /// `(b.sync[1], b.access[1])` as the new active after-side.
    fn contain_and_update(&self, mut b: Buffer) -> Buffer {
        let raw = b.resource as usize;
        let mut guard = self.shards[Self::shard_idx(raw)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        if let Some(&(prev_sync, prev_access)) = map.get(&raw) {
            if !sync_covers(b.sync[0], prev_sync) || !access_covers(b.access[0], prev_access) {
                b.sync[0] = union_sync(b.sync[0], prev_sync);
                b.access[0] = union_buffer_access(b.access[0], prev_access);
                if b.access[0] == BUFFER_ACCESS_MASK {
                    b.sync[0] = SYNC_ALL;
                }
            }
        }
        if map.len() >= BUFFER_CONTAINMENT_CAP && !map.contains_key(&raw) {
            map.retain(|_, &mut (sync_after, _)| sync_after == SYNC_ALL);
            if map.len() >= BUFFER_CONTAINMENT_CAP {
                map.clear();
            }
        }
        map.insert(raw, (b.sync[1], b.access[1]));
        b
    }
}

static BUFFER_CONTAINMENT: BufferContainmentTracker = BufferContainmentTracker::new();

/// Applies [`BUFFER_CONTAINMENT`] across `barriers` without heap allocation
/// for slices up to 16 entries, invoking `f` with the contained slice.
#[inline]
fn with_contained_buffers<R>(barriers: &[Buffer], f: impl FnOnce(&[Buffer]) -> R) -> R {
    if barriers.is_empty() {
        return f(&[]);
    }
    const STACK: usize = 16;
    if barriers.len() <= STACK {
        let mut buf = [barriers[0]; STACK];
        for (dst, &src) in buf.iter_mut().zip(barriers.iter()) {
            *dst = BUFFER_CONTAINMENT.contain_and_update(src);
        }
        f(&buf[..barriers.len()])
    } else {
        let contained: Vec<Buffer> = barriers
            .iter()
            .map(|&src| BUFFER_CONTAINMENT.contain_and_update(src))
            .collect();
        f(&contained)
    }
}

/// One `Barrier` call of the buffer barriers `barriers` into `list7` (nothing
/// for none).
pub(crate) fn record_buffers_7(list7: &ID3D12GraphicsCommandList7, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    with_contained_buffers(barriers, |contained| {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: contained.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: contained.as_ptr().cast() },
        };
        // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout,
        // the slice outlives the call, and the buffers are held by the caller.
        unsafe { list7.Barrier(std::slice::from_ref(&group)) };
    });
}

/// One `Barrier` call of the buffer barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_buffers(list: &ID3D12GraphicsCommandList, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record_buffers_7(&list7, barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            // `SYNC_COPY` satisfies Sequential Barriers containment with the
            // immediately following `title_groups` barrier (whose `SyncBefore`
            // includes `SYNC_COPY` via `side(LAYOUT_UNORDERED_ACCESS, ..., true)`),
            // eliminating the redundant `SYNC_ALL` full-pipeline stall.
            sync: [SYNC_DEPTH_STENCIL, SYNC_COPY],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    /// Whether D3D12 Enhanced Barriers accepts this `(sync, access)` pair on a
    /// `D3D12_BUFFER_BARRIER` (valid buffer sync/access bits and each access
    /// bit covered by a compatible sync scope on the same side).
    fn buffer_takes(&self) -> bool {
        fn side_ok(sync: u32, access: u32) -> bool {
            if sync == SYNC_NONE || (sync & !BUFFER_SYNC_MASK) != 0 || (access & !BUFFER_ACCESS_MASK) != 0 {
                return false;
            }
            let s = if sync & SYNC_ALL != 0 { SYNC_ALL } else { sync };
            if access == ACCESS_COMMON {
                return s & SYNC_CLEAR_UNORDERED_ACCESS_VIEW == 0;
            }
            const SHADING: u32 = SYNC_ALL
                | SYNC_DRAW
                | SYNC_VERTEX_SHADING
                | SYNC_PIXEL_SHADING
                | SYNC_COMPUTE_SHADING
                | SYNC_RAYTRACING
                | SYNC_ALL_SHADING
                | SYNC_NON_PIXEL_SHADING;
            if access & ACCESS_VERTEX_BUFFER != 0
                && s & (SYNC_ALL | SYNC_DRAW | SYNC_VERTEX_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING) == 0
            {
                return false;
            }
            if access & ACCESS_INDEX_BUFFER != 0 && s & (SYNC_ALL | SYNC_DRAW | SYNC_INDEX_INPUT) == 0 {
                return false;
            }
            if access & (ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE) != 0 && s & SHADING == 0 {
                return false;
            }
            if access & ACCESS_UNORDERED_ACCESS != 0 && s & (SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW) == 0 {
                return false;
            }
            if access & ACCESS_STREAM_OUTPUT != 0
                && s & (SYNC_ALL | SYNC_DRAW | SYNC_VERTEX_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING) == 0
            {
                return false;
            }
            if access & ACCESS_INDIRECT_ARGUMENT != 0 && s & (SYNC_ALL | SYNC_DRAW | SYNC_EXECUTE_INDIRECT) == 0 {
                return false;
            }
            if access & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 && s & (SYNC_ALL | SYNC_COPY) == 0 {
                return false;
            }
            true
        }
        side_ok(self.sync[0], self.access[0]) && side_ok(self.sync[1], self.access[1])
    }

    /// Whether `self` enforces every synchronization and cache-visibility edge
    /// that `other` enforces when both appear in the same `Barrier` call (after
    /// [`Read::host_access`] has normalized access pairs).
    fn subsumes(self, other: Global) -> bool {
        let sync_covers = |a: u32, b: u32| (a & SYNC_ALL != 0) || (b & !a) == 0;
        let access_covers = |a: u32, b: u32| a == ACCESS_COMMON || (b != ACCESS_COMMON && (b & !a) == 0);
        sync_covers(self.sync[0], other.sync[0])
            && sync_covers(self.sync[1], other.sync[1])
            && access_covers(self.access[0], other.access[0])
            && access_covers(self.access[1], other.access[1])
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// Number of direct-mapped cache slots for [`Read::resolve_enhanced_buffer`].
const ENHANCED_BUF_CACHE_SLOTS: usize = 16;

#[inline]
fn enhanced_cache_slot(base: u64, len: u64) -> usize {
    (((base >> 6) ^ len).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 60) as usize
}

/// One direct-mapped TLS cache entry for [`Read::resolve_enhanced_buffer`].
/// Stores `Weak` references so parked worker threads never pin retired GPU
/// buffers or buffer objects.
#[derive(Default)]
struct EnhancedBufEntry {
    base: u64,
    len: u64,
    opened: u64,
    taken_now: [u64; 2],
    object: Option<std::sync::Weak<crate::bufobj::Object>>,
    shadow: Option<std::sync::Weak<crate::shadow::Shadow>>,
}

#[inline]
fn enhanced_cache_epoch_matches(
    entry_base: u64,
    entry_len: u64,
    entry_opened: u64,
    entry_taken_now: [u64; 2],
    base: u64,
    len: u64,
    opened: u64,
    taken_now: [u64; 2],
) -> bool {
    entry_base == base && entry_len == len && entry_opened == opened && entry_taken_now == taken_now
}

/// One texture entry passed to [`HostList::stated_many`]: pointer to the
/// borrowed `Arc<HostTexture>` (cloned only on first insertion into `named`),
/// raw `*const HostTexture`, subresource range, host layout after, and whether
/// the title writes it in that layout.
pub(crate) type StatedEntry = (
    *const std::sync::Arc<crate::resource::HostTexture>,
    *const crate::resource::HostTexture,
    [u32; 6],
    u32,
    bool,
);

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, normalized and subsumption-coalesced.
    pub(crate) kept: Vec<Global>,
    /// Unambiguous Enhanced-Barriers buffer entries narrowed to targeted
    /// `D3D12_BUFFER_BARRIER`s (`is_enhanced_shadow` only).
    buffers: Vec<Buffer>,
    /// Shadows referenced by `buffers`, retained on the `HostList`.
    buffer_copies: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]).
    textures: Vec<Texture>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated_many`), without per-entry `Arc` clones.
    stated: Vec<StatedEntry>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: pointer to the texture's borrowed
    /// `Arc<HostTexture>`, its twin, the entry's subresource range, and (for
    /// `TwinIn`) the entry barrier's exact `SyncAfter` scope so the post-`twin_in`
    /// closing barrier preserves D3D12 Sequential Barriers containment.
    twins: Vec<(
        bool,
        *const std::sync::Arc<crate::resource::HostTexture>,
        std::sync::Arc<crate::resource::Twin>,
        [u32; 6],
        u32,
    )>,
    /// Depth-texture twins that need a targeted legacy UAV barrier (e.g.
    /// UAV->UAV or UNDEFINED<->UAV transitions where `twin_in`/`twin_out`
    /// do not run), avoiding a global `[ACCESS_COMMON, ACCESS_COMMON]` flush.
    twin_uavs: Vec<std::sync::Arc<crate::resource::Twin>>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Persistent per-thread 16-entry direct-mapped cache for
    /// [`Read::resolve_enhanced_buffer`], validated against
    /// `(shadow::opened(), regions::taken_now(), bufobj::Object::in_class())`.
    /// Not cleared between calls to [`read`].
    enhanced_cache: [EnhancedBufEntry; ENHANCED_BUF_CACHE_SLOTS],
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.buffers.clear();
    read.buffer_copies.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.stated.clear();
    read.twins.clear();
    read.twin_uavs.clear();
    read.refused = 0;
    let widen_srv = widen_srv_for_copy();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep_normalized(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep_normalized(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take_buffer(r.resource, g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r, widen_srv);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep_normalized(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::ANY_ACCESS, u64::from(read.any_access));
        stats::add(stats::PASSED, (read.kept.len() + read.buffers.len()) as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    #[cfg(test)]
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    #[cfg(test)]
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Removes duplicate and strictly subsumed global barriers within a single
    /// `Barrier` call in place.
    ///
    /// Title `GROUP_BUFFER` batches commonly carry many per-buffer barriers with
    /// identical `(sync, access)` masks, all of which map to global barriers on
    /// the host. Coalescing them after [`Self::widen`] and [`Self::host_access`]
    /// sends only the minimal incomparable set to `ID3D12GraphicsCommandList7::Barrier`.
    #[cfg(test)]
    fn coalesce_globals(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        let mut write = 0usize;
        for read in 0..self.kept.len() {
            let g = self.kept[read];
            if self.kept[..write].iter().any(|prev| prev.subsumes(g)) {
                continue;
            }
            let mut keep = 0usize;
            for i in 0..write {
                if !g.subsumes(self.kept[i]) {
                    self.kept[keep] = self.kept[i];
                    keep += 1;
                }
            }
            self.kept[keep] = g;
            write = keep + 1;
        }
        self.kept.truncate(write);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord, widen_srv: bool) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side_ref(resource)).flatten() else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [mut before, mut after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered, widen_srv));
        let copy_arc_ptr = std::ptr::from_ref(copy);
        let copy_ptr = std::sync::Arc::as_ptr(copy);
        if let Some(twin) = twin {
            let action = classify_twin_barrier(r.layout[0], r.layout[1], r.sync);
            adjust_depth_twin_sides(
                action,
                is_uav_layout(r.layout[0]),
                is_uav_layout(r.layout[1]),
                &mut before,
                &mut after,
            );
            match action {
                TwinAction::None => {}
                TwinAction::TwinIn => {
                    // Depth+stencil twins have a separate `twin.plane` texture
                    // that `twin_in`'s `own_use(&twin.colour, ...)` does not
                    // synchronize; emit a targeted UAV barrier before use.
                    if twin.plane.is_some()
                        && !self.twin_uavs.iter().any(|t| std::sync::Arc::ptr_eq(t, twin))
                    {
                        self.twin_uavs.push(twin.clone());
                    }
                    self.twins.push((true, copy_arc_ptr, twin.clone(), r.sub, after.2));
                }
                TwinAction::TwinOut => {
                    self.twins.push((false, copy_arc_ptr, twin.clone(), r.sub, 0));
                }
                TwinAction::UavBarrier => {
                    if !self.twin_uavs.iter().any(|t| std::sync::Arc::ptr_eq(t, twin)) {
                        self.twin_uavs.push(twin.clone());
                    }
                }
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags: r.flags,
        });
        self.stated.push((copy_arc_ptr, copy_ptr, r.sub, after.0, written_layout(r.layout[1])));
    }

    /// Widens `g` for the indirect clamp's compute read, normalizes `SYNC_ALL`
    /// and global-barrier access compatibility, and inserts `g` into
    /// `self.kept` with immediate subsumption (keeping `self.kept` minimal in
    /// O(1) for the common 1–3 entry case).
    fn keep_normalized(&mut self, mut g: Global) {
        self.orders_indirect |= g.orders_indirect();
        let before = g;
        if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
            g.sync[1] |= SYNC_COMPUTE_SHADING;
        }
        if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
            g.access[1] |= ACCESS_SHADER_RESOURCE;
        }
        self.widened += u32::from(g != before);
        for s in &mut g.sync {
            if *s & SYNC_ALL != 0 {
                *s = SYNC_ALL;
            }
        }
        if !g.global_takes() {
            g.access = [ACCESS_COMMON, ACCESS_COMMON];
            self.any_access += 1;
        }
        if self.kept.first() == Some(&FULL) {
            return;
        }
        if g == FULL {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        if self.kept.iter().any(|prev| prev.subsumes(g)) {
            return;
        }
        self.kept.retain(|prev| !g.subsumes(*prev));
        self.kept.push(g);
    }

    /// Inserts a targeted narrow `D3D12_BUFFER_BARRIER` on an Enhanced `Shadow`
    /// resource, preserving the title's exact narrow `(g.sync, g.access)` while
    /// enforcing:
    /// - `g.sync` masked to [`BUFFER_SYNC_MASK`] (and `SYNC_ALL` collapsed),
    ///   with `SYNC_EXECUTE_INDIRECT |= SYNC_COMPUTE_SHADING` and
    ///   `ACCESS_INDIRECT_ARGUMENT |= ACCESS_SHADER_RESOURCE` for our compute
    ///   indirect-clamp pass, plus `ACCESS_SHADER_RESOURCE` on VB/CB reads for
    ///   LARP's internal SRV paths (`raw_at` / `root_srv`, zero extra sync bits).
    /// - **CRITICAL BLACKWELL DRIVER 610.74 INVARIANT**: never emit
    ///   `ACCESS_COMMON (0)` on a `D3D12_BUFFER_BARRIER` — whenever
    ///   `g.access[i] == ACCESS_COMMON (0)`, substitute [`BUFFER_ACCESS_MASK`]
    ///   (and widen `g.sync[i]` to [`SYNC_ALL`] so every bit in
    ///   `BUFFER_ACCESS_MASK` has a compatible D3D12 sync scope).
    /// - Sequential Barriers containment behind any earlier `SYNC_ALL` or
    ///   wider-after barrier on the same buffer is enforced at record time by
    ///   [`BUFFER_CONTAINMENT`], widening `SyncBefore` ONLY when needed.
    /// - Duplicate barriers on the same resource merge into one entry via
    ///   [`merge_buffer_barrier`].
    fn keep_buffer(&mut self, raw: *mut core::ffi::c_void, mut g: Global) {
        self.orders_indirect |= g.orders_indirect();
        let before = g;
        if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
            g.sync[1] |= SYNC_COMPUTE_SHADING;
        }
        if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
            g.access[1] |= ACCESS_SHADER_RESOURCE;
        }
        if g.access[1] & (ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER) != 0 {
            g.access[1] |= ACCESS_SHADER_RESOURCE;
        }
        for i in 0..2 {
            g.sync[i] &= BUFFER_SYNC_MASK;
            if g.access[i] == ACCESS_COMMON {
                g.access[i] = BUFFER_ACCESS_MASK;
                g.sync[i] = SYNC_ALL;
            } else {
                g.access[i] &= BUFFER_ACCESS_MASK;
            }
            if g.sync[i] & SYNC_ALL != 0 {
                g.sync[i] = SYNC_ALL;
            }
        }
        self.widened += u32::from(g != before);
        debug_assert!(
            g.access[0] != ACCESS_COMMON && g.access[1] != ACCESS_COMMON,
            "D3D12_BUFFER_BARRIER must use explicit non-zero access bits"
        );
        merge_buffer_barrier(
            &mut self.buffers,
            Buffer {
                sync: g.sync,
                access: g.access,
                resource: raw,
                offset: 0,
                size: u64::MAX,
            },
        );
    }

    /// Test helper: pushes a raw global entry before running `host_access()`.
    #[cfg(test)]
    fn take(&mut self, g: Global) {
        if !g.known() {
            self.orders_indirect |= FULL.orders_indirect();
            self.kept.push(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.orders_indirect |= g.orders_indirect();
            self.kept.push(g);
        }
    }

    /// One buffer entry of a `GROUP_BUFFER` group: emits a targeted
    /// `D3D12_BUFFER_BARRIER` when `g` is buffer-valid and `resource` resolves
    /// unambiguously to a single Enhanced-Barriers host shadow
    /// (`is_enhanced_shadow`), otherwise falls back to a normalized global
    /// barrier.
    /// Resolves a title `ID3D12Resource` buffer object to a single unambiguous
    /// Enhanced-Barriers host shadow (`is_enhanced_shadow(&shadow)`), returning
    /// `None` on any legacy buffer (`heapfeed`, `pieces`, mirrored/legacy shadows)
    /// or ambiguity so callers safely fall back to a `Global` barrier.
    fn resolve_enhanced_buffer(&mut self, resource: usize) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        if resource == 0 {
            return None;
        }
        let (data, len) = crate::resource::buffer_bytes(resource as crate::object::This)?;
        if len == 0 {
            return None;
        }
        let base = data as u64;
        // Fast-reject fed-heap buffers in 2 atomic loads without touching the cache.
        if crate::heapfeed::in_fed_heap(base as usize) {
            return None;
        }
        let opened = crate::shadow::opened();
        let taken_now = crate::regions::taken_now();
        let idx = enhanced_cache_slot(base, len);
        {
            let slot = &mut self.enhanced_cache[idx];
            if enhanced_cache_epoch_matches(slot.base, slot.len, slot.opened, slot.taken_now, base, len, opened, taken_now)
                && let Some(ref weak_shadow) = slot.shadow
            {
                let obj_ok = match &slot.object {
                    Some(w) => w.upgrade().is_some_and(|o| o.in_class()),
                    None => true,
                };
                if obj_ok && let Some(shadow) = weak_shadow.upgrade() {
                    return Some(shadow);
                }
                slot.shadow = None;
                slot.object = None;
            }
        }
        if !(crate::regions::in_taken(base as usize, len as usize)
            || crate::bufobj::in_one(base as usize, len as usize))
        {
            return None;
        }
        let hit = crate::shadow::find_span(base, len)?;
        if !is_enhanced_shadow(&hit.shadow) || hit.shadow.left(base) < len {
            return None;
        }
        if let Some((span_opened, _, _, _, object)) = hit.span {
            let now_taken = crate::regions::taken_now();
            if crate::shadow::opened() == span_opened {
                let slot = &mut self.enhanced_cache[idx];
                slot.base = base;
                slot.len = len;
                slot.opened = span_opened;
                slot.taken_now = now_taken;
                slot.object = object.as_ref().map(std::sync::Arc::downgrade);
                slot.shadow = Some(std::sync::Arc::downgrade(&hit.shadow));
            }
        }
        Some(hit.shadow)
    }

    fn take_buffer(&mut self, resource: usize, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep_normalized(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else if g.buffer_takes()
            && let Some(shadow) = self.resolve_enhanced_buffer(resource)
        {
            let raw = shadow.buffer.as_raw();
            if !self.buffer_copies.iter().any(|s| std::sync::Arc::ptr_eq(s, &shadow)) {
                self.buffer_copies.push(shadow);
            }
            self.keep_buffer(raw, g);
        } else {
            self.keep_normalized(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Maps a raw COM resource pointer to a 2-bit mask inside a 64-bit bloom
/// filter (zero false negatives; O(1) rejection on disjoint resources).
#[inline]
fn resource_bloom_bits(ptr: *mut core::ffi::c_void) -> u64 {
    let h = (ptr as usize as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (1u64 << ((h >> 58) & 63)) | (1u64 << ((h >> 52) & 63))
}

/// A single D3D12 `Barrier()` call's merged global, buffer, and texture barriers.
#[derive(Default)]
pub(crate) struct BarrierBatch {
    pub(crate) globals: Vec<Global>,
    pub(crate) buffers: Vec<Buffer>,
    pub(crate) textures: Vec<Texture>,
    buf_bloom: u64,
    tex_bloom: u64,
}

/// Ordered sequence of Enhanced Barrier batches accumulated on an unopened
/// `HostList` or across consecutive barrier-only title lists on `larp-emit`.
///
/// Adjacent batches with zero intervening GPU commands are merged:
/// - `Global` barriers collapse via subsumption (`Global::subsumes`).
/// - `Buffer` barriers on the same host resource union their sync/access masks.
/// - `Texture` barriers on the same `(resource, subresource)` with matching
///   intermediate layout (`A -> B` then `B -> C`, zero flags) peephole-fold in
///   place to `A -> C`; non-foldable conflicts on the same texture start a new
///   [`BarrierBatch`] inside the same shared command list so exact order is
///   always preserved.
#[derive(Default)]
pub(crate) struct CoalescedBarriers {
    pub(crate) batches: Vec<BarrierBatch>,
}

// SAFETY: `Global`, `Buffer`, and `Texture` are plain POD structs; the raw
// `ID3D12Resource` pointers inside `Buffer` and `Texture` are kept alive by
// the owning `HostList` (`named` / `deferred.kept`) inside `Flight.lists` for
// the entire GPU execution.
unsafe impl Send for CoalescedBarriers {}

#[inline]
fn union_sync(a: u32, b: u32) -> u32 {
    let u = a | b;
    if u & SYNC_ALL != 0 { SYNC_ALL } else { u }
}

#[inline]
fn union_buffer_access(a: u32, b: u32) -> u32 {
    let a = if a == ACCESS_COMMON { BUFFER_ACCESS_MASK } else { a };
    let b = if b == ACCESS_COMMON { BUFFER_ACCESS_MASK } else { b };
    a | b
}

#[inline]
fn sync_covers(superset: u32, subset: u32) -> bool {
    subset == SYNC_NONE || superset == SYNC_ALL || (superset & subset) == subset
}

#[inline]
fn access_covers(superset: u32, subset: u32) -> bool {
    if subset == ACCESS_NO_ACCESS {
        true
    } else if superset == ACCESS_NO_ACCESS {
        false
    } else if superset == ACCESS_COMMON {
        true
    } else if subset == ACCESS_COMMON {
        false
    } else {
        (superset & subset) == subset
    }
}

#[inline]
fn is_readonly_or_no_access(access: u32) -> bool {
    const READ_ONLY: u32 = ACCESS_VERTEX_BUFFER
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_INDEX_BUFFER
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_SHADER_RESOURCE
        | ACCESS_INDIRECT_ARGUMENT
        | ACCESS_COPY_SOURCE
        | ACCESS_RESOLVE_SOURCE
        | ACCESS_SHADING_RATE_SOURCE
        | ACCESS_VIDEO_DECODE_READ
        | ACCESS_VIDEO_PROCESS_READ
        | ACCESS_VIDEO_ENCODE_READ;
    access == ACCESS_NO_ACCESS || (access != ACCESS_COMMON && (access & !READ_ONLY) == 0)
}

/// Whether two `D3D12_BARRIER_SUBRESOURCE_RANGE` descriptors (`[first_mip,
/// num_mips, first_slice, num_slices, first_plane, num_planes]`) overlap.
///
/// - `WHOLE` (`num_mips == 0 && first_mip == u32::MAX`) overlaps everything.
/// - Two single-subresource indices (`num_mips == 0`) overlap iff equal.
/// - Two 3D subresource ranges (`num_mips > 0`) overlap iff all three axes
///   (mip, array slice, plane) overlap (zero counts treated conservatively as
///   overlapping).
/// - A single flat subresource index vs a 3D range cannot be decoded without
///   the texture's shape, so it conservatively returns `true`.
#[inline]
fn subresources_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    let a_whole = a[1] == 0 && a[0] == ALL_SUBRESOURCES;
    let b_whole = b[1] == 0 && b[0] == ALL_SUBRESOURCES;
    if a_whole || b_whole {
        return true;
    }
    if a[1] == 0 && b[1] == 0 {
        return a[0] == b[0];
    }
    if a[1] == 0 || b[1] == 0 {
        return true;
    }
    let axis_overlaps = |s0: u32, n0: u32, s1: u32, n1: u32| -> bool {
        if n0 == 0 || n1 == 0 {
            return true;
        }
        let e0 = u64::from(s0) + u64::from(n0);
        let e1 = u64::from(s1) + u64::from(n1);
        u64::from(s0) < e1 && u64::from(s1) < e0
    };
    axis_overlaps(a[0], a[1], b[0], b[1])
        && axis_overlaps(a[2], a[3], b[2], b[3])
        && axis_overlaps(a[4], a[5], b[4], b[5])
}

/// Whether two consecutive texture barriers with zero intervening GPU commands
/// can peephole-fold (`A -> B` + `B -> C` => `A -> C`) without dropping any
/// `sync[0]` / `access[0]` wait or intermediate write visibility.
#[inline]
fn can_peephole_fold_texture(first: &Texture, second: &Texture) -> bool {
    first.resource == second.resource
        && first.sub == second.sub
        && first.layout[1] == second.layout[0]
        && first.flags == 0
        && second.flags == 0
        && !(first.layout[0] == LAYOUT_UNDEFINED && second.layout[1] == LAYOUT_UNDEFINED)
        && is_readonly_or_no_access(first.access[1])
        && !written_layout(first.layout[1])
        && sync_covers(first.sync[0], second.sync[0])
        && access_covers(first.access[0], second.access[0])
}

/// Appends `b` to `buffers`, merging into any existing entry targeting the same
/// `ID3D12Resource` via sync/access union (widening sync to `SYNC_ALL` whenever
/// the access union reaches `BUFFER_ACCESS_MASK`) so one `Barrier()` call never
/// emits duplicate buffer barriers on the same resource or collapses explicit
/// buffer access bits to `ACCESS_COMMON` (0).
fn merge_buffer_barrier(buffers: &mut Vec<Buffer>, b: Buffer) {
    if let Some(existing) = buffers.iter_mut().find(|prev| prev.resource == b.resource) {
        let mut sync0 = union_sync(existing.sync[0], b.sync[0]);
        let mut sync1 = union_sync(existing.sync[1], b.sync[1]);
        let acc0 = union_buffer_access(existing.access[0], b.access[0]);
        let acc1 = union_buffer_access(existing.access[1], b.access[1]);
        if acc0 == BUFFER_ACCESS_MASK {
            sync0 = SYNC_ALL;
        }
        if acc1 == BUFFER_ACCESS_MASK {
            sync1 = SYNC_ALL;
        }
        existing.sync = [sync0, sync1];
        existing.access = [acc0, acc1];
    } else {
        buffers.push(b);
    }
}

impl BarrierBatch {
    fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.buffers.is_empty() && self.textures.is_empty()
    }

    fn push_global(&mut self, g: Global) {
        if self.globals.first() == Some(&FULL) {
            return;
        }
        if g == FULL {
            self.globals.clear();
            self.globals.push(FULL);
            return;
        }
        if self.globals.iter().any(|prev| prev.subsumes(g)) {
            return;
        }
        self.globals.retain(|prev| !g.subsumes(*prev));
        self.globals.push(g);
    }

    fn push_buffer(&mut self, b: Buffer) {
        let mask = resource_bloom_bits(b.resource);
        if (self.buf_bloom & mask) == mask {
            merge_buffer_barrier(&mut self.buffers, b);
        } else {
            self.buf_bloom |= mask;
            self.buffers.push(b);
        }
    }
}

impl CoalescedBarriers {
    pub(crate) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.batches.clear();
    }

    pub(crate) fn single_full() -> Self {
        Self {
            batches: vec![BarrierBatch {
                globals: vec![FULL],
                ..BarrierBatch::default()
            }],
        }
    }

    /// Appends one barrier call's `(globals, buffers, textures)` into `self`,
    /// folding into the active batch where legal, batching disjoint subresource
    /// transitions of the same texture in one `Barrier()` call, and splitting
    /// BEFORE merging globals/buffers whenever any overlapping texture
    /// subresource conflicts with the active batch.
    pub(crate) fn push_group(&mut self, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
        if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
            return;
        }
        let needs_split = self.batches.last().is_some_and(|cur| {
            cur.tex_bloom != 0
                && textures.iter().enumerate().any(|(i, t)| {
                    let mask = resource_bloom_bits(t.resource);
                    (cur.tex_bloom & mask) == mask
                        && cur.textures.iter().any(|prev| {
                            prev.resource == t.resource
                                && subresources_overlap(prev.sub, t.sub)
                                && (!can_peephole_fold_texture(prev, t)
                                    || textures[..i].iter().any(|earlier| {
                                        earlier.resource == t.resource
                                            && subresources_overlap(earlier.sub, t.sub)
                                    }))
                        })
                })
        });
        if self.batches.is_empty() || needs_split {
            self.batches.push(BarrierBatch::default());
        }
        {
            let cur = self.batches.last_mut().unwrap();
            for &g in globals {
                cur.push_global(g);
            }
            for &b in buffers {
                cur.push_buffer(b);
            }
        }
        for &t in textures {
            let mask = resource_bloom_bits(t.resource);
            let cur = self.batches.last_mut().unwrap();
            if (cur.tex_bloom & mask) == mask {
                let mut fold_idx = None;
                let mut conflict = false;
                for (idx, prev) in cur.textures.iter().enumerate() {
                    if prev.resource == t.resource && subresources_overlap(prev.sub, t.sub) {
                        if fold_idx.is_none() && can_peephole_fold_texture(prev, &t) {
                            fold_idx = Some(idx);
                        } else {
                            conflict = true;
                            break;
                        }
                    }
                }
                if conflict {
                    let mut next = BarrierBatch::default();
                    next.tex_bloom = mask;
                    next.textures.push(t);
                    self.batches.push(next);
                    continue;
                }
                if let Some(idx) = fold_idx {
                    let existing = &mut cur.textures[idx];
                    existing.sync[1] = t.sync[1];
                    existing.access[1] = t.access[1];
                    existing.layout[1] = t.layout[1];
                    continue;
                }
            }
            cur.tex_bloom |= mask;
            cur.textures.push(t);
        }
    }

    /// Merges another `CoalescedBarriers` into `self` in exact order.
    pub(crate) fn extend_from(&mut self, other: CoalescedBarriers) {
        for batch in other.batches {
            if !batch.is_empty() {
                self.push_group(&batch.globals, &batch.buffers, &batch.textures);
            }
        }
    }

    /// Records every batch in `self` onto an open `ID3D12GraphicsCommandList7`.
    pub(crate) fn record_into(&self, list7: &ID3D12GraphicsCommandList7) {
        for batch in &self.batches {
            record(list7, &batch.globals, &batch.buffers, &batch.textures);
        }
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    list.ensure_open();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    record(&list.list7, &[wait.global()], &[], &[]);
}

/// Records the wait `wait` of the layer's own into `list` as targeted
/// `D3D12_BUFFER_BARRIER`s on the known `buffers` instead of a global barrier.
pub(crate) fn wait_buffers(list: &HostList, wait: Wait, buffers: &[Buffer]) {
    if buffers.is_empty() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = wait;
    list.ensure_open();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let first = Global { sync: buffers[0].sync, access: buffers[0].access };
        let count = buffers.len();
        let line = || format!("wait (ours, {}): {count} buffer barrier(s) {}", wait.name(), first.text());
        if wait == Wait::Dump {
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    record_buffers_7(&list.list7, buffers);
}

/// One `Barrier` call of the global barriers `globals`, buffer barriers
/// `buffers`, and texture barriers `textures` (not all empty), one group of
/// each non-empty kind.
pub(crate) fn record(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
        return;
    }
    with_contained_buffers(buffers, |contained| {
        let mut groups = [
            D3D12_BARRIER_GROUP::default(),
            D3D12_BARRIER_GROUP::default(),
            D3D12_BARRIER_GROUP::default(),
        ];
        let mut count = 0;
        if !globals.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: globals.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
            };
            count += 1;
        }
        if !contained.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: contained.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: contained.as_ptr().cast() },
            };
            count += 1;
        }
        if !textures.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: textures.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
            };
            count += 1;
        }
        // SAFETY: an open list; `Global`, `Buffer`, and `Texture` match their
        // D3D12 enhanced barrier layouts, the barriers outlive the call, and the
        // resources they borrow are held by the caller.
        unsafe { list7.Barrier(&groups[..count]) };
    });
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries (as targeted enhanced buffer barriers
/// for unambiguous enhanced shadows, otherwise global barriers) and its
/// texture entries as texture barriers (nothing when no entry is left), with
/// the copies of depth textures' twins ahead of and behind it ([`Read::twins`]).
/// The list is told what the entries say of each texture
/// (`HostList::stated_many`). Whether an entry orders execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global, {} buffer and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.buffers.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        if !read.stated.is_empty() {
            list.stated_many(&read.stated);
            record_list_multi_layouts(list.id(), &read.stated);
        }
        if !read.buffer_copies.is_empty() {
            list.keep_shadows(&read.buffer_copies);
        }
        let has_twins = !read.twins.is_empty() || !read.twin_uavs.is_empty();
        if !has_twins && list.can_defer_barriers() {
            if !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty()) {
                if !read.kept.is_empty() || !read.buffers.is_empty() {
                    list.noted_barrier();
                }
                #[cfg(feature = "diagnostics")]
                crate::passes::by(stats::SITE_TITLE);
                list.push_pending_barriers(&read.kept, &read.buffers, &read.textures);
                #[cfg(feature = "diagnostics")]
                recorded(list, stats::SITE_TITLE);
            }
        } else {
            if has_twins || !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty()) {
                list.ensure_open();
            }
            for &(_, copy_arc_ptr, ref twin, sub, _) in read.twins.iter().filter(|t| !t.0) {
                // SAFETY: `copy_arc_ptr` points to the live `Arc<HostTexture>` inside
                // the title resource for the duration of this call.
                list.twin_out(unsafe { &*copy_arc_ptr }, twin, sub);
            }
            if !read.twin_uavs.is_empty() {
                let mut stack = [const {
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }
                }; 16];
                let mut n = 0usize;
                let mut spilled: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                let mut push = |b: D3D12_RESOURCE_BARRIER| {
                    if spilled.is_empty() && n < stack.len() {
                        stack[n] = b;
                        n += 1;
                    } else {
                        if spilled.is_empty() {
                            spilled.reserve(n + 2);
                            spilled.extend_from_slice(&stack[..n]);
                        }
                        spilled.push(b);
                    }
                };
                for twin in &read.twin_uavs {
                    list.holds_twin(twin);
                    push(uav_barrier_for(&twin.colour.texture));
                    if let Some(plane) = &twin.plane {
                        push(uav_barrier_for(&plane.texture));
                    }
                }
                let uavs = if spilled.is_empty() { &stack[..n] } else { spilled.as_slice() };
                list.noted_barrier();
                // SAFETY: an open list; twins are held on `list` above and rest in legacy UAV state.
                unsafe { list.list.ResourceBarrier(uavs) };
            }
            if !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty()) {
                if !read.kept.is_empty() || !read.buffers.is_empty() {
                    list.noted_barrier();
                }
                #[cfg(feature = "diagnostics")]
                crate::passes::by(stats::SITE_TITLE);
                record(&list.list7, &read.kept, &read.buffers, &read.textures);
                #[cfg(feature = "diagnostics")]
                recorded(list, stats::SITE_TITLE);
            }
            for &(_, copy_arc_ptr, ref twin, sub, entry_sync_after) in read.twins.iter().filter(|t| t.0) {
                // SAFETY: `copy_arc_ptr` points to the live `Arc<HostTexture>` inside
                // the title resource for the duration of this call.
                let depth = unsafe { &*copy_arc_ptr };
                let _ = list.twin_in(depth, twin, sub);
                // Close `depth.texture`'s `SYNC_COPY` read from `twin_in` while
                // preserving `entry_sync_after` on `SyncBefore` (Sequential
                // Barriers containment with the entry barrier) and stepping
                // `SyncAfter` down to `SYNC_COPY` (contained by every exit
                // `TwinOut` / `UavBarrier`).
                let close = depth_twin_in_close(depth.texture.as_raw(), sub, entry_sync_after);
                record(&list.list7, &[], &[], &[close]);
            }
        }
        // (The list holds the textures and buffers from here.)
        read.buffers.clear();
        read.buffer_copies.clear();
        read.textures.clear();
        read.stated.clear();
        read.twins.clear();
        read.twin_uavs.clear();
        read.orders_indirect
    })
}

/// What twin synchronization a depth-texture barrier needs.
///
/// Only transitions touching `LAYOUT_UNORDERED_ACCESS` involve the colour twin;
/// `twin_in` and `twin_out` already transition `twin.colour` via `own_use`,
/// while UAV<->UAV (and UNDEFINED<->UAV) transitions use a targeted legacy
/// `uav_barrier_for` instead of a global `[ACCESS_COMMON, ACCESS_COMMON]` flush.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TwinAction {
    None,
    TwinIn,
    TwinOut,
    UavBarrier,
}

fn classify_twin_barrier(from: u32, to: u32, _sync: [u32; 2]) -> TwinAction {
    let from_uav = is_uav_layout(from);
    let to_uav = is_uav_layout(to);
    if to_uav && !from_uav && from != LAYOUT_UNDEFINED {
        TwinAction::TwinIn
    } else if from_uav && !to_uav && to != LAYOUT_UNDEFINED {
        TwinAction::TwinOut
    } else if from_uav || to_uav {
        // Any remaining transition touching UAV (UAV->UAV, UNDEFINED->UAV,
        // UAV->UNDEFINED, including DIRECT/COMPUTE queue variants and even when
        // title sync carries `SYNC_NONE`) emits a targeted legacy UAV barrier on
        // the persistent colour/plane twin so compute writes cannot race.
        TwinAction::UavBarrier
    } else {
        TwinAction::None
    }
}

/// Whether legacy texture state `state` is strictly read-only (non-zero, no
/// write bits), so a `before == after` transition is a no-op.
fn is_readonly_texture_state(state: u32) -> bool {
    // DEPTH_READ (0x20) | NON_PIXEL_SHADER_RESOURCE (0x40) | PIXEL_SHADER_RESOURCE (0x80)
    // | COPY_SOURCE (0x800) | RESOLVE_SOURCE (0x2000) | SHADING_RATE_SOURCE (0x100_0000)
    const READ_ONLY: u32 = 0x20 | 0x40 | 0x80 | 0x800 | 0x2000 | 0x100_0000;
    let masked = crate::host::texture_state(state);
    masked != 0 && (masked & !READ_ONLY) == 0
}

/// Batches legacy texture transitions `(resource, subresource, before, after)`
/// into a single `title_groups` / `Barrier()` call, skipping pure read-only
/// `before == after` no-ops and narrowing `SyncAfter`/`AccessAfter` to
/// [`layout_sync_access`] of the target layout (`SyncBefore` remains `SYNC_ALL`
/// for D3D12 Sequential Barriers containment).
pub(crate) fn title_transitions(list: &HostList, entries: &[(usize, u32, u32, u32)]) {
    let mut records: Vec<TextureRecord> = Vec::with_capacity(entries.len().min(MOST_RECORDS as usize));
    let flush = |records: &mut Vec<TextureRecord>| {
        if records.is_empty() {
            return;
        }
        let group = Group {
            kind: GROUP_TEXTURE,
            count: records.len() as u32,
            records: records.as_ptr().cast(),
        };
        title_groups(list, 1, std::ptr::from_ref(&group).cast());
        records.clear();
    };
    for &(resource, subresource, before, after) in entries {
        if before == after && is_readonly_texture_state(before) {
            continue;
        }
        // Flush before appending a second transition on the same resource so
        // dependent transitions (including depth-twin `twin_in`/`twin_out`
        // pairs) execute in exact title order.
        if records.len() >= MOST_RECORDS as usize || records.iter().any(|r| r.resource == resource) {
            flush(&mut records);
        }
        let before_layout = state_layout(before);
        let after_layout = state_layout(after);
        let (sync_after, access_after) = layout_sync_access(after_layout);
        records.push(TextureRecord {
            sync: [SYNC_ALL, sync_after],
            access: [ACCESS_COMMON, access_after],
            layout: [before_layout, after_layout],
            resource,
            sub: [subresource, 0, 0, 0, 0, 0],
            flags: 0,
            _pad: 0,
        });
    }
    flush(&mut records);
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, recorded as a title entry is ([`title_groups`]). A
/// title texture is driven by enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    title_transitions(list, &[(resource, subresource, before, after)]);
}

/// Auto-exposure compute shader hashes requiring explicit host barriers before
/// dispatch (upstream #1156, unconditional on all adapters).
const EXPOSURE_SUMS: &str = "214cae4f6e1ef745";
const EXPOSURE_METERS: &str = "e622b718b6d9b057";
const EXPOSURE_FLUSH: Global = Global {
    sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
    access: [ACCESS_COMMON, ACCESS_COMMON],
};

fn exposure_barriers_for(hash: &str) -> &'static [Global] {
    match hash {
        EXPOSURE_SUMS | EXPOSURE_METERS => &[EXPOSURE_FLUSH],
        _ => &[],
    }
}

/// Emits unconditional auto-exposure barriers before dispatching the known
/// histogram/metering compute shaders (`EXPOSURE_SUMS` / `EXPOSURE_METERS`).
pub(crate) fn exposure_wait(list: &HostList, hash: &str) {
    let barriers = exposure_barriers_for(hash);
    if barriers.is_empty() {
        return;
    }
    list.ensure_open();
    list.noted_barrier();
    record(&list.list7, barriers, &[], &[]);
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    if list.can_defer_barriers() {
        list.push_pending_barriers(&[FULL], &[], &[]);
    } else {
        list.ensure_open();
        record(&list.list7, &[FULL], &[], &[]);
    }
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => if widen_srv_for_copy() { SHADER | 0x800 } else { SHADER },
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(test)]
mod coalesce_tests {
    use super::{
        ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT,
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, FULL, Global, Read, SYNC_ALL,
        SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_EXECUTE_INDIRECT,
    };

    #[test]
    fn duplicate_global_barriers_collapse_to_one() {
        let g = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![g; 32], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![g]);
    }

    #[test]
    fn full_barrier_subsumes_all_others() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![narrow, FULL, narrow], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![FULL]);
    }

    #[test]
    fn broader_barrier_subsumes_narrower_in_either_order() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let broad = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };

        let mut forward = Read { kept: vec![broad, narrow], ..Default::default() };
        forward.coalesce_globals();
        assert_eq!(forward.kept, vec![broad]);

        let mut reverse = Read { kept: vec![narrow, broad], ..Default::default() };
        reverse.coalesce_globals();
        assert_eq!(reverse.kept, vec![broad]);
    }

    #[test]
    fn incomparable_barriers_are_both_preserved() {
        let a = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![a, b, a, b], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![a, b]);
    }

    #[test]
    fn specific_access_never_subsumes_access_common_and_widen_coalesces() {
        let specific = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let common = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        assert!(!specific.subsumes(common));
        assert!(common.subsumes(specific));

        // After widen(), an execute-indirect barrier and an already-widened one match and merge.
        let raw_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let pre_widened = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![raw_indirect, pre_widened], ..Default::default() };
        read.widen();
        read.host_access();
        read.coalesce_globals();
        assert_eq!(read.kept, vec![pre_widened]);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            for widen_srv in [false, true] {
                let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered, widen_srv);
                assert_ne!(actual_access, ACCESS_NO_ACCESS);
                assert_eq!(sync, SYNC_ALL);
            }
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false, true),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false, false),
            (LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
            true,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn shader_resource_keeps_compressed_layout_unless_copy_widening_needed() {
        // When FG is off and relaxed format casting is active (`widen_srv = false`),
        // `LAYOUT_SHADER_RESOURCE` stays `LAYOUT_SHADER_RESOURCE` with the title's exact
        // access and sync (no `LAYOUT_GENERIC_READ`, `ACCESS_COPY_SOURCE`, or `SYNC_COPY`).
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, false),
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING),
        );
        assert_eq!(
            side(LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false, false),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING),
        );
        // When FG is active or relaxed format casting is absent (`widen_srv = true`),
        // widen to `LAYOUT_GENERIC_READ` + `ACCESS_COPY_SOURCE` + `SYNC_COPY`.
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, true),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY),
        );
        // Depth-unordered `LAYOUT_UNORDERED_ACCESS` with `SYNC_CLEAR_UNORDERED_ACCESS_VIEW`
        // widens to `SYNC_ALL` because `D3D12Core.dll` rejects `CLEAR_UAV` + `ACCESS_COMMON`.
        assert_eq!(
            side(
                LAYOUT_UNORDERED_ACCESS,
                ACCESS_UNORDERED_ACCESS,
                SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                true,
                false,
            ),
            (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        );
    }

    #[test]
    fn depth_twin_barrier_classification_skips_non_uav_and_targets_uav_only() {
        // Neither side touches UAV -> no twin action and no global barrier.
        assert_eq!(
            classify_twin_barrier(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, [SYNC_DEPTH_STENCIL, SYNC_PIXEL_SHADING]),
            TwinAction::None,
        );
        assert_eq!(
            classify_twin_barrier(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE, [SYNC_PIXEL_SHADING, SYNC_DEPTH_STENCIL]),
            TwinAction::None,
        );
        // Entering / leaving UAV (generic, DIRECT_QUEUE, COMPUTE_QUEUE) from/to a defined non-UAV layout.
        for uav in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
            LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        ] {
            assert_eq!(
                classify_twin_barrier(LAYOUT_DEPTH_STENCIL_WRITE, uav, [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING]),
                TwinAction::TwinIn,
            );
            assert_eq!(
                classify_twin_barrier(uav, LAYOUT_SHADER_RESOURCE, [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING]),
                TwinAction::TwinOut,
            );
            // Any UAV<->UAV, UNDEFINED->UAV, or UAV->UNDEFINED (even with SYNC_NONE) emits UavBarrier.
            assert_eq!(
                classify_twin_barrier(uav, uav, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
                TwinAction::UavBarrier,
            );
            assert_eq!(
                classify_twin_barrier(uav, uav, [SYNC_NONE, SYNC_COMPUTE_SHADING]),
                TwinAction::UavBarrier,
            );
            assert_eq!(
                classify_twin_barrier(LAYOUT_UNDEFINED, uav, [SYNC_ALL, SYNC_COMPUTE_SHADING]),
                TwinAction::UavBarrier,
            );
            assert_eq!(
                classify_twin_barrier(LAYOUT_UNDEFINED, uav, [SYNC_NONE, SYNC_COMPUTE_SHADING]),
                TwinAction::UavBarrier,
            );
            assert_eq!(
                classify_twin_barrier(uav, LAYOUT_UNDEFINED, [SYNC_COMPUTE_SHADING, SYNC_NONE]),
                TwinAction::UavBarrier,
            );
            // `side()` maps all three UAV variants of a depth-unordered texture to LAYOUT_COMMON.
            assert_eq!(
                side(uav, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true),
                (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING | SYNC_COPY),
            );
        }
        // `ensure_copy_scope` guarantees SYNC_COPY + non-NO_ACCESS without illegal CLEAR_UAV + COMMON.
        let mut none_side = (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE);
        ensure_copy_scope(&mut none_side);
        assert_eq!(none_side, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COPY));

        let mut compute_no_acc = (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_COMPUTE_SHADING);
        ensure_copy_scope(&mut compute_no_acc);
        assert_eq!(compute_no_acc, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING | SYNC_COPY));

        let mut clear_no_acc = (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
        ensure_copy_scope(&mut clear_no_acc);
        assert_eq!(clear_no_acc, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL));
    }

    #[test]
    fn widen_srv_for_copy_preserves_narrow_shader_resource_and_copy_brackets() {
        assert!(!widen_srv_for_copy());
        assert_eq!(made_in(LAYOUT_SHADER_RESOURCE, false), LAYOUT_SHADER_RESOURCE);
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING),
        );
        assert_eq!(
            side(LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING),
        );
        // Dedicated COPY_SOURCE skips bracketing; multi-access COMMON / GENERIC_READ use zero-transition
        // same-layout sync/access brackets; LAYOUT_SHADER_RESOURCE uses full `around` into COPY_SOURCE.
        assert!(holds(LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE));
        assert!(!holds(LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
        assert!(!holds(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(same_layout_holds_copy(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(same_layout_holds_copy(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(same_layout_holds_copy(LAYOUT_COMMON, ACCESS_COPY_SOURCE));
        assert!(!same_layout_holds_copy(LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));

        let ([to_s, back_s], [to_a, back_a], [to_l, back_l]) =
            same_layout_around_fields(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE);
        assert_eq!(to_l, [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ]);
        assert_eq!(back_l, [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ]);
        assert_eq!(to_s, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(to_a, [ACCESS_COMMON, ACCESS_COPY_SOURCE]);
        assert_eq!(back_s, [SYNC_COPY, SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE]);
        assert_eq!(back_a, [ACCESS_COPY_SOURCE, ACCESS_COMMON]);

        // Multi-subresource in-list layout replay tracks per-mip/per-slice transitions accurately.
        let mut all = LAYOUT_COMMON;
        let mut each = Vec::new();
        apply_subresource_layout([3, 2, 1], &mut all, &mut each, [1, 1, 0, 2, 0, 1], LAYOUT_SHADER_RESOURCE);
        assert_eq!(each, vec![
            LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON,
            LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON,
        ]);
        apply_subresource_layout([3, 2, 1], &mut all, &mut each, WHOLE, LAYOUT_COPY_SOURCE);
        assert_eq!(all, LAYOUT_COPY_SOURCE);
        assert!(each.is_empty());
    }

    #[test]
    fn exposure_barriers_for_matches_known_programs_only() {
        assert_eq!(exposure_barriers_for(EXPOSURE_SUMS), &[EXPOSURE_FLUSH]);
        assert_eq!(exposure_barriers_for(EXPOSURE_METERS), &[EXPOSURE_FLUSH]);
        assert!(exposure_barriers_for("0000000000000000").is_empty());
        assert!(exposure_barriers_for("").is_empty());
    }

    #[test]
    fn keep_buffer_preserves_narrow_sync_access_and_blackwell_invariant() {
        let buf_a = 0x1000usize as *mut core::ffi::c_void;
        let buf_b = 0x2000usize as *mut core::ffi::c_void;
        let buf_c = 0x3000usize as *mut core::ffi::c_void;

        // 1. Narrow title sync and explicit non-zero access are preserved verbatim.
        let mut r = Read::default();
        r.keep_buffer(
            buf_a,
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER],
            },
        );
        assert_eq!(r.buffers.len(), 1);
        assert_eq!(r.buffers[0].resource, buf_a);
        assert_eq!(r.buffers[0].sync, [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT]);
        assert_eq!(r.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER]);
        assert!(!r.orders_indirect);

        // 2. Indirect-argument barrier widens SyncAfter with SYNC_COMPUTE_SHADING and
        //    AccessAfter with ACCESS_SHADER_RESOURCE for our indirect clamp pass, and
        //    merges into the same resource in place without dropping explicit bits.
        r.keep_buffer(
            buf_a,
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
        );
        assert!(r.orders_indirect);
        assert_eq!(r.buffers.len(), 1);
        assert_eq!(
            r.buffers[0].sync,
            [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT | SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING]
        );
        assert_eq!(
            r.buffers[0].access,
            [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER | ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE]
        );

        // 3. Distinct resource keeps its own narrow barrier.
        r.keep_buffer(
            buf_b,
            Global {
                sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
            },
        );
        assert_eq!(r.buffers.len(), 2);
        assert_eq!(r.buffers[1].resource, buf_b);
        assert_eq!(r.buffers[1].sync, [SYNC_COPY, SYNC_COMPUTE_SHADING]);
        assert_eq!(r.buffers[1].access, [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]);

        // 4. CRITICAL BLACKWELL DRIVER 610.74 INVARIANT: ACCESS_COMMON (0) on either
        //    side MUST substitute BUFFER_ACCESS_MASK (and SYNC_ALL for spec validity),
        //    while keeping the other explicit non-zero side narrow.
        r.keep_buffer(
            buf_c,
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            },
        );
        assert_eq!(r.buffers.len(), 3);
        assert_eq!(r.buffers[2].sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);
        assert_eq!(r.buffers[2].access, [BUFFER_ACCESS_MASK, ACCESS_SHADER_RESOURCE]);

        // Regression: merging explicit buffer access with `ACCESS_COMMON` (0)
        // must promote to `BUFFER_ACCESS_MASK` + `SYNC_ALL`, never collapse to 0.
        let mut merged = vec![Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        }];
        merge_buffer_barrier(
            &mut merged,
            Buffer {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_COMMON, BUFFER_ACCESS_MASK],
                resource: buf_a,
                offset: 0,
                size: u64::MAX,
            },
        );
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(merged[0].access, [BUFFER_ACCESS_MASK, BUFFER_ACCESS_MASK]);
    }

    #[test]
    fn buffer_containment_widens_sync_before_only_when_required() {
        let tracker = BufferContainmentTracker::new();
        let buf_a = 0x1100usize as *mut core::ffi::c_void;
        let mk = |sync, access| Buffer { sync, access, resource: buf_a, offset: 0, size: u64::MAX };

        // 1. First narrow barrier on a fresh buffer stays 100% narrow.
        let b1 = tracker.contain_and_update(mk(
            [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT],
            [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER],
        ));
        assert_eq!(b1.sync, [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT]);
        assert_eq!(b1.access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER]);

        // 2. Copy bracket opens with SYNC_ALL (contains SYNC_INDEX_INPUT) and closes to SYNC_ALL.
        let open = tracker.contain_and_update(mk([SYNC_ALL, SYNC_COPY], [BUFFER_ACCESS_MASK, ACCESS_COPY_SOURCE]));
        assert_eq!(open.sync, [SYNC_ALL, SYNC_COPY]);
        let close = tracker.contain_and_update(mk([SYNC_COPY, SYNC_ALL], [ACCESS_COPY_SOURCE, BUFFER_ACCESS_MASK]));
        assert_eq!(close.sync, [SYNC_COPY, SYNC_ALL]);

        // 3. Narrow barrier immediately after `close_copy` widens ONLY SyncBefore/AccessBefore
        //    to (SYNC_ALL, BUFFER_ACCESS_MASK) for Sequential Barriers containment, keeping
        //    SyncAfter/AccessAfter narrow!
        let b2 = tracker.contain_and_update(mk(
            [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        ));
        assert_eq!(b2.sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);
        assert_eq!(b2.access, [BUFFER_ACCESS_MASK, ACCESS_SHADER_RESOURCE]);

        // 4. Subsequent narrow barrier whose SyncBefore covers b2's narrow SyncAfter stays
        //    100% narrow on BOTH sides!
        let b3 = tracker.contain_and_update(mk(
            [SYNC_PIXEL_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
        ));
        assert_eq!(b3.sync, [SYNC_PIXEL_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING]);
        assert_eq!(b3.access, [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE]);

        // 5. Follow-up after an indirect-widened barrier widens SyncBefore minimally to
        //    (EXECUTE_INDIRECT | COMPUTE_SHADING) — NOT SYNC_ALL!
        let b4 = tracker.contain_and_update(mk(
            [SYNC_EXECUTE_INDIRECT, SYNC_COMPUTE_SHADING],
            [ACCESS_INDIRECT_ARGUMENT, ACCESS_UNORDERED_ACCESS],
        ));
        assert_eq!(b4.sync, [SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(b4.access, [ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);

        // Every consecutive pair in the emitted sequence satisfies Sequential Barriers containment.
        for [prev, next] in [[b1, open], [open, close], [close, b2], [b2, b3], [b3, b4]] {
            assert!(sync_covers(next.sync[0], prev.sync[1]));
            assert!(access_covers(next.access[0], prev.access[1]));
            assert_ne!(next.access[0], ACCESS_COMMON);
            assert_ne!(next.access[1], ACCESS_COMMON);
        }
    }

    #[test]
    fn depth_twin_paired_sequences_preserve_sequential_barrier_containment() {
        let dummy = 0x4000usize as *mut core::ffi::c_void;

        // 1. Ordinary compute UAV paired sequence:
        //    Enter [DSW -> UAV] -> twin_in -> Close -> twin_out -> Exit [UAV -> SRV].
        let mut enter_b = side(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, true, true);
        let mut enter_a = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
        adjust_depth_twin_sides(TwinAction::TwinIn, false, true, &mut enter_b, &mut enter_a);
        let close = depth_twin_in_close(dummy, WHOLE, enter_a.2);
        assert!(sync_covers(close.sync[0], enter_a.2), "Close.SyncBefore must contain Enter.SyncAfter");
        assert_eq!(close.sync, [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_COPY]);

        let mut exit_b = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
        let mut exit_a = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, true, true);
        adjust_depth_twin_sides(TwinAction::TwinOut, true, false, &mut exit_b, &mut exit_a);
        assert!(sync_covers(exit_b.2, close.sync[1]), "Exit.SyncBefore must contain Close.SyncAfter");

        // 2. Enter -> twin_in -> Close -> UAV -> UNDEFINED (title passed SYNC_NONE / NO_ACCESS).
        let mut disc_b = side(LAYOUT_UNORDERED_ACCESS, ACCESS_NO_ACCESS, SYNC_NONE, true, true);
        let mut disc_a = side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, true, true);
        adjust_depth_twin_sides(TwinAction::UavBarrier, true, false, &mut disc_b, &mut disc_a);
        assert!(sync_covers(disc_b.2, close.sync[1]), "UAV->UNDEFINED SyncBefore must contain Close.SyncAfter");
        assert_eq!(disc_b, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COPY));
        assert_eq!(disc_a, (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE));

        // 3. Enter -> twin_in -> Close -> UAV -> UAV ([COMPUTE, COMPUTE]) -> UAV -> UNDEFINED ([NONE, NONE]).
        let mut mid_b = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
        let mut mid_a = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
        adjust_depth_twin_sides(TwinAction::UavBarrier, true, true, &mut mid_b, &mut mid_a);
        assert!(sync_covers(mid_b.2, close.sync[1]));
        assert_eq!(mid_a, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COPY));
        assert!(sync_covers(disc_b.2, mid_a.2));
    }

    #[test]
    fn readonly_texture_state_identifies_noop_transitions() {
        assert!(is_readonly_texture_state(0x80)); // PIXEL_SHADER_RESOURCE
        assert!(is_readonly_texture_state(0x40 | 0x80)); // ALL_SHADER_RESOURCE
        assert!(is_readonly_texture_state(0x20 | 0x80)); // DEPTH_READ | PIXEL_SHADER_RESOURCE
        assert!(is_readonly_texture_state(0x800)); // COPY_SOURCE
        assert!(!is_readonly_texture_state(0)); // COMMON
        assert!(!is_readonly_texture_state(0x4)); // RENDER_TARGET
        assert!(!is_readonly_texture_state(0x8)); // UNORDERED_ACCESS
        assert!(!is_readonly_texture_state(0x10)); // DEPTH_WRITE
        assert!(!is_readonly_texture_state(0x400)); // COPY_DEST
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
        const ACCESS_RESOLVE_DEST: u32 = 0x1000;
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn layout_sync_access_covers_every_d3d12_layout_and_obeys_spec_rules() {
        use windows::Win32::Graphics::Direct3D12::*;

        let expected: &[(D3D12_BARRIER_LAYOUT, u32, u32)] = &[
            (D3D12_BARRIER_LAYOUT_UNDEFINED, SYNC_NONE, ACCESS_NO_ACCESS),
            (D3D12_BARRIER_LAYOUT_COMMON, SYNC_ALL, ACCESS_COMMON),
            (D3D12_BARRIER_LAYOUT_PRESENT, SYNC_ALL, ACCESS_COMMON),
            (
                D3D12_BARRIER_LAYOUT_GENERIC_READ,
                SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE,
                ACCESS_COMMON,
            ),
            (D3D12_BARRIER_LAYOUT_RENDER_TARGET, SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
            (
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                ACCESS_UNORDERED_ACCESS,
            ),
            (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE),
            (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
            (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
            (D3D12_BARRIER_LAYOUT_COPY_SOURCE, SYNC_COPY, ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_COPY_DEST, SYNC_COPY, ACCESS_COPY_DEST),
            (D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE, SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
            (D3D12_BARRIER_LAYOUT_RESOLVE_DEST, SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
            (D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE, SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE),
            (D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ, SYNC_VIDEO_DECODE, ACCESS_VIDEO_DECODE_READ),
            (D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE, SYNC_VIDEO_DECODE, ACCESS_VIDEO_DECODE_WRITE),
            (D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ, SYNC_VIDEO_PROCESS, ACCESS_VIDEO_PROCESS_READ),
            (D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE, SYNC_VIDEO_PROCESS, ACCESS_VIDEO_PROCESS_WRITE),
            (D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ, SYNC_VIDEO_ENCODE, ACCESS_VIDEO_ENCODE_READ),
            (D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE, SYNC_VIDEO_ENCODE, ACCESS_VIDEO_ENCODE_WRITE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON, SYNC_ALL, ACCESS_COMMON),
            (
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
                SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE,
                ACCESS_COMMON,
            ),
            (
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
                SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                ACCESS_UNORDERED_ACCESS,
            ),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE, SYNC_COPY, ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST, SYNC_COPY, ACCESS_COPY_DEST),
            (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON, SYNC_ALL, ACCESS_COMMON),
            (
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
                SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY,
                ACCESS_COMMON,
            ),
            (
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
                SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                ACCESS_UNORDERED_ACCESS,
            ),
            (
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
                SYNC_COMPUTE_SHADING | SYNC_RAYTRACING,
                ACCESS_SHADER_RESOURCE,
            ),
            (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE, SYNC_COPY, ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST, SYNC_COPY, ACCESS_COPY_DEST),
            (D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON, SYNC_ALL, ACCESS_COMMON),
        ];

        // Compute-queue layouts must never emit graphics-only sync scopes.
        let graphics_only_sync = SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET | SYNC_RESOLVE | SYNC_ALL_SHADING;

        for &(layout, want_sync, want_access) in expected {
            let raw = layout.0 as u32;
            let (sync, access) = layout_sync_access(raw);
            assert_eq!((sync, access), (want_sync, want_access), "mismatch for layout {raw}");

            // Spec invariant 1: SYNC_NONE iff ACCESS_NO_ACCESS (and only for UNDEFINED here).
            assert_eq!(sync == SYNC_NONE, access == ACCESS_NO_ACCESS, "NONE/NO_ACCESS mismatch for layout {raw}");
            if raw == LAYOUT_UNDEFINED {
                assert_eq!((sync, access), (SYNC_NONE, ACCESS_NO_ACCESS));
            } else {
                assert_ne!(sync, SYNC_NONE, "non-UNDEFINED layout {raw} must have non-NONE sync");
                assert_ne!(access, ACCESS_NO_ACCESS, "non-UNDEFINED layout {raw} must not use NO_ACCESS");
            }

            // Spec invariant 2: SYNC_ALL must never be combined with other sync bits.
            if sync & SYNC_ALL != 0 {
                assert_eq!(sync, SYNC_ALL, "SYNC_ALL combined with other bits for layout {raw}");
            }

            // Spec invariant 3: ACCESS_NO_ACCESS must never be combined with other access bits.
            if access & ACCESS_NO_ACCESS != 0 {
                assert_eq!(access, ACCESS_NO_ACCESS, "ACCESS_NO_ACCESS combined with other bits for layout {raw}");
            }

            // Spec invariant 4: Compute-queue layouts must only use compute-legal sync bits.
            if (24..=29).contains(&raw) {
                assert_eq!(sync & graphics_only_sync, 0, "graphics-only sync on compute layout {raw}");
            }
        }

        // Unrecognized / console-only layout falls back safely to (SYNC_ALL, ACCESS_COMMON).
        assert_eq!(layout_sync_access(LAYOUT_DISPLAYED), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(999), (SYNC_ALL, ACCESS_COMMON));
    }

    #[test]
    fn around_brackets_symmetrically_with_narrowed_layout_sync_and_access() {
        // Verify `around_fields` preserves Sequential Barriers containment on entry
        // (SYNC_ALL/ACCESS_COMMON for non-UNDEFINED, SYNC_NONE/ACCESS_NO_ACCESS for
        // UNDEFINED) while narrowing the return transition via `layout_sync_access`.
        let targets = [
            (ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE, SYNC_COPY),
            (ACCESS_COPY_DEST, LAYOUT_COPY_DEST, SYNC_COPY),
            (ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        ];
        let layouts = [
            LAYOUT_UNDEFINED,
            LAYOUT_COMMON,
            LAYOUT_GENERIC_READ,
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_COPY_DEST,
            LAYOUT_RESOLVE_SOURCE,
            LAYOUT_RESOLVE_DEST,
            LAYOUT_SHADING_RATE_SOURCE,
            LAYOUT_DIRECT_QUEUE_COMMON,
            LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
            LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
            LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
            LAYOUT_DIRECT_QUEUE_COPY_DEST,
        ];
        for (access, to_layout, used_sync) in targets {
            for layout in layouts {
                let (sync_back, held_back) = layout_sync_access(layout);
                // Every layout except COMMON (0) and DIRECT_QUEUE_COMMON (18) must narrow off SYNC_ALL on exit.
                if !matches!(layout, LAYOUT_COMMON | LAYOUT_DIRECT_QUEUE_COMMON) {
                    assert_ne!(sync_back, SYNC_ALL, "known layout {layout} still emitted SYNC_ALL");
                }
                let ([to_sync, back_sync], [to_access, back_access], [to_lay, back_lay]) =
                    around_fields(layout, access);
                let (want_in_sync, want_in_access) = if layout == LAYOUT_UNDEFINED {
                    (SYNC_NONE, ACCESS_NO_ACCESS)
                } else {
                    (SYNC_ALL, ACCESS_COMMON)
                };
                assert_eq!(to_sync, [want_in_sync, used_sync]);
                assert_eq!(to_access, [want_in_access, access]);
                assert_eq!(to_lay, [layout, to_layout]);
                // Sequential Barriers: `back.SyncBefore` contains `to.SyncAfter`.
                assert_eq!(back_sync, [used_sync, sync_back]);
                assert_eq!(back_access, [access, held_back]);
                assert_eq!(back_lay, [to_layout, layout]);
            }
        }
    }

    #[test]
    fn around_and_buffer_barriers_validate_on_d3d12() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let Ok(device10) = host.device.cast::<ID3D12Device10>() else {
            eprintln!("skipped: no ID3D12Device10 here");
            return;
        };
        let info_queue = host.device.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &info_queue {
            // SAFETY: live debug info queue.
            unsafe { q.ClearStoredMessages() };
        }

        let make_tex = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, initial: D3D12_BARRIER_LAYOUT| -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain enhanced-barrier texture creation on live device.
            unsafe {
                device10
                    .CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, None, None, None, &mut out)
                    .unwrap();
            }
            out.unwrap()
        };

        let plain_tex = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_COMMON);
        let enh_buf = host.owned_title_buffer(4096, None).expect("owned_title_buffer");
        let legacy_buf = host.uav_buffer(crate::hostmem::Pool::Bind, 4096).expect("uav_buffer");

        // SAFETY: standalone direct queue/allocator/list/fence on live host device.
        unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut fence_val = 0u64;

            let mut failures: Vec<String> = Vec::new();
            let mut check_case = |label: &str, f: &mut dyn FnMut(&ID3D12GraphicsCommandList, &ID3D12GraphicsCommandList7)| {
                alloc.Reset().unwrap();
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
                f(&list, &list7);
                if let Err(e) = list.Close() {
                    eprintln!("REJECTED '{label}': {e:?}");
                    failures.push(format!("REJECTED '{label}': {e:?}"));
                    return;
                }
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                while fence.GetCompletedValue() < fence_val {
                    std::thread::yield_now();
                }
                if let Err(e) = host.device.GetDeviceRemovedReason() {
                    if let Some(q) = &info_queue {
                        let count = q.GetNumStoredMessagesAllowedByRetrievalFilter();
                        for i in 0..count {
                            let mut len = 0usize;
                            let _ = q.GetMessage(i, None, &mut len);
                            if len > 0 {
                                let mut buf = vec![0u8; len];
                                if q.GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len).is_ok() {
                                    let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                                    let text = std::ffi::CStr::from_ptr(msg.pDescription.cast()).to_string_lossy();
                                    eprintln!("D3D12 [{:?} id={}] {text}", msg.Severity, msg.ID.0);
                                }
                            }
                        }
                    }
                    panic!("Device removed in '{label}': {e:?}");
                }
            };

            let mut check_tex_layouts = |prefix: &str, tex_fn: &dyn Fn(u32) -> ID3D12Resource, layouts: &[u32], access: u32| {
                for &lay in layouts {
                    let init = if lay == LAYOUT_UNDEFINED { LAYOUT_COMMON } else { lay };
                    let tex = tex_fn(init);
                    check_case(&format!("{prefix} layout={lay} access={access:#x}"), &mut |_, l7| {
                        let [to, back] = around(&tex, WHOLE, lay, access);
                        record(l7, &[], &[], &[to]);
                        record(l7, &[], &[], &[back]);
                    });
                }
            };

            let mk_plain = |init: u32| make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT(init as i32));
            let mk_rt_uav = |init: u32| make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT(init as i32));
            let mk_depth = |init: u32| make_tex(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT(init as i32));
            let mk_vrs = |init: u32| make_tex(DXGI_FORMAT_R8_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT(init as i32));

            // 1. Plain SRV/Copy texture (no RTV/UAV/DSV flags).
            check_tex_layouts(
                "plain",
                &mk_plain,
                &[
                    LAYOUT_COMMON,
                    LAYOUT_GENERIC_READ,
                    LAYOUT_SHADER_RESOURCE,
                    LAYOUT_COPY_SOURCE,
                    LAYOUT_COPY_DEST,
                    LAYOUT_RESOLVE_SOURCE,
                    LAYOUT_RESOLVE_DEST,
                    LAYOUT_DIRECT_QUEUE_COMMON,
                    LAYOUT_DIRECT_GENERIC_READ,
                    LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
                    LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
                    LAYOUT_DIRECT_QUEUE_COPY_DEST,
                    LAYOUT_UNDEFINED,
                ],
                ACCESS_COPY_SOURCE,
            );

            // 2. RTV + UAV texture.
            check_tex_layouts(
                "rt_uav",
                &mk_rt_uav,
                &[LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS],
                ACCESS_COPY_SOURCE,
            );

            // 3. Depth texture with DENY_SHADER_RESOURCE.
            check_tex_layouts(
                "depth",
                &mk_depth,
                &[
                    LAYOUT_DEPTH_STENCIL_WRITE,
                    LAYOUT_DEPTH_STENCIL_READ,
                    LAYOUT_COMMON,
                    LAYOUT_DIRECT_GENERIC_READ,
                ],
                ACCESS_COPY_SOURCE,
            );

            // 4. VRS shading-rate source texture (R8_UINT).
            check_tex_layouts("vrs", &mk_vrs, &[LAYOUT_SHADING_RATE_SOURCE], ACCESS_COPY_SOURCE);
            drop(check_tex_layouts);

            check_case("plain UNDEFINED->COPY_DEST", &mut |_, l7| {
                let [to, back] = around(&plain_tex, WHOLE, LAYOUT_UNDEFINED, ACCESS_COPY_DEST);
                record(l7, &[], &[], &[to]);
                record(l7, &[], &[], &[back]);
            });
            check_case("plain UNDEFINED->SRV", &mut |_, l7| {
                let [to, back] = around(&plain_tex, WHOLE, LAYOUT_UNDEFINED, ACCESS_SHADER_RESOURCE);
                record(l7, &[], &[], &[to]);
                record(l7, &[], &[], &[back]);
            });
            let rt_unwidened = mk_rt_uav(LAYOUT_RENDER_TARGET);
            check_case("unwidened RT->LAYOUT_SHADER_RESOURCE->RT", &mut |_, l7| {
                let rt = &rt_unwidened;
                let (l_before, a_before, s_before) =
                    side(LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET, false, false);
                let (l_after, a_after, s_after) =
                    side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, false);
                assert_eq!((l_after, a_after, s_after), (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING));
                let enter = Texture {
                    sync: [s_before, s_after],
                    access: [a_before, a_after],
                    layout: [l_before, l_after],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let leave = Texture {
                    sync: [s_after, s_before],
                    access: [a_after, a_before],
                    layout: [l_after, l_before],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                record(l7, &[], &[], &[enter]);
                record(l7, &[], &[], &[leave]);
            });
            let depth_containment = mk_depth(LAYOUT_COMMON);
            check_case("depth_written exit containment into title_groups", &mut |_, l7| {
                let dtex = &depth_containment;
                let write = Texture {
                    sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
                    access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
                    layout: [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE],
                    resource: dtex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let back = Texture {
                    sync: [SYNC_DEPTH_STENCIL, SYNC_COPY],
                    access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
                    layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COMMON],
                    resource: dtex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let (b_lay, b_acc, b_sync) =
                    side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, false);
                let (a_lay, a_acc, a_sync) =
                    side(LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ, SYNC_DEPTH_STENCIL, true, false);
                let follow = Texture {
                    sync: [b_sync, a_sync],
                    access: [b_acc, a_acc],
                    layout: [b_lay, a_lay],
                    resource: dtex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                record(l7, &[], &[], &[write]);
                record(l7, &[], &[], &[back]);
                record(l7, &[], &[], &[follow]);
            });
            check_case("exposure_barriers_for global barriers validate on D3D12", &mut |_, l7| {
                record(l7, exposure_barriers_for(EXPOSURE_SUMS), &[], &[]);
                record(l7, exposure_barriers_for(EXPOSURE_METERS), &[], &[]);
            });
            let twin_depth_a = make_tex(
                DXGI_FORMAT_R32_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            );
            let twin_depth_b = make_tex(
                DXGI_FORMAT_R32_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            );
            let twin_colour = make_tex(
                DXGI_FORMAT_R32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COMMON,
            );
            check_case("depth twin_in paired compute-UAV & UAV->UNDEFINED containment on D3D12", &mut |l, l7| {
                // Full ordinary compute-UAV paired sequence matching real LARP depth+twin:
                // typeless D32 depth texture (SRV + DSV, no DENY_SHADER_RESOURCE) + R32_FLOAT colour twin.
                // Enter [DSW -> UAV] -> CopyResource (twin_in) -> Close -> CopyResource (twin_out) -> Exit [UAV -> SRV].
                let dtex = &twin_depth_a;
                let twin_tex = &twin_colour;
                let mut enter_b =
                    side(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, true, true);
                let mut enter_a =
                    side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
                adjust_depth_twin_sides(TwinAction::TwinIn, false, true, &mut enter_b, &mut enter_a);
                let enter = Texture {
                    sync: [enter_b.2, enter_a.2],
                    access: [enter_b.1, enter_a.1],
                    layout: [enter_b.0, enter_a.0],
                    resource: dtex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let close = depth_twin_in_close(dtex.as_raw(), WHOLE, enter_a.2);
                let twin_to_dest = Texture {
                    sync: [SYNC_ALL, SYNC_COPY],
                    access: [ACCESS_COMMON, ACCESS_COPY_DEST],
                    layout: [LAYOUT_COMMON, LAYOUT_COPY_DEST],
                    resource: twin_tex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let twin_to_src = Texture {
                    sync: [SYNC_COPY, SYNC_COPY],
                    access: [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
                    layout: [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE],
                    resource: twin_tex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let twin_to_common = Texture {
                    sync: [SYNC_COPY, SYNC_ALL],
                    access: [ACCESS_COPY_SOURCE, ACCESS_COMMON],
                    layout: [LAYOUT_COPY_SOURCE, LAYOUT_COMMON],
                    resource: twin_tex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let mut exit_b =
                    side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
                let mut exit_a = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, true, true);
                adjust_depth_twin_sides(TwinAction::TwinOut, true, false, &mut exit_b, &mut exit_a);
                let exit = Texture {
                    sync: [exit_b.2, exit_a.2],
                    access: [exit_b.1, exit_a.1],
                    layout: [exit_b.0, exit_a.0],
                    resource: dtex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                record(l7, &[], &[], &[enter, twin_to_dest]);
                l.CopyResource(twin_tex, dtex);
                record(l7, &[], &[], &[close, twin_to_src]);
                l.CopyResource(dtex, twin_tex);
                record(l7, &[], &[], &[exit, twin_to_common]);

                // Enter -> twin_in -> Close -> UAV->UNDEFINED (SYNC_NONE) containment.
                let dtex2 = &twin_depth_b;
                let mut enter2_b =
                    side(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, true, true);
                let mut enter2_a =
                    side(LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true);
                adjust_depth_twin_sides(TwinAction::TwinIn, false, true, &mut enter2_b, &mut enter2_a);
                let enter2 = Texture {
                    sync: [enter2_b.2, enter2_a.2],
                    access: [enter2_b.1, enter2_a.1],
                    layout: [enter2_b.0, enter2_a.0],
                    resource: dtex2.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let close2 = depth_twin_in_close(dtex2.as_raw(), WHOLE, enter2_a.2);
                let mut disc_b = side(LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, ACCESS_NO_ACCESS, SYNC_NONE, true, true);
                let mut disc_a = side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, true, true);
                adjust_depth_twin_sides(TwinAction::UavBarrier, true, false, &mut disc_b, &mut disc_a);
                let discard = Texture {
                    sync: [disc_b.2, disc_a.2],
                    access: [disc_b.1, disc_a.1],
                    layout: [disc_b.0, disc_a.0],
                    resource: dtex2.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let twin_dest2 = Texture {
                    sync: [SYNC_ALL, SYNC_COPY],
                    access: [ACCESS_COMMON, ACCESS_COPY_DEST],
                    layout: [LAYOUT_COMMON, LAYOUT_COPY_DEST],
                    resource: twin_tex.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                record(l7, &[], &[], &[enter2, twin_dest2]);
                l.CopyResource(twin_tex, dtex2);
                record(l7, &[], &[], &[close2]);
                record(l7, &[], &[], &[discard]);
            });
            let plain_gen_read = mk_plain(LAYOUT_GENERIC_READ);
            let plain_direct_gen_read = mk_plain(LAYOUT_DIRECT_GENERIC_READ);
            let depth_common = mk_depth(LAYOUT_COMMON);
            let depth_direct_gen = mk_depth(LAYOUT_DIRECT_GENERIC_READ);
            check_case("same_layout_around copy brackets validate on D3D12", &mut |_, l7| {
                for (tex, lay, acc) in [
                    (&plain_tex, LAYOUT_COMMON, ACCESS_COPY_SOURCE),
                    (&plain_tex, LAYOUT_COMMON, ACCESS_COPY_DEST),
                    (&plain_gen_read, LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE),
                    (&plain_direct_gen_read, LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE),
                    (&depth_common, LAYOUT_COMMON, ACCESS_COPY_SOURCE),
                    (&depth_direct_gen, LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE),
                ] {
                    let [to, back] = same_layout_around(tex, WHOLE, lay, acc);
                    record(l7, &[], &[], &[to]);
                    record(l7, &[], &[], &[back]);
                }
            });
            check_case("narrow keep_buffer paired with copy & RTAS brackets and containment on D3D12", &mut |l, l7| {
                let mut r_in = Read::default();
                r_in.keep_buffer(
                    enh_buf.as_raw(),
                    Global {
                        sync: [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT],
                        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER],
                    },
                );
                assert_eq!(r_in.buffers[0].sync, [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT]);
                assert_eq!(r_in.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER]);

                let mut r_next = Read::default();
                r_next.keep_buffer(
                    enh_buf.as_raw(),
                    Global {
                        sync: [SYNC_INDEX_INPUT, SYNC_COMPUTE_SHADING],
                        access: [ACCESS_INDEX_BUFFER, ACCESS_UNORDERED_ACCESS],
                    },
                );
                assert_eq!(r_next.buffers[0].sync, [SYNC_INDEX_INPUT, SYNC_COMPUTE_SHADING]);
                assert_eq!(r_next.buffers[0].access, [ACCESS_INDEX_BUFFER, ACCESS_UNORDERED_ACCESS]);

                // Narrow GROUP_BUFFER -> copy open -> CopyBufferRegion -> copy close (SYNC_ALL)
                // -> narrow GROUP_BUFFER (auto-contained SyncBefore=SYNC_ALL, narrow SyncAfter)
                // -> narrow GROUP_BUFFER (both sides narrow) -> RT resting -> narrow GROUP_BUFFER.
                let copy_open = Buffer::open_copy(&enh_buf, ACCESS_COPY_DEST);
                let copy_close = Buffer::close_copy(&enh_buf, ACCESS_COPY_DEST);
                let rt_resting = Buffer::resting(&enh_buf);
                record(l7, &[], &r_in.buffers, &[]);
                record(l7, &[], &[copy_open], &[]);
                l.CopyBufferRegion(&enh_buf, 0, &legacy_buf, 0, 256);
                record(l7, &[], &[copy_close], &[]);
                record(l7, &[], &r_in.buffers, &[]);
                record(l7, &[], &r_next.buffers, &[]);
                record(l7, &[], &[rt_resting], &[]);
                record(l7, &[], &r_in.buffers, &[]);

                // Coalesced narrow GROUP_BUFFER barriers remain valid across coalesced batches.
                let mut cb = CoalescedBarriers::default();
                cb.push_group(&[], &r_in.buffers, &[]);
                cb.push_group(&[], &r_next.buffers, &[]);
                cb.record_into(l7);
            });

            // 5. Buffer barriers (enhanced + legacy COMMON).
            check_case("buf CopyBefore+Copy+CopyBetween+CopyAfter", &mut |l, l7| {
                record_buffers_7(
                    l7,
                    &[
                        Buffer::open_copy(&enh_buf, ACCESS_COPY_DEST),
                        Buffer::open_copy(&legacy_buf, ACCESS_COPY_SOURCE),
                    ],
                );
                l.CopyBufferRegion(&enh_buf, 0, &legacy_buf, 0, 256);
                record_buffers_7(
                    l7,
                    &[
                        Buffer::whole(&enh_buf, [SYNC_COPY, SYNC_COPY], [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE]),
                        Buffer::close_copy(&legacy_buf, ACCESS_COPY_SOURCE),
                    ],
                );
                record_buffers_7(l7, &[Buffer::close_copy(&enh_buf, ACCESS_COPY_SOURCE)]);
            });
            check_case("buf readbacks All/BufferMask->CopySource->All/BufferMask", &mut |_, l7| {
                record_buffers_7(l7, &[Buffer::open_copy(&enh_buf, ACCESS_COPY_SOURCE)]);
                record_buffers_7(l7, &[Buffer::close_copy(&enh_buf, ACCESS_COPY_SOURCE)]);
            });
            check_case("buf rt before/mid/after Enhanced barriers", &mut |_, l7| {
                assert_eq!(
                    SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
                );
                let rt_sync = SYNC_COMPUTE_SHADING | SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
                // Targeted non-RTAS shadow buffers use `Buffer::resting` (`SYNC_ALL` / `BUFFER_ACCESS_MASK`),
                // while global overflow fallbacks keep narrowed `rt_sync` / `ACCESS_COMMON`.
                record_buffers_7(l7, &[Buffer::resting(&enh_buf)]);
                record_buffers_7(l7, &[Buffer::resting(&enh_buf)]);
                record_buffers_7(l7, &[Buffer::resting(&enh_buf)]);
                record_global_7(l7, [SYNC_ALL, rt_sync], [ACCESS_COMMON, ACCESS_COMMON]);
                record_global_7(l7, [rt_sync, rt_sync], [ACCESS_COMMON, ACCESS_COMMON]);
                record_global_7(l7, [rt_sync, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]);
            });
            // 5b. Narrowed `buffer_state_sync_access` targets & `CoalescedBarriers`
            // peephole folding on Enhanced resources (live D3D12 Debug Layer check).
            check_case("buf narrowed state_sync_access targets on enhanced buffer", &mut |_, l7| {
                for state in [0x0, 0x1, 0x2, 0x8, 0x40, 0x80, 0xc0, 0x100, 0x200, 0x400, 0x800, 0x1 | 0x40 | 0x800] {
                    let (sync_after, access_after) = buffer_state_sync_access(state);
                    record_buffers_7(
                        l7,
                        &[Buffer::whole(&enh_buf, [SYNC_ALL, sync_after], [BUFFER_ACCESS_MASK, access_after])],
                    );
                }
            });
            let rt_fold = mk_rt_uav(LAYOUT_RENDER_TARGET);
            check_case("CoalescedBarriers peephole fold RT->SRV->COPY_SOURCE", &mut |_, l7| {
                let rt = &rt_fold;
                let mut cb = CoalescedBarriers::default();
                let t1 = Texture {
                    sync: [SYNC_ALL, SYNC_PIXEL_SHADING],
                    access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
                    layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let t2 = Texture {
                    sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
                    access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
                    layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                cb.push_group(&[], &[], &[t1]);
                cb.push_group(&[], &[], &[t2]);
                assert_eq!(cb.batches.len(), 1);
                assert_eq!(cb.batches[0].textures.len(), 1);
                assert_eq!(cb.batches[0].textures[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
                cb.record_into(l7);
            });
            let rt_split = mk_rt_uav(LAYOUT_RENDER_TARGET);
            check_case("CoalescedBarriers split when second.sync[0] uncovered", &mut |_, l7| {
                let rt = &rt_split;
                let mut cb = CoalescedBarriers::default();
                let t1 = Texture {
                    sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                    access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                    layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                let t2 = Texture {
                    sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
                    access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
                    layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
                    resource: rt.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                };
                cb.push_group(&[], &[], &[t1]);
                cb.push_group(&[], &[], &[t2]);
                assert_eq!(cb.batches.len(), 2);
                cb.record_into(l7);
            });
            drop(check_case);

            // 5c. True cross-list Enhanced buffer containment across two command
            // lists submitted in a single `ExecuteCommandLists` batch: list A
            // runs a symmetric copy bracket ending in `SYNC_ALL`, list B runs a
            // narrow `GROUP_BUFFER` barrier (auto-widened on SyncBefore only)
            // followed by a second narrow `GROUP_BUFFER` barrier.
            {
                let label = "GROUP_BUFFER narrow Enhanced buffer containment across two lists in one ECL";
                let alloc_b: ID3D12CommandAllocator =
                    host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                alloc.Reset().unwrap();
                let list_a: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let list_b: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_b, None).unwrap();
                let l7_a: ID3D12GraphicsCommandList7 = list_a.cast().unwrap();
                let l7_b: ID3D12GraphicsCommandList7 = list_b.cast().unwrap();
                let open_copy = Buffer::open_copy(&enh_buf, ACCESS_COPY_DEST);
                let close_copy = Buffer::close_copy(&enh_buf, ACCESS_COPY_DEST);
                let mut r_b1 = Read::default();
                r_b1.keep_buffer(
                    enh_buf.as_raw(),
                    Global {
                        sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                    },
                );
                let mut r_b2 = Read::default();
                r_b2.keep_buffer(
                    enh_buf.as_raw(),
                    Global {
                        sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
                        access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                    },
                );
                record(&l7_a, &[], &[open_copy], &[]);
                record(&l7_a, &[], &[close_copy], &[]);
                record(&l7_b, &[], &r_b1.buffers, &[]);
                record(&l7_b, &[], &r_b2.buffers, &[]);
                if let Err(e) = list_a.Close().and_then(|()| list_b.Close()) {
                    failures.push(format!("REJECTED '{label}': {e:?}"));
                } else {
                    let cmd_a: ID3D12CommandList = list_a.cast().unwrap();
                    let cmd_b: ID3D12CommandList = list_b.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cmd_a), Some(cmd_b)]);
                    fence_val += 1;
                    queue.Signal(&fence, fence_val).unwrap();
                    while fence.GetCompletedValue() < fence_val {
                        std::thread::yield_now();
                    }
                    if let Err(e) = host.device.GetDeviceRemovedReason() {
                        panic!("Device removed in '{label}': {e:?}");
                    }
                }
            }

            // 6. Compute-queue layouts on a real D3D12_COMMAND_LIST_TYPE_COMPUTE queue/list.
            {
                let cqueue: ID3D12CommandQueue = host
                    .device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                        ..Default::default()
                    })
                    .unwrap();
                let calloc: ID3D12CommandAllocator =
                    host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
                for (lay, is_uav) in [
                    (LAYOUT_COMPUTE_QUEUE_COMMON, false),
                    (LAYOUT_COMPUTE_QUEUE_GENERIC_READ, false),
                    (LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, true),
                    (LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE, false),
                    (LAYOUT_COMPUTE_QUEUE_COPY_SOURCE, false),
                    (LAYOUT_COMPUTE_QUEUE_COPY_DEST, false),
                ] {
                    let flags = if is_uav {
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    } else {
                        D3D12_RESOURCE_FLAG_NONE
                    };
                    let tex = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, flags, D3D12_BARRIER_LAYOUT(lay as i32));
                    calloc.Reset().unwrap();
                    let clist: ID3D12GraphicsCommandList = host
                        .device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &calloc, None)
                        .unwrap();
                    let clist7: ID3D12GraphicsCommandList7 = clist.cast().unwrap();
                    let [to, back] = around(&tex, WHOLE, lay, ACCESS_COPY_SOURCE);
                    record(&clist7, &[], &[], &[to]);
                    record(&clist7, &[], &[], &[back]);
                    if let Err(e) = clist.Close() {
                        failures.push(format!("REJECTED 'compute layout={lay}': {e:?}"));
                    } else {
                        let cmd: ID3D12CommandList = clist.cast().unwrap();
                        cqueue.ExecuteCommandLists(&[Some(cmd)]);
                        fence_val += 1;
                        cqueue.Signal(&fence, fence_val).unwrap();
                        while fence.GetCompletedValue() < fence_val {
                            std::thread::yield_now();
                        }
                        host.device.GetDeviceRemovedReason().unwrap();
                    }
                }
            }
            assert!(failures.is_empty(), "D3D12 rejected cases:\n{}", failures.join("\n"));
        }

        if let Some(q) = &info_queue {
            // SAFETY: reading stored messages from the live debug info queue.
            unsafe {
                let count = q.GetNumStoredMessagesAllowedByRetrievalFilter();
                let mut errors = Vec::new();
                for i in 0..count {
                    let mut len = 0usize;
                    let _ = q.GetMessage(i, None, &mut len);
                    if len == 0 {
                        continue;
                    }
                    let mut buf = vec![0u8; len];
                    if q.GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len).is_ok() {
                        let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                        if msg.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                            || msg.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                        {
                            let text = std::ffi::CStr::from_ptr(msg.pDescription.cast()).to_string_lossy();
                            errors.push(format!("[{:?} id={}] {text}", msg.Severity, msg.ID.0));
                        }
                    }
                }
                assert!(errors.is_empty(), "D3D12 Debug Layer reported barrier errors:\n{}", errors.join("\n"));
            }
        }
    }

    #[test]
    fn readonly_buffer_state_and_narrowed_sync_access() {
        // Pure read-only states (and combinations) require zero GPU barrier.
        for s in [0x1, 0x2, 0x40, 0x80, 0xc0, 0x200, 0x800, 0x1 | 0x40 | 0x80 | 0x800] {
            assert!(is_readonly_buffer_state(s), "state {s:#x} should be read-only");
        }
        // COMMON, UAV, StreamOut, CopyDest, RTAS, or mixed write+read are NOT read-only.
        for s in [0x0, 0x8, 0x100, 0x400, 0x40_0000, 0x8 | 0x40, 0x400 | 0x800] {
            assert!(!is_readonly_buffer_state(s), "state {s:#x} must NOT be read-only");
        }
        assert_eq!(buffer_state_sync_access(0), (SYNC_ALL, BUFFER_ACCESS_MASK));
        assert_eq!(buffer_state_sync_access(0x400), (SYNC_COPY, ACCESS_COPY_DEST));
        assert_eq!(buffer_state_sync_access(0x800), (SYNC_COPY, ACCESS_COPY_SOURCE));
        assert_eq!(
            buffer_state_sync_access(0x8),
            (SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            buffer_state_sync_access(0x200),
            (SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE)
        );
        assert_eq!(buffer_state_sync_access(0x40_0000), (SYNC_ALL, BUFFER_ACCESS_MASK));
    }

    #[test]
    fn global_buffer_takes_validates_buffer_sync_and_access() {
        let valid = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert!(valid.buffer_takes());

        let valid_copy = Global {
            sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT],
        };
        assert!(valid_copy.buffer_takes());

        // Rejects texture-only sync/access bits.
        let tex_sync = Global {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        };
        assert!(!tex_sync.buffer_takes());
        let tex_access = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_RENDER_TARGET, ACCESS_COMMON],
        };
        assert!(!tex_access.buffer_takes());
        let no_access = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_NO_ACCESS, ACCESS_COMMON],
        };
        assert!(!no_access.buffer_takes());
        // Rejects mismatched sync vs access.
        let mismatch = Global {
            sync: [SYNC_COPY, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        assert!(!mismatch.buffer_takes());
        // Rejects CLEAR_UAV paired with ACCESS_COMMON.
        let clear_common = Global {
            sync: [SYNC_CLEAR_UNORDERED_ACCESS_VIEW, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        };
        assert!(!clear_common.buffer_takes());
    }

    #[test]
    fn coalesced_barriers_peephole_folds_merges_and_splits_on_conflicts() {
        let tex_a = 0x1000usize as *mut core::ffi::c_void;
        let tex_b = 0x2000usize as *mut core::ffi::c_void;
        let buf_a = 0x3000usize as *mut core::ffi::c_void;

        let mut cb = CoalescedBarriers::default();
        // Batch 1: tex_a RT -> SRV (with SYNC_ALL/ACCESS_COMMON before), buf_a UAV -> SRV, narrow global
        let t1 = Texture {
            sync: [SYNC_ALL, SYNC_PIXEL_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let b1 = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        };
        let g1 = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        cb.push_group(&[g1], &[b1], &[t1]);

        // Batch 2: tex_a SRV -> COPY_SOURCE (t1's SYNC_ALL/ACCESS_COMMON covers t2's
        // SYNC_PIXEL_SHADING/ACCESS_SHADER_RESOURCE and intermediate SRV is read-only ->
        // peephole-folds to RT -> COPY_SOURCE!),
        // tex_b UNDEFINED -> UAV (disjoint resource -> joins same batch),
        // buf_a COPY -> UAV (unions into 1 buffer barrier), FULL global subsumes g1.
        let t2 = Texture {
            sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let t_other = Texture {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: tex_b,
            sub: WHOLE,
            flags: 0,
        };
        let b2 = Buffer {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        };
        cb.push_group(&[FULL], &[b2], &[t2, t_other]);

        assert_eq!(cb.batches.len(), 1);
        assert_eq!(cb.batches[0].globals, vec![FULL]);
        assert_eq!(cb.batches[0].buffers.len(), 1);
        assert_eq!(
            cb.batches[0].buffers[0].sync,
            [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING]
        );
        assert_eq!(
            cb.batches[0].buffers[0].access,
            [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS]
        );
        assert_eq!(cb.batches[0].textures.len(), 2);
        assert_eq!(cb.batches[0].textures[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
        assert_eq!(cb.batches[0].textures[0].sync, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(cb.batches[0].textures[0].access, [ACCESS_COMMON, ACCESS_COPY_SOURCE]);

        // Batch 3: tex_a with a different subresource range -> MUST split into a second batch!
        let t3_sub = Texture {
            sync: [SYNC_COPY, SYNC_ALL_SHADING],
            access: [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE],
            resource: tex_a,
            sub: [0, 1, 0, 1, 0, 1],
            flags: 0,
        };
        cb.push_group(&[], &[], &[t3_sub]);
        assert_eq!(cb.batches.len(), 2);
        assert_eq!(cb.batches[1].textures.len(), 1);
        assert_eq!(cb.batches[1].textures[0].sub, [0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn coalesced_barriers_never_drops_second_sync_access_or_reorders_globals_buffers() {
        let tex_a = 0x1000usize as *mut core::ffi::c_void;
        let buf_a = 0x3000usize as *mut core::ffi::c_void;

        // Case 1: first has SYNC_NONE / ACCESS_NO_ACCESS, second requires SYNC_RENDER_TARGET / ACCESS_RENDER_TARGET.
        // Folding would silently drop second.sync[0]/access[0] -> MUST split, and second's global/buffer
        // must land in the SECOND batch, NOT reordered into batch 0!
        let mut cb = CoalescedBarriers::default();
        let t_first = Texture {
            sync: [SYNC_NONE, SYNC_PIXEL_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let t_second = Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_COPY],
            access: [ACCESS_RENDER_TARGET, ACCESS_COPY_SOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let g_second = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let b_second = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        };
        cb.push_group(&[], &[], &[t_first]);
        cb.push_group(&[g_second], &[b_second], &[t_second]);

        assert_eq!(cb.batches.len(), 2, "must split when second.sync[0]/access[0] is not covered");
        assert!(cb.batches[0].globals.is_empty(), "later global must not be reordered into batch 0");
        assert!(cb.batches[0].buffers.is_empty(), "later buffer must not be reordered into batch 0");
        assert_eq!(cb.batches[0].textures.len(), 1);
        assert_eq!(
            (cb.batches[0].textures[0].layout, cb.batches[0].textures[0].sync, cb.batches[0].textures[0].access),
            (t_first.layout, t_first.sync, t_first.access)
        );
        assert_eq!(cb.batches[1].globals, vec![g_second]);
        assert_eq!(cb.batches[1].buffers, vec![b_second]);
        assert_eq!(cb.batches[1].textures.len(), 1);
        assert_eq!(
            (cb.batches[1].textures[0].layout, cb.batches[1].textures[0].sync, cb.batches[1].textures[0].access),
            (t_second.layout, t_second.sync, t_second.access)
        );

        // Case 2: intermediate layout is a write layout (UAV) -> MUST NOT fold.
        let t_to_uav = Texture {
            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let t_from_uav = Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        assert!(!can_peephole_fold_texture(&t_to_uav, &t_from_uav));

        // Case 3: first has narrow SYNC_RENDER_TARGET, second has SYNC_PIXEL_SHADING (uncovered) -> MUST NOT fold.
        let t_narrow_rt = Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        let t_wait_ps = Texture {
            sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        assert!(!can_peephole_fold_texture(&t_narrow_rt, &t_wait_ps));

        // Case 4: second has SYNC_NONE / ACCESS_NO_ACCESS and intermediate is read-only -> legal fold.
        let t_no_wait = Texture {
            sync: [SYNC_NONE, SYNC_COPY],
            access: [ACCESS_NO_ACCESS, ACCESS_COPY_SOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            resource: tex_a,
            sub: WHOLE,
            flags: 0,
        };
        assert!(can_peephole_fold_texture(&t_narrow_rt, &t_no_wait));
    }

    #[test]
    fn coalesced_barriers_batches_disjoint_subresources_and_splits_overlapping() {
        let tex_a = 0x1000usize as *mut core::ffi::c_void;
        let mk_tex = |sub: [u32; 6], lay: [u32; 2], sync: [u32; 2], access: [u32; 2]| Texture {
            sync,
            access,
            layout: lay,
            resource: tex_a,
            sub,
            flags: 0,
        };

        // `subresources_overlap` unit matrix.
        assert!(subresources_overlap(WHOLE, WHOLE));
        assert!(subresources_overlap(WHOLE, [0, 0, 0, 0, 0, 0]));
        assert!(subresources_overlap([0, 1, 0, 1, 0, 1], WHOLE));
        assert!(subresources_overlap([2, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]));
        assert!(!subresources_overlap([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]));
        assert!(!subresources_overlap([0, 1, 0, 1, 0, 1], [1, 1, 0, 1, 0, 1])); // disjoint mip
        assert!(!subresources_overlap([0, 1, 0, 1, 0, 1], [0, 1, 1, 1, 0, 1])); // disjoint slice
        assert!(!subresources_overlap([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1])); // disjoint plane
        assert!(subresources_overlap([0, 2, 0, 1, 0, 1], [1, 2, 0, 1, 0, 1])); // overlapping mip
        assert!(subresources_overlap([0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 1])); // flat index vs range (conservative)

        // Disjoint mip transitions on the same texture batch into ONE `Barrier()` call,
        // even across multiple `push_group` calls!
        let mut cb = CoalescedBarriers::default();
        let mip0 = mk_tex(
            [0, 1, 0, 1, 0, 1],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        );
        let mip1 = mk_tex(
            [1, 1, 0, 1, 0, 1],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        );
        let slice1 = mk_tex(
            [0, 1, 1, 1, 0, 1],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        );
        cb.push_group(&[], &[], &[mip0, mip1]);
        cb.push_group(&[], &[], &[slice1]);
        assert_eq!(cb.batches.len(), 1, "disjoint mip/slice transitions must batch into 1 Barrier call");
        assert_eq!(cb.batches[0].textures.len(), 3);

        // A foldable follow-up on mip1 folds directly into mip1 while keeping mip0 and slice1 untouched.
        let mip1_copy = mk_tex(
            [1, 1, 0, 1, 0, 1],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            [SYNC_PIXEL_SHADING, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
        );
        cb.push_group(&[], &[], &[mip1_copy]);
        assert_eq!(cb.batches.len(), 1);
        assert_eq!(cb.batches[0].textures.len(), 3);
        assert_eq!(cb.batches[0].textures[1].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);

        // An overlapping range covering mips 0..2 MUST split into a second batch!
        let mips_01 = mk_tex(
            [0, 2, 0, 1, 0, 1],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        );
        cb.push_group(&[], &[], &[mips_01]);
        assert_eq!(cb.batches.len(), 2, "overlapping subresource range must split into a new batch");
        assert_eq!(cb.batches[1].textures.len(), 1);
        assert_eq!(cb.batches[1].textures[0].sub, [0, 2, 0, 1, 0, 1]);

        // Disjoint single-index subresources (e.g. legacy per-subresource transitions) also batch into 1 call.
        let mut cb_idx = CoalescedBarriers::default();
        let s0 = mk_tex(
            [0, 0, 0, 0, 0, 0],
            [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE],
            [SYNC_COPY, SYNC_PIXEL_SHADING],
            [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        );
        let s1 = mk_tex(
            [1, 0, 0, 0, 0, 0],
            [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE],
            [SYNC_COPY, SYNC_PIXEL_SHADING],
            [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        );
        cb_idx.push_group(&[], &[], &[s0]);
        cb_idx.push_group(&[], &[], &[s1]);
        assert_eq!(cb_idx.batches.len(), 1);
        assert_eq!(cb_idx.batches[0].textures.len(), 2);

        // WHOLE overlaps every single-index subresource -> splits into batch 2.
        let whole = mk_tex(
            WHOLE,
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        );
        cb_idx.push_group(&[], &[], &[whole]);
        assert_eq!(cb_idx.batches.len(), 2);
    }

    #[test]
    fn coalesced_barriers_bloom_filter_matches_linear_reference_bit_for_bit() {
        // Pure un-bloomed linear reference matching `CoalescedBarriers::push_group`.
        #[derive(Default)]
        struct RefBatch {
            globals: Vec<Global>,
            buffers: Vec<Buffer>,
            textures: Vec<Texture>,
        }
        fn ref_push(batches: &mut Vec<RefBatch>, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
            if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
                return;
            }
            let needs_split = batches.last().is_some_and(|cur| {
                textures.iter().enumerate().any(|(i, t)| {
                    cur.textures.iter().any(|prev| {
                        prev.resource == t.resource
                            && subresources_overlap(prev.sub, t.sub)
                            && (!can_peephole_fold_texture(prev, t)
                                || textures[..i].iter().any(|earlier| {
                                    earlier.resource == t.resource && subresources_overlap(earlier.sub, t.sub)
                                }))
                    })
                })
            });
            if batches.is_empty() || needs_split {
                batches.push(RefBatch::default());
            }
            {
                let cur = batches.last_mut().unwrap();
                for &g in globals {
                    if cur.globals.first() == Some(&FULL) {
                        continue;
                    }
                    if g == FULL {
                        cur.globals.clear();
                        cur.globals.push(FULL);
                        continue;
                    }
                    if cur.globals.iter().any(|prev| prev.subsumes(g)) {
                        continue;
                    }
                    cur.globals.retain(|prev| !g.subsumes(*prev));
                    cur.globals.push(g);
                }
                for &b in buffers {
                    merge_buffer_barrier(&mut cur.buffers, b);
                }
            }
            for &t in textures {
                let cur = batches.last_mut().unwrap();
                let mut fold_idx = None;
                let mut conflict = false;
                for (idx, prev) in cur.textures.iter().enumerate() {
                    if prev.resource == t.resource && subresources_overlap(prev.sub, t.sub) {
                        if fold_idx.is_none() && can_peephole_fold_texture(prev, &t) {
                            fold_idx = Some(idx);
                        } else {
                            conflict = true;
                            break;
                        }
                    }
                }
                if conflict {
                    let mut next = RefBatch::default();
                    next.textures.push(t);
                    batches.push(next);
                } else if let Some(idx) = fold_idx {
                    let existing = &mut cur.textures[idx];
                    existing.sync[1] = t.sync[1];
                    existing.access[1] = t.access[1];
                    existing.layout[1] = t.layout[1];
                } else {
                    cur.textures.push(t);
                }
            }
        }

        let mut cb = CoalescedBarriers::default();
        let mut ref_batches: Vec<RefBatch> = Vec::new();
        // Exercise 80 distinct + repeated buffers and textures (forcing bloom saturation & false positives)
        // across WHOLE, disjoint mip/slice ranges, overlapping ranges, and flat subresource indices.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let syncs = [SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING, SYNC_COPY, SYNC_RENDER_TARGET];
        let buf_accesses = [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE];
        let layouts = [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, LAYOUT_UNORDERED_ACCESS];
        let tex_accesses = [ACCESS_COMMON, ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS];
        let subs = [
            WHOLE,
            [0, 1, 0, 1, 0, 1],
            [1, 1, 0, 1, 0, 1],
            [0, 1, 1, 1, 0, 1],
            [0, 2, 0, 1, 0, 1],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ];

        for _step in 0..80 {
            let nb = (next_u64() % 5) as usize;
            let nt = (next_u64() % 5) as usize;
            let mut bufs = Vec::with_capacity(nb);
            for _ in 0..nb {
                let id = ((next_u64() % 24) + 1) as usize * 0x100;
                bufs.push(Buffer {
                    sync: [syncs[(next_u64() as usize) % 4], syncs[(next_u64() as usize) % 4]],
                    access: [buf_accesses[(next_u64() as usize) % 5], buf_accesses[(next_u64() as usize) % 5]],
                    resource: id as *mut core::ffi::c_void,
                    offset: 0,
                    size: u64::MAX,
                });
            }
            let mut texs = Vec::with_capacity(nt);
            for _ in 0..nt {
                let id = ((next_u64() % 18) + 1) as usize * 0x1000;
                let l0 = (next_u64() as usize) % layouts.len();
                let l1 = (next_u64() as usize) % layouts.len();
                texs.push(Texture {
                    sync: [syncs[(next_u64() as usize) % syncs.len()], syncs[(next_u64() as usize) % syncs.len()]],
                    access: [tex_accesses[l0], tex_accesses[l1]],
                    layout: [layouts[l0], layouts[l1]],
                    resource: id as *mut core::ffi::c_void,
                    sub: subs[(next_u64() as usize) % subs.len()],
                    flags: 0,
                });
            }
            let globs = if next_u64() % 7 == 0 {
                vec![Global {
                    sync: [syncs[(next_u64() as usize) % 4], syncs[(next_u64() as usize) % 4]],
                    access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                }]
            } else {
                Vec::new()
            };
            cb.push_group(&globs, &bufs, &texs);
            ref_push(&mut ref_batches, &globs, &bufs, &texs);
        }

        assert_eq!(cb.batches.len(), ref_batches.len());
        for (got, exp) in cb.batches.iter().zip(ref_batches.iter()) {
            assert_eq!(got.globals, exp.globals);
            assert_eq!(got.buffers.len(), exp.buffers.len());
            for (gb, eb) in got.buffers.iter().zip(exp.buffers.iter()) {
                assert_eq!((gb.resource, gb.sync, gb.access, gb.offset, gb.size), (eb.resource, eb.sync, eb.access, eb.offset, eb.size));
            }
            assert_eq!(got.textures.len(), exp.textures.len());
            for (gt, et) in got.textures.iter().zip(exp.textures.iter()) {
                assert_eq!((gt.resource, gt.sync, gt.access, gt.layout, gt.sub, gt.flags), (et.resource, et.sync, et.access, et.layout, et.sub, et.flags));
            }
        }
    }

    #[test]
    fn enhanced_buffer_cache_epoch_validation_and_slot_bounds() {
        for i in 0u64..128 {
            let slot = enhanced_cache_slot(0x1_0000_0000 + i * 0x1000, 0x400 + i * 16);
            assert!(slot < ENHANCED_BUF_CACHE_SLOTS);
        }
        assert!(enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x1000, 0x400, 7, [3, 4096]));
        // Rejects any mismatch in base, len, shadow::opened(), or regions::taken_now().
        assert!(!enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x2000, 0x400, 7, [3, 4096]));
        assert!(!enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x1000, 0x800, 7, [3, 4096]));
        assert!(!enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x1000, 0x400, 8, [3, 4096]));
        assert!(!enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x1000, 0x400, 7, [2, 4096]));
        assert!(!enhanced_cache_epoch_matches(0x1000, 0x400, 7, [3, 4096], 0x1000, 0x400, 7, [3, 2048]));
    }
}
