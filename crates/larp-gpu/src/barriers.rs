//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Buffer entries become global barriers, except for NONE syncs and
//! read pairs already covered by an adjacent full barrier. Texture
//! entries become barriers on host textures ([`Read::texture`]).
//! Empty batches record nothing. A buffer barrier's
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
//! - A texture in the alias pool's heap (`crate::poolheap`) that an entry
//!   takes out of the undefined layout with the discard flag, for shaders,
//!   is given zeros at that entry ([`taken`]): the host's discard leaves in
//!   it what the last member to use that memory wrote.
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
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_RENDER_TARGET_VIEW_DESC,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12DescriptorHeap,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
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
const SYNC_BUILD_RTAS: u32 = SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
const SYNC_COPY_RTAS: u32 = 0x100_0000;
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
const ACCESS_RTAS_READ: u32 = 0x4000;
const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_VIDEO_DECODE_READ: u32 = 0x2_0000;
const ACCESS_VIDEO_DECODE_WRITE: u32 = 0x4_0000;
const ACCESS_VIDEO_PROCESS_READ: u32 = 0x8_0000;
const ACCESS_VIDEO_PROCESS_WRITE: u32 = 0x10_0000;
const ACCESS_VIDEO_ENCODE_READ: u32 = 0x20_0000;
const ACCESS_VIDEO_ENCODE_WRITE: u32 = 0x40_0000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

// Buffer reads in the title mapping: vertex, constant, index, shader,
// indirect, copy and resolve source. Texture-only bits are not evidence
// of a buffer read. COMMON is zero and must be excluded on each side.
const PURE_READ_ACCESSES: u32 =
    0x1 | 0x2 | 0x4 | ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
pub(crate) const LAYOUT_RENDER_TARGET: u32 = 2;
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
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS;
const LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_QUEUE_COPY_SOURCE: u32 = 22;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = LAYOUT_DIRECT_QUEUE_COPY_SOURCE;
const LAYOUT_DIRECT_QUEUE_COPY_DEST: u32 = 23;
const LAYOUT_DIRECT_COPY_DEST: u32 = LAYOUT_DIRECT_QUEUE_COPY_DEST;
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
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | ACCESS_RESOLVE_SOURCE | 0x10000;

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
const LAYOUTS: [u32; 5] = [
    0x80 | 0x400 | 0x800 | 0x10,
    0x80 | 0x800 | 0x40 | ACCESS_RESOLVE_SOURCE | 0x10000,
    0x8,
    0x20 | 0x40,
    0x1000,
];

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
/// (`crate::host::HostList::stated_batch`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// Whether title `LAYOUT_SHADER_RESOURCE` barriers must be widened to
/// `LAYOUT_GENERIC_READ` + `ACCESS_COPY_SOURCE` + `SYNC_COPY`.
///
/// Always `true`: `dlssfg::dispatched` and `texture::alias` read shader-readable
/// title textures inside recorded lists where the texture's initial layout may
/// be established by a separate first-use transition list submitted ahead of
/// the list, so in-list bracketing cannot know the entry layout safely.
#[inline]
fn widen_srv_for_copy() -> bool {
    true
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
    let sync = if sync & SYNC_ALL != 0 || (sync == SYNC_NONE && access != ACCESS_NO_ACCESS) {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The after-side of a title texture entry on the host.
///
/// `SyncAfter = NONE` forbids even a copy of the subresource later in the
/// same `ExecuteCommandLists` call (Debug Layer ID 1417). Submission cuts can
/// separate lists, not commands already recorded in one list: for example,
/// [`title_groups`] records a depth-to-UAV twin copy *after* the title's
/// barrier, reading the original depth texture. Keep a defined destination
/// accessible to such work. Do not turn an UNDEFINED discard into an access.
/// Return the terminal bit separately: allowing an in-list copy must not
/// allow a later list to reuse this texture in the same execution scope.
fn after_side(layout: u32, access: u32, sync: u32, depth_unordered: bool, widen_srv: bool) -> ((u32, u32, u32), bool) {
    let (layout, access, sync) = side(layout, access, sync, depth_unordered, widen_srv);
    let terminal = sync == SYNC_NONE;
    let native = if layout != LAYOUT_UNDEFINED && terminal {
        (layout, ACCESS_COMMON, SYNC_ALL)
    } else {
        (layout, access, sync)
    };
    (native, terminal)
}

/// Whether the next list must start a new `ExecuteCommandLists` call (Debug
/// Layer ID 1417). Each entry names a host copy and its before/after NONE
/// sides; an ordinary access has neither. Compare the whole list against
/// the *previous* lists before adding any of its own accesses. Texture uses
/// need not specify a subresource, so the cut is conservative per host copy.
/// The new scope remembers every access, including a read with no barrier.
///
/// `named` names each host copy once (a list's uses are keyed by it, the
/// copy back's sources are listed once each): an entry found in the scope is
/// then a previous list's, so one pass can look and add together. One named
/// twice could only end a scope early, never miss an end.
pub(crate) fn scope_cut(
    scope: &mut std::collections::HashMap<usize, bool, impl std::hash::BuildHasher>,
    named: impl IntoIterator<Item = (usize, bool, bool), IntoIter: Clone>,
) -> bool {
    use std::collections::hash_map::Entry;
    let named = named.into_iter();
    debug_assert!(
        {
            let mut seen = std::collections::HashSet::new();
            named.clone().all(|(t, ..)| seen.insert(t))
        },
        "a list names a host copy twice"
    );
    for (t, before_none, after_none) in named.clone() {
        let ends = match scope.entry(t) {
            Entry::Occupied(mut previous) => {
                let ends = *previous.get() || before_none;
                *previous.get_mut() |= after_none;
                ends
            }
            Entry::Vacant(new) => {
                new.insert(after_none);
                false
            }
        };
        if ends {
            // The new scope holds this list's accesses alone: what this
            // pass added so far goes with the old one.
            scope.clear();
            for (t, _, after_none) in named {
                *scope.entry(t).or_insert(false) |= after_none;
            }
            return true;
        }
    }
    false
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
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// Whether `D3D12_BARRIER_SUBRESOURCE_RANGE` `sub` covers flattened
/// `subresource` on a texture of `shape = [mips, slices, planes]`.
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return false;
    };
    if subresource >= total {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let mip = subresource % mips;
    let slice = (subresource / mips) % slices;
    let plane = subresource / (mips * slices);
    mip >= sub[0]
        && mip < sub[0].saturating_add(sub[1])
        && slice >= sub[2]
        && slice < sub[2].saturating_add(sub[3])
        && plane >= sub[4]
        && plane < sub[4].saturating_add(sub[5])
}

/// The layout the last of the barrier entries `(sub, layout)`, in recording
/// order, that covers flattened `subresource` leaves it in: `None` where
/// none does.
pub(crate) fn stated_subresource_layout(
    shape: [u32; 3],
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let covering = entries.into_iter().filter(|&(sub, _)| subresource_in_range(shape, sub, subresource));
    covering.last().map(|(_, layout)| layout)
}

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    Some(stated_subresource_layout(shape, entries, subresource).unwrap_or(initial))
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
        if !holds(layout, access) {
            let [to, from] = around(&texture.texture, sub, layout, access);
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
/// [`ACCESS_COPY_DEST`], [`ACCESS_SHADER_RESOURCE`] or, for a compute
/// shader of the layer's that writes it, [`ACCESS_UNORDERED_ACCESS`]) and
/// back.
///
/// The entry barrier keeps its before-side conservative (`SYNC_ALL` /
/// `ACCESS_COMMON`, or `SYNC_NONE` / `ACCESS_NO_ACCESS` for `LAYOUT_UNDEFINED`)
/// so D3D12 Sequential Barriers containment holds behind preceding
/// `title_transition()` or widened title barriers that ended with `SYNC_ALL` in
/// the same `ExecuteCommandLists` scope. The exit barrier narrows its after-side
/// to [`layout_sync_access`]`(layout)`.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    around_raw(texture.as_raw(), sub, layout, access)
}

/// [`around`] for the host texture at `resource`, which the caller holds.
fn around_raw(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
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
        ACCESS_UNORDERED_ACCESS => (LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING),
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

/// What a compute shader of the layer's needs before it reads a title
/// texture that is in some layout ([`classify_compute_read`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadBracket {
    /// The layout holds the read: no change of layout.
    AlreadyReadable,
    /// The read needs another layout: the one the texture is in, to come
    /// back to, and the access the title has it in that layout for.
    Transition { before_layout: u32, before_access: u32 },
}

/// How a compute shader in a list of a direct queue can read a colour
/// texture that is in host layout `layout`. `None`: not at all, the caller
/// goes without the texture. That is no layout (UNDEFINED: the texture holds
/// nothing), the two depth layouts (a depth plane in use as one, no colour
/// texture's), the shading rate's, the other queues' and any unknown value.
/// (PRESENT is the common layout's other name.)
pub(crate) fn classify_compute_read(layout: u32) -> Option<ReadBracket> {
    if holds(layout, ACCESS_SHADER_RESOURCE) {
        return Some(ReadBracket::AlreadyReadable);
    }
    let before_access = match layout {
        LAYOUT_RENDER_TARGET => ACCESS_RENDER_TARGET,
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => ACCESS_UNORDERED_ACCESS,
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE => ACCESS_COPY_SOURCE,
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST => ACCESS_COPY_DEST,
        LAYOUT_RESOLVE_SOURCE => ACCESS_RESOLVE_SOURCE,
        LAYOUT_RESOLVE_DEST => ACCESS_RESOLVE_DEST,
        _ => return None,
    };
    Some(ReadBracket::Transition { before_layout: layout, before_access })
}

/// The two barriers around a dispatch of the layer's that reads the first
/// subresource of title texture `texture` through a shader resource view of
/// it alone, inside a list: `layout` is the layout that subresource has at
/// that point, which the second barrier puts back. The caller must know it
/// for certain: inside a title's list by that list's own barriers
/// (`HostList::own_layout_of`) or draws, in a list recorded at its
/// submission by the lists submitted ahead of it. A layout only submitted
/// lists stated is none of these while the list still records: a list not
/// submitted yet may leave it, and a barrier naming it is wrong on the card
/// and puts the texture back where it no longer was. For [`record_global`],
/// ahead of and behind the dispatch. `None` where the read cannot be had: a
/// layout [`classify_compute_read`] refuses, or a texture
/// [`takes_compute_read`] does.
///
/// A layout that holds the read gets its two barriers as well, which keep
/// it: the title's barrier into that layout ordered its writes against the
/// stages of its own that read the texture, which may be the pixel shaders
/// alone, and its next barrier out of it waits for those alone.
pub(crate) fn bracket_compute_read(texture: &crate::resource::HostTexture, layout: u32) -> Option<[Texture; 2]> {
    if !takes_compute_read(texture) {
        return None;
    }
    let sub = if texture.shape() == [1, 1, 1] { WHOLE } else { [0; 6] };
    compute_read_raw(texture.texture.as_raw(), sub, layout)
}

/// Whether a compute shader of the layer's may read title texture `texture`
/// in a layout that holds the read: not one made without shader access, nor
/// one of the layer's own (`HostTexture::rest`), which is in legacy states
/// and is moved by them (`HostList::uses`).
pub(crate) fn takes_compute_read(texture: &crate::resource::HostTexture) -> bool {
    const DENY_SHADER_RESOURCE: u32 = 0x8;
    texture.rest().is_none() && texture.flags() & DENY_SHADER_RESOURCE == 0
}

/// The global barriers ahead of and behind a dispatch of the layer's that
/// reads title textures in layouts that hold the read: what wrote them is
/// done and seen before the dispatch, and the dispatch before what follows.
/// They name no layout, so they are right whatever lists not submitted yet
/// do to the textures, as long as the layout each is in on the card holds
/// the read.
///
/// The read is named by its sync alone in the first: D3D12 takes no access
/// but any after any ([`Global::global_takes`]).
pub(crate) fn global_compute_read() -> [Global; 2] {
    [
        Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] },
        Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL], access: [ACCESS_SHADER_RESOURCE, ACCESS_COMMON] },
    ]
}

/// One `Barrier` call of the global barrier `global` (none for a pass that
/// reads no texture of the title's) and the texture barriers `textures` (none
/// is fine) into `list`.
pub(crate) fn record_global(list: &HostList, global: Option<&Global>, textures: &[Texture]) {
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    other_barrier(list);
    record_global_on(&list.list7, global, textures);
}

/// [`record_global`] into a list of the layer's own, which no title list
/// answers for.
pub(crate) fn record_global_on(list7: &ID3D12GraphicsCommandList7, global: Option<&Global>, textures: &[Texture]) {
    record(list7, global.map_or(&[], std::slice::from_ref), &[], textures);
}

/// [`bracket_compute_read`] for the subresources `sub` of the host texture
/// at `resource`, which the caller holds.
pub(crate) fn compute_read_raw(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32) -> Option<[Texture; 2]> {
    let (read_in, held) = match classify_compute_read(layout)? {
        // (Any access the layout holds: in the common one that is a write
        // too.)
        ReadBracket::AlreadyReadable => (layout, ACCESS_COMMON),
        ReadBracket::Transition { before_access, .. } => (LAYOUT_SHADER_RESOURCE, before_access),
    };
    let there = Texture {
        sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
        access: [held, ACCESS_SHADER_RESOURCE],
        layout: [layout, read_in],
        resource,
        sub,
        flags: 0,
    };
    let swap = |[before, after]: [u32; 2]| [after, before];
    let back = Texture { sync: swap(there.sync), access: swap(there.access), layout: swap(there.layout), ..there };
    Some([there, back])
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

/// Same-layout `COMMON -> COMMON` Enhanced barrier ordering a `COPY_DEST`
/// write to `texture` ahead of subsequent reads (e.g., `texture::alias`).
pub(crate) fn copy_dest_to_common(texture: &ID3D12Resource) -> Texture {
    Texture {
        sync: [SYNC_COPY, SYNC_ALL],
        access: [ACCESS_COPY_DEST, ACCESS_COMMON],
        layout: [LAYOUT_COMMON, LAYOUT_COMMON],
        resource: texture.as_raw(),
        sub: WHOLE,
        flags: 0,
    }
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

/// Per-command-list Enhanced Barriers Sequential Barriers containment tracker.
///
/// Keyed by `(list7_raw, buffer_raw)` so containment always follows exact GPU
/// execution order within each command list — immune to out-of-order parallel
/// recording or deferred/prelude barrier lists submitted ahead of an already
/// recorded list in the same `ExecuteCommandLists` call:
/// - The **first** barrier touching `buffer` inside a command list widens ONLY
///   its before-side to `(SYNC_ALL, BUFFER_ACCESS_MASK)` (guaranteeing D3D12
///   Sequential Barriers containment behind any preceding list in the same
///   `ExecuteCommandLists`, regardless of CPU recording order), while keeping
///   its after-side `(SyncAfter, AccessAfter)` narrow.
/// - Every **subsequent** barrier touching `buffer` in the **same** command
///   list checks only that list's own recorded `(prev_sync, prev_access)` in
///   exact execution order and widens `before` ONLY when required, preserving
///   narrow `before` and `after` scopes throughout the list.
const BUFFER_CONTAINMENT_SHARDS: usize = 16;
const BUFFER_CONTAINMENT_LIST_CAP: usize = 64;

struct ListBufferState {
    list_raw: usize,
    buffers: Vec<(usize, u32, u32)>,
}

struct BufferContainmentTracker {
    shards: [std::sync::Mutex<Vec<ListBufferState>>; BUFFER_CONTAINMENT_SHARDS],
    /// Per-shard 64-bit bloom mask of active `list_raw` pointers so
    /// `clear_list_buffers` fast-returns without acquiring any mutex for lists
    /// that never recorded a `D3D12_BUFFER_BARRIER`.
    bloom: [std::sync::atomic::AtomicU64; BUFFER_CONTAINMENT_SHARDS],
}

impl BufferContainmentTracker {
    const fn new() -> Self {
        Self {
            shards: [const { std::sync::Mutex::new(Vec::new()) }; BUFFER_CONTAINMENT_SHARDS],
            bloom: [const { std::sync::atomic::AtomicU64::new(0) }; BUFFER_CONTAINMENT_SHARDS],
        }
    }

    #[inline]
    fn shard_idx(list_raw: usize) -> usize {
        ((list_raw >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> (usize::BITS - 4))
            & (BUFFER_CONTAINMENT_SHARDS - 1)
    }

    #[inline]
    fn bloom_bit(list_raw: usize) -> u64 {
        let h = (list_raw >> 6).wrapping_mul(0x517C_C1B7_2722_0A95usize);
        1u64 << ((h >> (usize::BITS - 6)) & 63)
    }

    fn contain_and_update(&self, list_raw: usize, mut b: Buffer) -> Buffer {
        let raw = b.resource as usize;
        let idx = Self::shard_idx(list_raw);
        let mut shard = self.shards[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let state = if let Some(pos) = shard.iter().position(|e| e.list_raw == list_raw) {
            &mut shard[pos]
        } else {
            if shard.len() >= BUFFER_CONTAINMENT_LIST_CAP {
                shard.remove(0);
            }
            shard.push(ListBufferState { list_raw, buffers: Vec::new() });
            self.bloom[idx].fetch_or(Self::bloom_bit(list_raw), std::sync::atomic::Ordering::Release);
            shard.last_mut().unwrap()
        };
        if let Some(entry) = state.buffers.iter_mut().find(|e| e.0 == raw) {
            let (prev_sync, prev_access) = (entry.1, entry.2);
            if !sync_covers(b.sync[0], prev_sync) || !access_covers(b.access[0], prev_access) {
                b.sync[0] = union_sync(b.sync[0], prev_sync);
                b.access[0] = union_buffer_access(b.access[0], prev_access);
                if b.access[0] == BUFFER_ACCESS_MASK {
                    b.sync[0] = SYNC_ALL;
                }
            }
            entry.1 = b.sync[1];
            entry.2 = b.access[1];
        } else {
            // First barrier for `raw` in this command list: conservatively cover
            // any prior list's `SyncAfter` / `AccessAfter` in the same ECL while
            // keeping this barrier's after-side narrow.
            b.sync[0] = SYNC_ALL;
            b.access[0] = BUFFER_ACCESS_MASK;
            state.buffers.push((raw, b.sync[1], b.access[1]));
        }
        b
    }

    #[inline]
    fn maybe_has_list(&self, list_raw: usize) -> bool {
        let idx = Self::shard_idx(list_raw);
        (self.bloom[idx].load(std::sync::atomic::Ordering::Acquire) & Self::bloom_bit(list_raw)) != 0
    }

    fn clear_list(&self, list_raw: usize) {
        let idx = Self::shard_idx(list_raw);
        if (self.bloom[idx].load(std::sync::atomic::Ordering::Acquire) & Self::bloom_bit(list_raw)) == 0 {
            return;
        }
        let mut shard = self.shards[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = shard.iter().position(|e| e.list_raw == list_raw) {
            shard.swap_remove(pos);
            let mask = shard.iter().fold(0u64, |m, e| m | Self::bloom_bit(e.list_raw));
            self.bloom[idx].store(mask, std::sync::atomic::Ordering::Release);
        }
    }
}

static BUFFER_CONTAINMENT: BufferContainmentTracker = BufferContainmentTracker::new();

/// Lock-free conservative check for whether `list7` has any entry in
/// [`BUFFER_CONTAINMENT`].
#[inline]
pub(crate) fn has_list_buffers(list7: &ID3D12GraphicsCommandList7) -> bool {
    BUFFER_CONTAINMENT.maybe_has_list(list7.as_raw() as usize)
}

/// Clears per-list buffer containment tracking for `list7` once it closes or
/// resets so a reused command list begins with a clean state.
pub(crate) fn clear_list_buffers(list7: &ID3D12GraphicsCommandList7) {
    BUFFER_CONTAINMENT.clear_list(list7.as_raw() as usize);
}

/// Applies [`BUFFER_CONTAINMENT`] across `barriers` for `list7` without heap
/// allocation for slices up to 16 entries, invoking `f` with the contained slice.
#[inline]
fn with_contained_buffers<R>(
    list7: &ID3D12GraphicsCommandList7,
    barriers: &[Buffer],
    f: impl FnOnce(&[Buffer]) -> R,
) -> R {
    if barriers.is_empty() {
        return f(&[]);
    }
    let list_raw = list7.as_raw() as usize;
    const STACK: usize = 16;
    if barriers.len() <= STACK {
        let mut buf = [barriers[0]; STACK];
        for (dst, &src) in buf.iter_mut().zip(barriers.iter()) {
            *dst = BUFFER_CONTAINMENT.contain_and_update(list_raw, src);
        }
        f(&buf[..barriers.len()])
    } else {
        let contained: Vec<Buffer> = barriers
            .iter()
            .map(|&src| BUFFER_CONTAINMENT.contain_and_update(list_raw, src))
            .collect();
        f(&contained)
    }
}

/// One `Barrier` call of the buffer barriers `barriers` into `list`'s `list7`,
/// marking `list` so `clear_list_buffers` runs on close/reset.
pub(crate) fn record_buffers_on(list: &HostList, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    list.note_buffer_barriers();
    record_buffers_7(&list.list7, barriers);
}

/// One `Barrier` call of the buffer barriers `barriers` into `list7` (nothing
/// for none).
pub(crate) fn record_buffers_7(list7: &ID3D12GraphicsCommandList7, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    with_contained_buffers(list7, barriers, |contained| {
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
    /// DirectX-Specs, Enhanced Barriers, "Single-Queue Simultaneous Access":
    /// buffers have no layout and concurrent reads need no ordering. But
    /// "Access Transitions" and "Sequential Barriers" permit a read pair
    /// to extend a previous write's visibility or execution dependency.
    /// An adjacent ALL/COMMON -> ALL/COMMON already covers both.
    fn buffer_reads(self) -> bool {
        self.known()
            && !self.sync.contains(&SYNC_NONE)
            && !self.orders_indirect()
            && self.access.iter().all(|&a| a != ACCESS_COMMON && a & !PURE_READ_ACCESSES == 0)
    }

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
    (ACCESS_RESOLVE_SOURCE, "RESOLVE_SOURCE"),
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
/// raw `*const HostTexture`, subresource range, host layout after, whether
/// the title writes it (or the layer zeroes it) in that layout, whether
/// `SyncBefore == NONE`, and whether `SyncAfter == NONE` (terminal for scope
/// splitting).
pub(crate) type StatedEntry = (
    *const std::sync::Arc<crate::resource::HostTexture>,
    *const crate::resource::HostTexture,
    [u32; 6],
    u32,
    bool,
    bool,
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
    #[cfg(feature = "diagnostics")]
    rar: u32,
    #[cfg(feature = "diagnostics")]
    split_begins: u32,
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
    /// The places in `textures` of the entries whose texture is
    /// [`Taken::Cleared`]: each is recorded first as a barrier to
    /// RENDER_TARGET, its subresources cleared to zero, then taken on to the
    /// layout the title named ([`title_groups`]).
    zeroed: Vec<usize>,
    /// As `zeroed`, of those that are [`Taken::Copied`]: recorded as the
    /// title states them, the zeros copied in behind ([`copied_batch`]).
    copied: Vec<usize>,
    /// The call is on a direct list, the only kind a target can be cleared
    /// on.
    direct: bool,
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
fn read(count: u32, groups: *const u8, read: &mut Read, after_full: bool) {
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
    read.zeroed.clear();
    read.copied.clear();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
        read.rar = 0;
        read.split_begins = 0;
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep_normalized(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        // A texture group can insert twin copies ahead of this batch.
        let covered = after_full && groups.iter().all(|group| group.kind == GROUP_BUFFER);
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
                        read.take_buffer(r.resource, g, covered);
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
        let mut before = side(r.layout[0], r.access[0], r.sync[0], depth_unordered, widen_srv);
        let (mut after, terminal) = after_side(r.layout[1], r.access[1], r.sync[1], depth_unordered, widen_srv);
        let copy_arc_ptr = std::ptr::from_ref(copy);
        let copy_ptr = std::sync::Arc::as_ptr(copy);
        if let Some(twin) = twin {
            let colour_asked = twin.colour_asked();
            let plane_asked = twin.plane.is_some() && twin.plane_asked();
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
                    // synchronize; emit a targeted UAV barrier only when the
                    // plane was actually bound as a UAV.
                    if plane_asked
                        && !self.twin_uavs.iter().any(|t| std::sync::Arc::ptr_eq(t, twin))
                    {
                        self.twin_uavs.push(twin.clone());
                    }
                    // Gate `TwinIn` on `twin.colour_asked()` (matching `twin_out`
                    // and `resource.rs`): if `twin.colour` was never handed out
                    // as a UAV, skip the depth->twin copy (we still step down
                    // `SyncAfter` when needed for Sequential Barriers containment).
                    if colour_asked {
                        self.twins.push((true, copy_arc_ptr, twin.clone(), r.sub, after.2));
                    } else if after.2 != SYNC_NONE && after.2 != SYNC_COPY {
                        // Step `depth.texture`'s `SyncAfter` down to `SYNC_COPY`
                        // so subsequent `TwinOut`/`UavBarrier` exits always satisfy
                        // Sequential Barriers containment even without a copy.
                        after.0 = LAYOUT_COMMON;
                        after.1 = ACCESS_COMMON;
                        after.2 = SYNC_COPY;
                    }
                }
                TwinAction::TwinOut => {
                    if colour_asked || plane_asked {
                        self.twins.push((false, copy_arc_ptr, twin.clone(), r.sub, 0));
                    }
                }
                TwinAction::UavBarrier => {
                    if (colour_asked || plane_asked)
                        && !self.twin_uavs.iter().any(|t| std::sync::Arc::ptr_eq(t, twin))
                    {
                        self.twin_uavs.push(twin.clone());
                    }
                }
            }
        }
        let mut zeros = false;
        // (Only an entry out of the undefined layout takes a texture into
        // use: the others cost no query of the resource.)
        if self.direct && r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED && copy.pooled() {
            // SAFETY: a plain query on a live resource.
            let desc = unsafe { copy.texture.GetDesc() };
            if let Some(taken) = taken(r.layout, r.flags, desc.Flags, desc.Format.0 as u32, desc.SampleDesc.Count) {
                note_taken(taken);
                let list = match taken {
                    Taken::Cleared => Some(&mut self.zeroed),
                    Taken::Copied => Some(&mut self.copied),
                    _ => None,
                };
                zeros = list.is_some();
                list.into_iter().for_each(|list| list.push(self.textures.len()));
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
        self.stated.push((
            copy_arc_ptr,
            copy_ptr,
            r.sub,
            after.0,
            zeros || written_layout(r.layout[1]),
            before.2 == SYNC_NONE,
            terminal,
        ));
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
        if (g.sync[1] & (SYNC_EXECUTE_INDIRECT | SYNC_RAYTRACING) != 0)
            || (g.access[1] & (ACCESS_INDIRECT_ARGUMENT | ACCESS_INDEX_BUFFER) != 0)
        {
            g.sync[1] |= SYNC_COMPUTE_SHADING;
        }
        if g.access[1]
            & (ACCESS_INDIRECT_ARGUMENT | ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER | ACCESS_CONSTANT_BUFFER)
            != 0
        {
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
        // Windows never maps user-mode objects below 64 KiB (0x10000); reject
        // null/sentinel handles and synthetic test handles before dereferencing.
        if resource < 0x10000 {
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

    /// Enhanced Barriers, "Split Barriers": a begin and its end must
    /// match. At record time we cannot rule out an end in this execution
    /// scope. A global cannot carry SYNC_SPLIT (no resource for the driver
    /// to track). Both halves are outside SYNC_IMAGE and go through
    /// the FULL fallback, even for read pairs.
    fn take_buffer(&mut self, resource: usize, g: Global, covered: bool) {
        if covered && g.buffer_reads() {
            #[cfg(feature = "diagnostics")]
            {
                self.rar += 1;
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        if g.sync[1] == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_SPLIT.0 as u32 {
            self.split_begins += 1;
        }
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
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}, covered reads {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1] + read.rar,
        read.dropped[0],
        read.dropped[1],
        read.rar,
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

const RT_STAGES: u32 = SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING;
const RT_WRITES: u32 = ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS;

/// Bound the linear hazard scans between RT barriers to 4 KiB of address pairs
/// (256 ranges = 128 disjoint BLAS builds per batch).
pub(crate) const MAX_RT_RANGES: usize = 256;

fn rt_post_global(is_compute_list: bool) -> Global {
    let shading = if is_compute_list { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    Global {
        sync: [RT_STAGES, shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY],
        // BUILD_RTAS and COPY_RTAS both require RTAS_WRITE on their side of the barrier.
        access: [RT_WRITES, RT_WRITES | ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
    }
}

// One recording thread owns the command stream. With batching enabled, the
// relaxed flag avoids taking the mutex on empty draws, dispatches and copies.
// The default-off path returns before reading it. The mutex protects storage,
// never a D3D12 call.
#[derive(Default)]
pub(crate) struct Pending {
    enabled: bool,
    active: std::sync::atomic::AtomicBool,
    batch: std::sync::Mutex<RtBatch>,
}

#[derive(Default)]
struct RtBatch {
    ranges: Vec<(u64, u64)>,
    top: bool,
    /// Deferred post-build Enhanced `D3D12_BUFFER_BARRIER`s for `ScratchOnly`
    /// and `ScratchAndRead` title shadows, emitted together with `record_rt_after`
    /// in a single `Barrier()` call while preserving explicit non-zero
    /// `BUFFER_ACCESS_MASK` for NVIDIA Blackwell 610.74.
    enh_buffers: Vec<Buffer>,
    /// True when the enhanced target list overflowed `MAX_TARGETED_UAV_BARRIERS`
    /// so `record_rt_after` widens its global barrier to `[RT_STAGES, SYNC_ALL]`.
    enh_overflow: bool,
}

/// PCI vendor ID for NVIDIA adapters (`DXGI_ADAPTER_DESC1::VendorId`).
const VENDOR_NVIDIA: u32 = 0x10de;

/// Resolves whether deferred RT barriers are enabled given the parsed
/// `LARP_D3D12_DEFERRED_RT_BARRIERS` switch, PCI vendor ID, and Wine flag:
/// default ON on native Windows NVIDIA (`vendor == VENDOR_NVIDIA && !on_wine`),
/// opt-in on AMD, Intel, unknown adapters, and Wine/Proton.
fn deferred_rt_barriers_enabled(asked: Option<bool>, vendor: u32, on_wine: bool) -> bool {
    asked.unwrap_or(vendor == VENDOR_NVIDIA && !on_wine)
}

#[cfg(test)]
fn deferred_rt_barriers_for(
    value: Option<&std::ffi::OsStr>,
    vendor: u32,
    on_wine: bool,
) -> bool {
    deferred_rt_barriers_enabled(
        larp_core::switch::asked_in("LARP_D3D12_DEFERRED_RT_BARRIERS", value),
        vendor,
        on_wine,
    )
}

impl Pending {
    /// Resolve `LARP_D3D12_DEFERRED_RT_BARRIERS` once (default ON on native
    /// Windows NVIDIA; opt-in on AMD/Intel/Wine; `=0` disables everywhere),
    /// then store the answer on each host list so disabled lists never read an
    /// atomic in draw/dispatch/copy/wait hot paths.
    pub(crate) fn from_switch() -> Self {
        static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let asked = *ASKED.get_or_init(|| larp_core::switch::asked("LARP_D3D12_DEFERRED_RT_BARRIERS"));
        let enabled = deferred_rt_barriers_enabled(
            asked,
            crate::host::host_vendor(),
            crate::host::on_wine(),
        );
        Self::with_deferred(enabled)
    }

    pub(crate) fn with_deferred(enabled: bool) -> Self {
        Self { enabled, ..Self::default() }
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RtBatch> {
        self.batch.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Discard any unemitted RT ordering before the list is reset.
    pub(crate) fn clear(&self) {
        if !self.enabled {
            return;
        }
        if self.active.load(std::sync::atomic::Ordering::Relaxed) {
            let mut batch = self.lock();
            self.active.store(false, std::sync::atomic::Ordering::Relaxed);
            batch.ranges.clear();
            batch.enh_buffers.clear();
            batch.enh_overflow = false;
        }
    }
}

/// Order a build or copy when deferred RT batching is enabled: reserve its
/// post barrier so adjacent same-level operations with disjoint scratch, AS
/// and pool ranges can share it. When disabled, this is a no-op and callers
/// record legacy UAV barriers directly.
pub(crate) fn begin_rt(list: &HostList, top: bool, ranges: impl Iterator<Item = (u64, u64)> + Clone) {
    let pending = &list.pending_barriers;
    if !pending.enabled {
        return;
    }
    if pending.active.load(std::sync::atomic::Ordering::Relaxed) {
        let mut batch = pending.lock();
        let room = MAX_RT_RANGES - batch.ranges.len();
        if pending.active.load(std::sync::atomic::Ordering::Relaxed)
            && batch.top == top
            && room != 0
            && ranges.clone().enumerate().all(|(i, r)| {
                i < room && !batch.ranges.iter().any(|&old| crate::rt::ranges_overlap(r, old))
            })
        {
            batch.ranges.extend(ranges);
            return;
        }
    }
    flush(list);
    rt_before(list);
    let mut batch = pending.lock();
    batch.top = top;
    batch.ranges.clear();
    // A single large build run can exceed the limit. A full batch always
    // flushes before the next run, so no later check relies on the omitted tail.
    batch.ranges.extend(ranges.take(MAX_RT_RANGES));
    pending.active.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Records deferred post-build Enhanced `D3D12_BUFFER_BARRIER`s (`ScratchOnly` /
/// `ScratchAndRead` title shadows) or an overflow flag onto the active deferred
/// RT batch so [`flush`] emits them together with [`record_rt_after`] in one
/// `Barrier()` call (preserving explicit non-zero `BUFFER_ACCESS_MASK`).
pub(crate) fn defer_rt_post_buffers(list: &HostList, buffers: &[Buffer], overflow: bool) {
    let pending = &list.pending_barriers;
    if !pending.enabled {
        return;
    }
    if !overflow && buffers.is_empty() {
        return;
    }
    let mut batch = pending.lock();
    if overflow {
        batch.enh_overflow = true;
        batch.enh_buffers.clear();
    } else if !batch.enh_overflow {
        for &b in buffers {
            merge_buffer_barrier(&mut batch.enh_buffers, b);
        }
    }
    pending.active.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Narrow mid-batch global barrier between two `BuildRaytracingAccelerationStructure`
/// calls in the same batch (overlapping scratch/dest or BLAS -> TLAS): orders
/// RTAS/scratch writes against subsequent RTAS builds without stalling graphics,
/// pixel, compute, or copy stages.
#[inline]
pub(crate) fn rt_build_overlap_global() -> Global {
    Global {
        sync: [SYNC_BUILD_RTAS, SYNC_BUILD_RTAS],
        access: [RT_WRITES, RT_WRITES | ACCESS_RTAS_READ],
    }
}

/// Records [`rt_build_overlap_global`] between two `BuildRTAS` calls in a
/// deferred RT batch.
pub(crate) fn rt_build_overlap(list: &HostList) {
    list.ensure_open();
    list.noted_barrier();
    record(&list.list7, &[rt_build_overlap_global()], &[], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_RT_BEFORE);
}

/// Also used before an RT build batch when prior shaders/copies may have written
/// inputs or read reused positions.
pub(crate) fn rt_before(list: &HostList) {
    let shading = if list.compute_list { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    let g = Global {
        // Earlier shaders may still read the positions being overwritten.
        sync: [SYNC_BUILD_RTAS | SYNC_COPY_RTAS | shading | SYNC_COPY, RT_STAGES],
        access: [
            RT_WRITES | ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_COPY_DEST,
            RT_WRITES | ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE,
        ],
    };
    list.ensure_open();
    list.noted_barrier();
    record(&list.list7, &[g], &[], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_RT_BEFORE);
}

/// Order prior writes to the instance array and atomic counters before reuse.
pub(crate) fn instance_wait(list: &HostList) {
    let g = Global {
        sync: [SYNC_COMPUTE_SHADING; 2],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS],
    };
    list.ensure_open();
    list.noted_barrier();
    record(&list.list7, &[g], &[], &[]);
}

/// Drain any pending RT ordering before graphics, compute, copies, another barrier or Close.
#[inline]
pub(crate) fn flush(list: &HostList) {
    if !list.pending_barriers.enabled {
        return;
    }
    if list.pending_barriers.active.load(std::sync::atomic::Ordering::Relaxed) {
        emit_pending_rt(list);
    }
}

fn emit_pending_rt(list: &HostList) {
    let pending = &list.pending_barriers;
    let (enh_buffers, enh_overflow) = {
        let mut batch = pending.lock();
        if !pending.active.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        batch.ranges.clear();
        let overflow = std::mem::replace(&mut batch.enh_overflow, false);
        let buffers = std::mem::take(&mut batch.enh_buffers);
        (buffers, overflow)
    };
    record_rt_after(list, &enh_buffers, enh_overflow);
}

fn record_rt_after(list: &HostList, enh_buffers: &[Buffer], enh_overflow: bool) {
    list.ensure_open();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_RT_AFTER);
    if enh_overflow {
        // Overflow fallback subsumes both `rt_post_global` and every enhanced
        // title scratch shadow's post-build transition to `SYNC_ALL`.
        let g = Global {
            sync: [RT_STAGES, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        record(&list.list7, &[g], &[], &[]);
    } else {
        if !enh_buffers.is_empty() {
            list.note_buffer_barriers();
        }
        record(&list.list7, &[rt_post_global(list.compute_list)], enh_buffers, &[]);
    }
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// The window visibility list and draw arguments must be visible to later work on this queue.
    WindowVisibility,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before a copy of a ray-tracing structure (`crate::rt` `copied`, a
    /// compaction or a clone).
    StructureCopyBefore,
    /// After a copy of a ray-tracing structure.
    StructureCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// After `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`): orders
    /// its compute UAV writes before later work on this queue (refs #3622).
    pub(crate) fn after_compute(hash: &str) -> Option<Self> {
        (hash == "a1f6cdf8874960a9").then_some(Self::WindowVisibility)
    }

    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before a structure copy: the builds and copies of structures that
    ///   wrote its source before; the copy's read after.
    /// - After a structure copy: its write, and earlier builds, before;
    ///   anything after.
    ///
    /// The two structure waits name the copy's own sync. vkd3d-proton turns
    /// that into Vulkan's acceleration-structure copy stage, which a UAV
    /// barrier on the structure does not reach (see `crate::rt` `copied`).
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
            Wait::WindowVisibility => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            Wait::StructureCopyBefore => Global {
                sync: [SYNC_BUILD_RTAS | SYNC_COPY_RTAS, SYNC_COPY_RTAS],
                access: [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ],
            },
            Wait::StructureCopyAfter => Global {
                sync: [SYNC_COPY_RTAS | SYNC_BUILD_RTAS, SYNC_ALL],
                access: [ACCESS_RTAS_WRITE, ACCESS_COMMON],
            },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::WindowVisibility => "after the window visibility dispatch",
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::StructureCopyBefore => "before a copy of a ray-tracing structure",
            Wait::StructureCopyAfter => "after a copy of a ray-tracing structure",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::WindowVisibility => stats::SITE_WINDOW_VISIBILITY,
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::StructureCopyBefore => stats::SITE_STRUCTURE_COPY_BEFORE,
            Wait::StructureCopyAfter => stats::SITE_STRUCTURE_COPY_AFTER,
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
            // A full global barrier (`SYNC_ALL/COMMON -> SYNC_ALL/COMMON`)
            // completely subsumes every buffer barrier in the same batch while
            // staying a `D3D12_GLOBAL_BARRIER` (preserving Blackwell 610.74's
            // non-zero access mask invariant on `D3D12_BUFFER_BARRIER`).
            self.buffers.clear();
            self.buf_bloom = 0;
            return;
        }
        if self.globals.iter().any(|prev| prev.subsumes(g)) {
            return;
        }
        self.globals.retain(|prev| !g.subsumes(*prev));
        self.globals.push(g);
    }

    fn push_buffer(&mut self, b: Buffer) {
        if self.globals.first() == Some(&FULL) {
            return;
        }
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
    pub(crate) const fn new() -> Self {
        Self { batches: Vec::new() }
    }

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

    /// Whether any deferred batch in `self` carries a buffer barrier.
    pub(crate) fn has_buffers(&self) -> bool {
        self.batches.iter().any(|b| !b.buffers.is_empty())
    }

    /// Whether any deferred batch in `self` carries a texture layout/sync barrier.
    pub(crate) fn has_textures(&self) -> bool {
        self.batches.iter().any(|b| !b.textures.is_empty())
    }

    /// Whether the final recorded batch of `self` carries a `FULL` global barrier
    /// (`SYNC_ALL/ACCESS_COMMON -> SYNC_ALL/ACCESS_COMMON`).
    pub(crate) fn ends_with_full_global(&self) -> bool {
        self.batches.last().is_some_and(|b| b.globals.first() == Some(&FULL))
    }

    /// Clones one `ID3D12Resource` COM reference for every unique non-null buffer
    /// or texture resource named by `self`, keeping them alive when carried
    /// across submissions.
    ///
    /// # Safety
    /// Every non-null `resource` pointer in `self` must currently point to a live
    /// `ID3D12Resource` COM object.
    pub(crate) unsafe fn clone_referenced_resources(&self, out: &mut Vec<ID3D12Resource>) {
        let mut seen: Vec<usize> = Vec::new();
        let mut push_raw = |raw: *mut core::ffi::c_void| {
            if raw.is_null() {
                return;
            }
            let key = raw as usize;
            if seen.contains(&key) {
                return;
            }
            seen.push(key);
            // SAFETY: caller guarantees `raw` is a live `ID3D12Resource*`.
            if let Some(res) = unsafe { ID3D12Resource::from_raw_borrowed(&raw) } {
                out.push(res.clone());
            }
        };
        for batch in &self.batches {
            for b in &batch.buffers {
                push_raw(b.resource);
            }
            for t in &batch.textures {
                push_raw(t.resource);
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
    // The clamp already consumed the dispatch barrier before binding.
    // Its indirect read has no need for the deferred graphics scope.
    if wait != Wait::ClampAfter {
        flush(list);
    }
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

/// The title's compute program that sums the auto-exposure histograms: 15 groups adding
/// with atomics into two 1024-byte buffers (256 bins each).
pub(crate) const EXPOSURE_SUMS: &str = "214cae4f6e1ef745";

/// The program dispatched right before [`EXPOSURE_SUMS`] (one group), which writes the same
/// two buffers: by its size and views, the one that clears the bins the other adds into.
/// Named for the record; the wait is by [`EXPOSURE_SUMS`] alone, so it also holds where the
/// two are recorded into different lists.
#[allow(dead_code)]
pub(crate) const EXPOSURE_CLEARS: &str = "d511f57ab09c0a90";

/// The wait ahead of a dispatch of [`EXPOSURE_SUMS`]: compute work that stores through
/// unordered access is done before compute work that reads or stores through it starts.
/// What a UAV barrier of no one resource says, for the compute stage only: nothing of
/// draws, copies or indirect arguments waits (the title's barriers order those), and no
/// texture's layout is named.
pub(crate) const EXPOSURE_WAIT: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
    access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
};

/// `LARP_EXPOSURE_WAIT` as asked: `1` on, `0` off, unset by the host ([`exposure_waits`]).
fn exposure_wait_asked() -> Option<bool> {
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| larp_core::switch::word("LARP_EXPOSURE_WAIT", &["0", "1"]).map(|w| w == "1"))
}

/// Whether a dispatch of the compute program `hash` gets [`EXPOSURE_WAIT`] ahead of it:
/// [`EXPOSURE_SUMS`] only, on an Intel adapter (`intel`: `crate::host::is_intel_vendor`,
/// under Windows and under Wine alike) unless `LARP_EXPOSURE_WAIT` (`asked`) says
/// otherwise. On any other host with the variable unset: never.
fn exposure_waits(asked: Option<bool>, intel: bool, hash: &str) -> bool {
    asked.unwrap_or(intel) && hash.eq_ignore_ascii_case(EXPOSURE_SUMS)
}

/// The title's compute program that meters the exposure from the histograms' sums.
pub(crate) const EXPOSURE_METERS: &str = "e622b718b6d9b057";

/// The wait ahead of a dispatch of [`EXPOSURE_SUMS`] or [`EXPOSURE_METERS`] on an Intel card
/// under Windows: everything recorded before is done, and what it stored is seen, before
/// compute work starts. The title's own barrier there names shader-resource access before
/// it, which does not wait for the stores through unordered access just made. From
/// MaxiMaster3557's cnf-larp-arc-b580 (`0b2cc70e`), which records it on every host.
pub(crate) const EXPOSURE_FLUSH: Global =
    Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };

/// Whether a dispatch of the compute program `hash` gets [`EXPOSURE_FLUSH`] ahead of it:
/// the two exposure programs, on an Intel card under Windows (`intel_windows`:
/// `crate::host::is_intel`) unless `LARP_EXPOSURE_WAIT` (`asked`) says otherwise. The B580
/// that ran over 40 minutes without losing its device (#2246) had this wait and
/// [`EXPOSURE_WAIT`] both; under Wine (ANV) [`EXPOSURE_WAIT`] alone is what was measured.
fn exposure_flushes(asked: Option<bool>, intel_windows: bool, hash: &str) -> bool {
    asked.unwrap_or(intel_windows)
        && (hash.eq_ignore_ascii_case(EXPOSURE_SUMS) || hash.eq_ignore_ascii_case(EXPOSURE_METERS))
}

/// Ahead of a dispatch of the compute program `hash` on `list`: [`EXPOSURE_FLUSH`] where
/// [`exposure_flushes`] says so, nothing otherwise.
fn exposure_flush(list: &HostList, hash: &str) {
    // Not on Alchemist: two full drains a frame there for a B580 workaround (Arc VI `0801749`).
    if !exposure_flushes(exposure_wait_asked(), crate::host::is_intel() && !crate::host::is_intel_xe_hpg(), hash) {
        return;
    }
    list.ensure_open();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| format!("wait (ours, before an exposure dispatch): global {}", EXPOSURE_FLUSH.text()));
        other_barrier(list);
    }
    #[cfg(not(feature = "diagnostics"))]
    list.note_program(|| "layer: wait before an exposure dispatch (LARP_EXPOSURE_WAIT)".to_owned());
    record(&list.list7, &[EXPOSURE_FLUSH], &[], &[]);
}

/// Ahead of a dispatch of the compute program `hash` on `list`: [`EXPOSURE_FLUSH`] where
/// [`exposure_flushes`] says so, then [`EXPOSURE_WAIT`] where [`exposure_waits`] says so,
/// nothing otherwise.
///
/// The title dispatches [`EXPOSURE_CLEARS`] and then [`EXPOSURE_SUMS`] on the same two
/// histogram buffers with no barrier and no pipeline sync between them, so the layer
/// records none either, and on an Intel Arc card the two can run side by side: the
/// exposure runs away and everything but the HUD turns white, usually from a scene cut on
/// (#1156; B580 on ANV under vkd3d-proton, and reported alike under Windows). emil-011
/// found the pair by bisecting a barrier over 781 compute programs in a replayed capture:
/// a barrier ahead of this one program (313 dispatches) gave the pictures a barrier ahead
/// of every dispatch gave, and an execution-only one was enough; in play, 429 of 969
/// sampled frames were white before and 0 of 768 after. That patch recorded a barrier of
/// everything ([`FULL`]); this one names the compute stage and unordered access only.
/// About one barrier a frame. Why the console needs none there is not known.
pub(crate) fn exposure_wait(list: &HostList, hash: &str) {
    exposure_flush(list, hash);
    if !exposure_waits(exposure_wait_asked(), crate::host::is_intel_vendor(), hash) {
        return;
    }
    list.ensure_open();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| format!("wait (ours, before the exposure histograms' sums): global {}", EXPOSURE_WAIT.text()));
        other_barrier(list);
    }
    record(&list.list7, &[EXPOSURE_WAIT], &[], &[]);
}

/// Records the wait `wait` of the layer's own into `list` as targeted
/// `D3D12_BUFFER_BARRIER`s on the known `buffers` instead of a global barrier.
pub(crate) fn wait_buffers(list: &HostList, wait: Wait, buffers: &[Buffer]) {
    if buffers.is_empty() {
        return;
    }
    if wait != Wait::ClampAfter {
        flush(list);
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
    record_buffers_on(list, buffers);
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
    with_contained_buffers(list7, buffers, |contained| {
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
    // A global barrier that leaves all resources at `(SYNC_ALL, ACCESS_COMMON)`
    // (e.g. `FULL`) resets every buffer's last `SyncAfter`/`AccessAfter` to
    // full scope, so clear per-list buffer containment so any later buffer
    // barrier on `list7` widens its before-side to `(SYNC_ALL, BUFFER_ACCESS_MASK)`.
    if globals.iter().any(|g| g.sync[1] == SYNC_ALL && g.access[1] == ACCESS_COMMON) {
        clear_list_buffers(list7);
    }
}

/// Whether the host command list ends [`title_groups`] immediately after a
/// full global barrier.
///
/// Only a truly command-empty batch (no barriers, no `twin_out` before, and
/// no `twin_in` after) preserves a prior `after_full`. A non-empty batch
/// leaves the list after a full barrier only when it records solely `[FULL]`
/// with no texture barriers and no trailing `twin_in` pass (a preceding
/// `twin_out` runs before the barrier and is covered by it).
fn after_full_state(
    after_full: bool,
    kept: &[Global],
    has_textures: bool,
    twins: impl IntoIterator<Item = bool>,
) -> bool {
    let (mut has_twin_out, mut has_twin_in) = (false, false);
    for is_in in twins {
        if is_in {
            has_twin_in = true;
        } else {
            has_twin_out = true;
        }
    }
    if kept.is_empty() && !has_textures {
        after_full && !has_twin_out && !has_twin_in
    } else {
        !has_textures && kept == [FULL] && !has_twin_in
    }
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries (as targeted enhanced buffer barriers
/// for unambiguous enhanced shadows, otherwise global barriers) and its
/// texture entries as texture barriers (nothing when no entry is left), with
/// the copies of depth textures' twins ahead of and behind it ([`Read::twins`]).
/// The list is told what the entries say of each texture
/// (`HostList::stated_many`). Whether an entry orders execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    flush(list);
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        read.direct = list.is_direct;
        let after_full = list.after_full_barrier.load(std::sync::atomic::Ordering::Relaxed);
        self::read(count, groups, read, after_full);
        let empty = read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty();
        #[cfg(feature = "diagnostics")]
        stats::elisions(read.rar, read.split_begins, empty);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if empty {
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
        }
        if !read.buffer_copies.is_empty() {
            list.keep_shadows(&read.buffer_copies);
        }
        let has_twins = !read.twins.is_empty() || !read.twin_uavs.is_empty();
        let has_zeros = !read.zeroed.is_empty() || !read.copied.is_empty();
        if !has_twins && !has_zeros && list.can_defer_barriers() {
            if !empty {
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
            if has_twins || has_zeros || !empty {
                list.ensure_open();
            }
            {
                let mut outs: Vec<(&std::sync::Arc<crate::resource::HostTexture>, &std::sync::Arc<crate::resource::Twin>, [u32; 6])> =
                    Vec::new();
                for &(_, copy_arc_ptr, ref twin, sub, _) in read.twins.iter().filter(|t| !t.0) {
                    // SAFETY: `copy_arc_ptr` points to the live `Arc<HostTexture>` inside
                    // the title resource for the duration of this call.
                    outs.push((unsafe { &*copy_arc_ptr }, twin, sub));
                }
                if outs.len() == 1 {
                    let (depth, twin, sub) = outs[0];
                    list.twin_out(depth, twin, sub);
                } else if outs.len() > 1 {
                    list.twin_out_many(&outs);
                }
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
                    let colour_asked = twin.colour_asked();
                    let plane_asked = twin.plane.is_some() && twin.plane_asked();
                    if !colour_asked && !plane_asked {
                        continue;
                    }
                    list.holds_twin(twin);
                    if colour_asked {
                        push(uav_barrier_for(&twin.colour.texture));
                    }
                    if plane_asked
                        && let Some(plane) = &twin.plane
                    {
                        push(uav_barrier_for(&plane.texture));
                    }
                }
                let uavs = if spilled.is_empty() { &stack[..n] } else { spilled.as_slice() };
                if !uavs.is_empty() {
                    list.noted_barrier();
                    // SAFETY: an open list; twins are held on `list` above and rest in legacy UAV state.
                    unsafe { list.list.ResourceBarrier(uavs) };
                }
            }
            if !empty {
                if !read.kept.is_empty() || !read.buffers.is_empty() {
                    list.noted_barrier();
                }
                #[cfg(feature = "diagnostics")]
                crate::passes::by(stats::SITE_TITLE);
                if !has_zeros {
                    if !read.buffers.is_empty() {
                        list.note_buffer_barriers();
                    }
                    record(&list.list7, &read.kept, &read.buffers, &read.textures);
                } else {
                    zero_textures(list, read);
                }
                #[cfg(feature = "diagnostics")]
                recorded(list, stats::SITE_TITLE);
            }
            {
                let mut ins: Vec<(&std::sync::Arc<crate::resource::HostTexture>, &std::sync::Arc<crate::resource::Twin>, [u32; 6], u32)> =
                    Vec::new();
                for &(_, copy_arc_ptr, ref twin, sub, entry_sync_after) in read.twins.iter().filter(|t| t.0) {
                    // SAFETY: `copy_arc_ptr` points to the live `Arc<HostTexture>` inside
                    // the title resource for the duration of this call.
                    ins.push((unsafe { &*copy_arc_ptr }, twin, sub, entry_sync_after));
                }
                if ins.len() == 1 {
                    let (depth, twin, sub, entry_sync_after) = ins[0];
                    let _ = list.twin_in(depth, twin, sub);
                    let close = depth_twin_in_close(depth.texture.as_raw(), sub, entry_sync_after);
                    record(&list.list7, &[], &[], &[close]);
                } else if ins.len() > 1 {
                    list.twin_in_many(&ins);
                    let closes: Vec<Texture> = ins
                        .iter()
                        .map(|&(depth, _, sub, entry_sync_after)| {
                            depth_twin_in_close(depth.texture.as_raw(), sub, entry_sync_after)
                        })
                        .collect();
                    record(&list.list7, &[], &[], &closes);
                }
            }
        }
        let full = after_full_state(
            after_full,
            &read.kept,
            !read.textures.is_empty() || !read.buffers.is_empty() || !read.twin_uavs.is_empty() || has_zeros,
            read.twins.iter().map(|t| t.0),
        );
        list.after_full_barrier.store(full, std::sync::atomic::Ordering::Relaxed);
        // (The list holds the textures and buffers from here.)
        read.buffers.clear();
        read.buffer_copies.clear();
        read.textures.clear();
        read.stated.clear();
        read.twins.clear();
        read.twin_uavs.clear();
        read.zeroed.clear();
        read.copied.clear();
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

/// What becomes of a texture in the alias pool's heap
/// (`crate::poolheap::pooled`) at a title entry that takes it into use out
/// of the undefined layout ([`taken`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    /// Given zeros, by a clear of it as a render target.
    Cleared,
    /// Given zeros, by a copy: one that shaders write and that is no render
    /// target.
    Copied,
    // Left as it is, holding what shares its memory, and counted
    // ([`note_taken`]).
    /// Discarded into a layout only draws, clears, copies or resolves
    /// write it in.
    Written,
    /// With no discard flag.
    Kept,
    /// Of several samples.
    Samples,
    /// A depth texture, a render target of a typeless format (no view of it
    /// clears it, and D3D12 takes only a copy of a whole subresource as a
    /// target's initialisation, not [`copy_zeros`]' parts), or one that
    /// neither draws nor shaders write.
    Other,
}

/// What becomes of a pooled texture of resource flags `made`, `format` and
/// `samples` at a title entry of `layout` (before and after) and `flags`;
/// `None` where the entry does not take it into use.
///
/// The title discards textures straight into a layout its shaders read,
/// or read and write, and then reads texels it has not written (the Series
/// S profile's focus view samples two 1920x1080 targets so every frame; its
/// water reads a target a compute shader wrote part of): the console's
/// discard of a compressed target leaves its metadata saying cleared, and
/// the reads give zero. The host's discard leaves the memory as it is, here
/// other members' last writes: the focus view drew them as green and yellow
/// blocks, the water as fringes. A texture of memory of its own came out
/// right only because nothing else wrote that memory. So such a texture is
/// given zeros on the host instead.
fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(layout[1], LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS);
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    Some(if flags & 1 == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if zeroed_by_clear(target, format, samples) {
        Taken::Cleared
    } else if !target && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Taken::Copied
    } else {
        Taken::Other
    })
}

/// Counts what became of pooled textures taken into use, and says the
/// counts once, some way into play: what is left as it is then names what a
/// picture still wrong with the pool shared may come from. Once the line is
/// said nothing is counted: a load, and no write to the shared counters.
fn note_taken(taken: Taken) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// A few hundred a frame: about half a minute.
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |taken: Taken| SEEN[taken as usize].load(Relaxed);
        tracing::info!(
            "alias pool: of the first {SAID_AT} times the title took a texture that shares memory into use, {} were given \
             zeros by a clear and {} by a copy; left holding what shares their memory: {} discarded to be drawn, cleared or \
             copied into, {} with no discard, {} of several samples, {} depth textures, typeless targets and others (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// A typeless format (`DXGI_FORMAT_*_TYPELESS`), in which neither a render
/// target view nor a shader resource view can be made.
pub(crate) fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
}

/// Whether a pooled texture of host `format` and `samples`, made as a render
/// target or not (`target`), is given its zeros by a clear in its own format
/// ([`Taken::Cleared`], [`clear_range`]): the one rule for the route
/// ([`taken`]), for the textures made to take it ([`clearable_with`]) and for
/// the clear value they are made with (`crate::resource::pool_clear_value`).
pub(crate) fn zeroed_by_clear(target: bool, format: u32, samples: u32) -> bool {
    target && samples == 1 && !typeless(format)
}

/// Whether a pooled texture of host resource `flags` (the title's `0x1`
/// render target, `0x2` depth, `0x4` unordered access), host `format` and
/// `samples` is made with the render target flag added, so that
/// [`taken`] gives it zeros by a clear ([`Taken::Cleared`]) and not by a copy
/// of zeros ([`Taken::Copied`]): it has unordered access and no render
/// target or depth flag, one sample, a format that is not typeless (a view
/// of it as a render target needs its own format), and `renders` says the
/// host can render to the format.
///
/// A 3D texture qualifies: [`clear_range`] clears it through a view of all
/// its depth slices, one mip at a time.
fn clearable_with(flags: u32, format: u32, samples: u32, renders: impl Fn(u32) -> bool) -> bool {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    flags & UNORDERED != 0 && flags & (TARGET | DEPTH) == 0 && zeroed_by_clear(true, format, samples) && renders(format)
}

/// [`clearable_with`] for the host in use: false while there is none.
pub(crate) fn clearable(flags: u32, format: u32, samples: u32) -> bool {
    clearable_with(flags, format, samples, renders_to)
}

/// Whether the host can render to `format` (`D3D12_FORMAT_SUPPORT1_RENDER_TARGET`),
/// asked once a format. False while there is no host device, and for a
/// format number the table does not hold.
fn renders_to(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    };
    const YES: u8 = 1;
    const NO: u8 = 2;
    // Indexed by format number (DXGI's are all under 256); 0: not asked yet.
    static ANSWERS: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
    let Some(answer) = ANSWERS.get(format as usize) else { return false };
    match answer.load(Relaxed) {
        YES => return true,
        NO => return false,
        _ => {}
    }
    let Some(host) = crate::host::host() else { return false };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: a plain query into our own structure.
    let asked = unsafe {
        host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    let renders = asked.is_ok() && support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0;
    answer.store(if renders { YES } else { NO }, Relaxed);
    renders
}

/// The batches [`zero_textures`] records: the call's entries with each
/// picked entry (one per resource and subresource range) sent to
/// RENDER_TARGET in place, the clears' entries, and the transitions back.
///
/// A picked entry's own later entries in the same call naming the same
/// resource and range are dropped from the first batch: the resource is
/// in RENDER_TARGET then, not in the layout the picked entry named, so
/// recording them there would transition it out of RENDER_TARGET before
/// the clear (and from a layout it is not in). They collapse into the
/// picked entry: cleared once in RENDER_TARGET, then restored straight
/// to the last such entry's layout — the layout the title's chain ends
/// in.
///
/// An entry of the same resource, earlier or later, whose range overlaps
/// the picked entry's without being equal to it leaves the batch as the
/// title stated, with no clear ([`ranges_overlap`]): recording it against
/// the resource the clear has put in RENDER_TARGET would name a state it
/// is no longer in, and its own after layout could move the overlapping
/// part out of RENDER_TARGET before the clear. The check is symmetric, so
/// when both overlapping entries are picked neither is injected and the
/// whole conflicting set stands as the title stated it.
fn zeroed_batch(textures: &[Texture], zeroed: &[usize], scratch: &mut BatchScratch) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        // Where the chain ends is where the restore lands.
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let fin = textures[last];
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, fin.sync[1]],
            access: [ACCESS_RENDER_TARGET, fin.access[1]],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if scratch.cleared.contains(&idx) {
            e.layout[1] = LAYOUT_RENDER_TARGET;
            e.access[1] = ACCESS_RENDER_TARGET;
            e.sync[1] = SYNC_RENDER_TARGET;
        }
        scratch.first.push(e);
    }
}

/// [`zeroed_batch`]'s working storage, kept per thread across calls
/// ([`BatchScratch`]): each call clears what the last left and reuses the
/// capacity, so no call allocates.
struct BatchScratch {
    cleared: Vec<usize>,
    dropped: Vec<bool>,
    then: Vec<Texture>,
    first: Vec<Texture>,
}

impl BatchScratch {
    fn new() -> Self {
        BatchScratch { cleared: Vec::new(), dropped: Vec::new(), then: Vec::new(), first: Vec::new() }
    }

    /// Clears the buffers and sizes them for this call: `dropped` one flag
    /// per entry, `then` room for the `zeroed` picks, `cleared` and `first`
    /// empty. [`zeroed_batch`] fills them through `scratch`.
    fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

/// The last of the call's entries of picked entry `i`'s resource and range:
/// its layout is the one the title's chain ends in, so the one zeros given
/// at `i` must leave the texture in. `None` where the texture is given none
/// and the entries stand as the title stated them: another entry's range
/// overlaps the picked one without being equal to it ([`zeroed_batch`]), or
/// the chain ends in the undefined layout. There the call has let the
/// texture go, and may have taken another that shares its memory into use:
/// zeros written behind the call would land in that one.
fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

/// The barriers around the copies of zeros into the entries `copied`,
/// recorded behind the title's own batch: out of the layout that batch
/// leaves each texture in ([`chain_end`]) to where a copy writes it, and
/// back, one pair per resource and range. The title's entry stands as it
/// is, so its discard has made the texture's metadata valid before copies
/// that each write a part of it ([`zero_boxes`]). The first waits for
/// everything: what used the memory last may be any member of the pool.
fn copied_batch(textures: &[Texture], copied: &[usize]) -> (Vec<Texture>, Vec<Texture>) {
    let (mut there, mut back) = (Vec::<Texture>::new(), Vec::new());
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        there.push(Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [t.access[1], ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        });
        back.push(Texture {
            sync: [SYNC_COPY, t.sync[1]],
            access: [ACCESS_COPY_DEST, t.access[1]],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
    (there, back)
}

/// A picked entry that waits for nothing (the title waits for the memory's
/// last use elsewhere, or not at all) waits for everything ahead of it:
/// the zeros are a write the title does not know of, and must not run
/// before the member that had the memory is done with it.
fn wait_for_the_memory(entry: &mut Texture) {
    if entry.sync[0] == SYNC_NONE {
        entry.sync[0] = SYNC_ALL;
    }
}

/// Whether two entries' subresource ranges of one resource can name a
/// subresource in common: the whole range meets every range; the single
/// form names one index and ignores the rest of its array
/// ([`subresource_in_range`]), so two singles meet when their indices are
/// equal; a single index cannot be placed against a range of mips and
/// slices without the texture's mip count, so it is always taken to meet
/// it; two ranges meet where their mip spans and slice spans cross.
/// Planes are not told apart (a clear takes plane 0 of each mip and slice
/// it names), so ranges differing only in planes are taken to meet.
fn ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b {
        return true;
    }
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

/// Records the call's barriers with the entries to clear ([`taken`]) sent to
/// RENDER_TARGET, clears what those name to zero, and takes them on to the
/// layout the title named (see [`zeroed_batch`] for a resource the call
/// names again after a picked entry); and behind them copies zeros into the
/// textures that cannot be cleared so ([`copied_batch`]). The clears' view slots are reserved
/// before any barrier is recorded: when they cannot be, the title's own
/// batch is recorded with nothing cleared and nothing restored, never a
/// transition through RENDER_TARGET as though the clear had happened
/// ([`zero_plan`]).
fn zero_textures(list: &HostList, read: &mut Read) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // One-time notices. Each flag is read before it is taken, so once set the
    // steady path only reads the flag — no shared cache-line write per call —
    // and the first event takes it, so each line is said exactly once.
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    for &i in read.zeroed.iter().chain(&read.copied) {
        wait_for_the_memory(&mut read.textures[i]);
    }
    // The most one clear of the picked entries takes, from each one's
    // texture: one reservation of this thread's view heap covers every
    // clear of the call ([`reserve_views`], [`clear_range`]).
    let needed = cleared_slots(read.zeroed.iter().filter_map(|&i| {
        let t = &read.textures[i];
        // SAFETY: the texture is borrowed from `read.copies`, live for the call.
        let texture = unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }?;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        Some(clear_view_ranges(&desc, t.sub))
    }));
    // The batches live in this thread's scratch across calls: no call
    // allocates for its clears, the largest a call has needed is kept
    // ([`BatchScratch`]). A call that copies zeros makes those two batches
    // anew ([`copied_batch`]).
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let planned = zero_plan(&read.textures, &read.zeroed, needed, reserve_views, scratch);
        // Said once, and the flag is only read on the steady path: once it
        // is set, no write touches the shared cache line per call.
        if planned.is_none() && !SKIPPED.load(Relaxed) {
            SKIPPED.store(true, Relaxed);
            tracing::warn!("alias pool: render target clears skipped, the view heap could not be grown (said once)");
        }
        // A failed plan leaves the title's own batch standing (nothing
        // cleared, nothing restored): `read.textures` is recorded as it is,
        // no clone. A planned one records the scratch's rewritten entries.
        let first: &[Texture] = if planned.is_some() { &scratch.first } else { &read.textures };
        if !read.buffers.is_empty() {
            list.note_buffer_barriers();
        }
        record(&list.list7, &read.kept, &read.buffers, first);
        for &i in &scratch.cleared {
            let t = &read.textures[i];
            // SAFETY: the texture is held live on `list` by `HostList::stated_many`.
            let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
            clear_range(&list.list7, texture, t.sub);
        }
        // (Behind the title's batch and the clears, whose textures are others.)
        if !read.copied.is_empty()
            && let Some(zeros) = zero_texels()
        {
            let (there, back) = copied_batch(&read.textures, &read.copied);
            if !there.is_empty() {
                record(&list.list7, &[], &[], &there);
                for t in &there {
                    // SAFETY: as above.
                    let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
                    copy_zeros(&list.list7, texture, t.sub, zeros);
                }
                scratch.then.extend(back);
            }
        }
        if !scratch.then.is_empty() {
            record(&list.list7, &[], &[], &scratch.then);
        }
        // Said once, and only when a clear was really recorded: a plan
        // with nothing picked (every candidate rejected) clears nothing.
        // The flag is only read on the steady path: once set, no write
        // touches the shared cache line per call.
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: a render target the title takes into use for its shaders with discard is cleared to zero, as the \
                 console's discard leaves it (said once)"
            );
        }
    });
}

// This thread's scratch for [`zeroed_batch`], kept across calls and grown
// to the largest a call has needed: the batches are cleared and reused, so
// a call on the recording thread's barrier path allocates nothing.
thread_local! {
    static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

/// The bytes of [`zero_texels`].
const ZERO_TEXELS: u64 = 8 << 20;

/// [`ZERO_TEXELS`] bytes of zeros in the card's memory, the source of
/// [`copy_zeros`]: a committed buffer as the system made it, which nothing
/// writes. Kept for the run after the first successful allocation. A
/// failed allocation can be retried in a later frame.
fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    zero_texels_with(&ZEROS, &FAILED, crate::frame::current, || {
        let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
        Some(zeros)
    })
}

fn zero_texels_with<'a, T>(
    zeros: &'a std::sync::OnceLock<T>,
    failed: &std::sync::atomic::AtomicU64,
    frame: impl FnMut() -> u64,
    make: impl FnOnce() -> Option<T>,
) -> Option<&'a T> {
    crate::shadow::kept_once(zeros, failed, frame, make)
}

/// The boxes `[y, z, height, depth]` in which a subresource of `height`
/// rows of `pitch` bytes and `depth` slices is filled from a buffer of
/// [`ZERO_TEXELS`] bytes: whole slices, as many as it holds, or rows of one
/// slice. (A 3840x2160 texture of 8 bytes a texel is 63 MB: a buffer as
/// large would take memory from the card the pool is shared to save.)
fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, ZERO_TEXELS / slice.max(1))
    } else {
        ((ZERO_TEXELS / u64::from(pitch)) as u32, 1)
    };
    (0..depth)
        .step_by(slices as usize)
        .flat_map(move |z| (0..height).step_by(rows as usize).map(move |y| [y, z, rows.min(height - y), depth.min(z + slices as u32) - z]))
}

/// Copies zeros from `zeros` ([`zero_texels`]) into subresource range `sub`
/// (a [`Texture::sub`]) of colour texture `texture`, in COPY_DEST.
fn copy_zeros(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6], zeros: &ID3D12Resource) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query of the device for one subresource.
        unsafe { host.device.GetCopyableFootprints(&desc, index, 1, 0, Some(&mut whole), None, None, None) };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: an open list, a live texture the list holds
            // (`HostList::stated_batch`) and a buffer that is never let go.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

/// The batches [`zero_textures`] records: [`zeroed_batch`] of the call's
/// entries when the clears' `needed` view slots can be reserved, or `None`
/// when they cannot — then the title's own batch is recorded with nothing
/// cleared and nothing restored, never a transition through RENDER_TARGET
/// as though the clear had happened. Nothing to reserve (`needed` zero):
/// the injection stands without a reservation. The batches live in
/// `scratch`, reused across calls.
fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        // The caller records the title's own batch; the scratch's buffers
        // must not carry the last call's clears or restores into it.
        scratch.cleared.clear();
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch(textures, zeroed, scratch);
    Some(())
}

/// Count depth slices as part of a 3D mip, never as array slices.
fn clear_view_ranges(desc: &D3D12_RESOURCE_DESC, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    clear_ranges(mips, slices, sub)
}

/// Each view covers the whole selected slice range of one mip. Slots can
/// be reused between clears, so reserve for the largest range in the batch.
fn cleared_slots(ranges: impl IntoIterator<Item = (std::ops::Range<u32>, std::ops::Range<u32>)>) -> usize {
    let mut needed = 0;
    for (mip_range, slice_range) in ranges {
        needed = needed.max(if slice_range.is_empty() { 0 } else { mip_range.len() });
    }
    needed
}

struct RtvViews {
    // Keeps every handle based on `start` live until this heap is replaced.
    _heap: ID3D12DescriptorHeap,
    capacity: u32,
    start: usize,
    step: usize,
}

/// Grows this thread's render target view heap to `capacity` slots, as the
/// clears of a call take them ([`RTV_VIEWS`], [`clear_range`]). Fails when
/// the host has no device or the heap cannot be made.
fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        let capacity = u32::try_from(capacity).map_err(|_| ())?.max(16);
        if views.as_ref().is_none_or(|held| held.capacity < capacity) {
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            // SAFETY: the new RTV heap and its creating device are live.
            let (start, step) = unsafe {
                (
                    made.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
                )
            };
            *views = Some(RtvViews { _heap: made, capacity, start, step: step as usize });
        }
        Ok(())
    })
}

// This thread's render target view heap for the clears of a call
// ([`clear_range`]), grown to the most a call has needed
// ([`reserve_views`]). (A clear's view is read when the clear is
// recorded, as for every non-shader-visible view, so the slots are free
// again once the call returns.)
thread_local! {
    static RTV_VIEWS: std::cell::RefCell<Option<RtvViews>> = const { std::cell::RefCell::new(None) };
}

/// The kind of render target view a clear's view of a texture takes:
/// every texture dimension the allocator places a render target in (its
/// `d3d12ma` resource classes) has one, so no pooled target's clear is
/// silently skipped. `array`: more than one array slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

/// The [`RtvKind`] of a texture of `dimension`, which has more than one
/// array slice: none for a buffer, which is no render target.
fn rtv_kind(dimension: D3D12_RESOURCE_DIMENSION, array: bool) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

/// One clear spans the selected array slices of a mip, or all its depth for 3D.
fn clear_view(
    desc: &D3D12_RESOURCE_DESC,
    kind: RtvKind,
    mip: u32,
    slice_range: &std::ops::Range<u32>,
) -> D3D12_RENDER_TARGET_VIEW_DESC {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: desc.Format, ..Default::default() };
    match kind {
        RtvKind::Texture3D => {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
            view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
        }
        RtvKind::Texture2DArray => {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            view.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV {
                MipSlice: mip,
                FirstArraySlice: slice_range.start,
                ArraySize: slice_range.len() as u32,
                PlaneSlice: 0,
            };
        }
        RtvKind::Texture2D => {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
        }
        RtvKind::Texture1DArray => {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
            view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV {
                MipSlice: mip,
                FirstArraySlice: slice_range.start,
                ArraySize: slice_range.len() as u32,
            };
        }
        RtvKind::Texture1D => {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
            view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
        }
    }
    view
}

/// Clears subresource range `sub` (a [`Texture::sub`]) of render target
/// `texture`, in RENDER_TARGET, to zero.
fn clear_range(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6]) {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let (mip_range, slice_range) = clear_view_ranges(&desc, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return;
    }
    let Some(kind) = rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) else { return };
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some(views) = held.as_ref() else { return };
        for (slot, mip) in mip_range.enumerate() {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.start + slot * views.step };
            let view = clear_view(&desc, kind, mip, &slice_range);
            // SAFETY: cleared_slots reserved a slot per mip on this thread;
            // clear_view_ranges bounds the view to the live texture.
            unsafe {
                host.device.CreateRenderTargetView(texture, Some(&view), handle);
                list.ClearRenderTargetView(handle, &[0.0; 4], None);
            }
        }
    });
}

/// The mips and slices [`clear_range`] clears for a barrier's subresource
/// range `sub` of a texture of `mips` levels and `slices` slices: all, one
/// subresource by index (`sub[1] == 0`), or a range of each, cut to the
/// texture's.
fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let (mip, slice) = (sub[0] % mips, (sub[0] / mips) % slices);
        (mip..mip + 1, slice..slice + 1)
    } else {
        // (A count may be `u32::MAX`, all that remain: as `twin_copy_indices`.)
        (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices))
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, recorded as a title entry is ([`title_groups`]). A
/// title texture is driven by enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    title_transitions(list, &[(resource, subresource, before, after)]);
}

#[cfg(test)]
fn exposure_barriers_for(hash: &str) -> &'static [Global] {
    match hash {
        EXPOSURE_SUMS | EXPOSURE_METERS => &[EXPOSURE_FLUSH],
        _ => &[],
    }
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    flush(list);
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    if list.can_defer_barriers() {
        list.push_pending_barriers(&[FULL], &[], &[]);
    } else {
        list.ensure_open();
        record(&list.list7, &[FULL], &[], &[]);
    }
    list.after_full_barrier.store(true, std::sync::atomic::Ordering::Relaxed);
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
    pub(crate) const SITE_STRUCTURE_COPY_BEFORE: usize = 34;
    pub(crate) const SITE_STRUCTURE_COPY_AFTER: usize = 35;
    pub(crate) const SITE_WINDOW_VISIBILITY: usize = 36;
    pub(crate) const SITE_RT_BEFORE: usize = 37;
    pub(crate) const SITE_RT_AFTER: usize = 38;
    const READS_ELIDED: usize = 39;
    const SPLIT_BEGINS_KEPT: usize = 40;
    const COUNTERS: usize = 41;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn count(c: usize) -> u64 {
        COUNT[c].load(Relaxed)
    }

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    // Publish once per 64 title calls and on thread exit. A reporting
    // interval may lag by at most 63 calls per other recording thread.
    #[derive(Default)]
    struct Batch {
        calls: u32,
        reads: u64,
        split_kept: u64,
        empty: u64,
    }

    impl Batch {
        fn flush(&mut self) {
            for (counter, value) in [
                (READS_ELIDED, self.reads),
                (SPLIT_BEGINS_KEPT, self.split_kept),
                (EMPTY_CALLS, self.empty),
            ] {
                if value != 0 {
                    add(counter, value);
                }
            }
            self.calls = 0;
            self.reads = 0;
            self.split_kept = 0;
            self.empty = 0;
        }
    }

    impl Drop for Batch {
        fn drop(&mut self) {
            self.flush();
        }
    }

    thread_local! {
        static BATCH: std::cell::RefCell<Batch> = Default::default();
    }

    /// Count skipped reads and calls, and split begins sent through FULL.
    pub(super) fn elisions(reads: u32, split_kept: u32, empty: bool) {
        BATCH.with_borrow_mut(|batch| {
            batch.reads += u64::from(reads);
            batch.split_kept += u64::from(split_kept);
            batch.empty += u64::from(empty);
            batch.calls += 1;
            if batch.calls == 64 {
                batch.flush();
            }
        });
    }

    #[test]
    fn elision_counts_publish_in_batches() {
        BATCH.with_borrow_mut(Batch::flush);
        for _ in 0..63 {
            elisions(2, 1, true);
        }
        BATCH.with_borrow(|b| assert_eq!((b.calls, b.reads, b.split_kept, b.empty), (63, 126, 63, 63)));
        elisions(0, 0, false);
        BATCH.with_borrow(|b| assert_eq!((b.calls, b.reads, b.split_kept, b.empty), (0, 0, 0, 0)));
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
        BATCH.with_borrow_mut(Batch::flush);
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
             dropped {:.1} with SyncBefore NONE, {:.1} with SyncAfter NONE and {:.1} covered reads, \
             kept {:.1} split begins as full barriers; of the texture entries {:.1} passed as \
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
            c[READS_ELIDED],
            c[SPLIT_BEGINS_KEPT],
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
             {:.1} after copies on the card, {:.1} before and {:.1} after copies of ray-tracing structures, {:.1} \
             before and {:.1} after ray-tracing batches, {:.1} \
             before the dump's copies, {:.1} for pipeline syncs, {:.1} after a clamp, {:.1} after window \
             visibility; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_STRUCTURE_COPY_BEFORE],
            c[SITE_STRUCTURE_COPY_AFTER],
            c[SITE_RT_BEFORE],
            c[SITE_RT_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[SITE_WINDOW_VISIBILITY],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
pub(crate) mod scope_hardware_test;

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! mock_deferred_host_list {
        () => {{
            let (mut list, log) = crate::host::pix_test_support::mock_host_list();
            list.pending_barriers = Pending::with_deferred(true);
            (list, log)
        }};
    }

    #[test]
    fn rt_post_scopes_match_the_queue() {
        for (compute, shading) in [(true, SYNC_COMPUTE_SHADING), (false, SYNC_ALL_SHADING)] {
            let g = rt_post_global(compute);
            assert_eq!(g.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
            assert_eq!(g.sync[1], shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY);
            assert_eq!(g.access[0], ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
            assert_eq!(
                g.access[1],
                ACCESS_RTAS_READ | ACCESS_RTAS_WRITE | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE
            );
        }
    }

    #[test]
    fn default_off_deferred_rt_hooks_are_no_ops() {
        use crate::host::pix_test_support::MockListPixOp::*;
        let (list, log) = crate::host::pix_test_support::mock_host_list();
        assert!(!list.pending_barriers.is_enabled());

        begin_rt(&list, false, [(10, 20)].into_iter());
        flush(&list);
        begin_rt(&list, true, [(30, 40)].into_iter());
        list.pending_barriers.clear();
        list.close();
        log.assert_no_failures();

        let ops = log.ops.lock().unwrap();
        assert_eq!(ops.as_slice(), &[Close]);
        assert!(!list.pending_barriers.active.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn deferred_rt_barriers_default_on_native_nvidia_and_respect_overrides() {
        use std::ffi::OsStr;

        const AMD: u32 = 0x1002;
        const INTEL: u32 = 0x8086;
        const UNKNOWN: u32 = 0;

        // Default (unset): ON only on native Windows NVIDIA (`!on_wine`).
        assert!(deferred_rt_barriers_for(None, VENDOR_NVIDIA, false));
        assert!(!deferred_rt_barriers_for(None, VENDOR_NVIDIA, true));
        assert!(!deferred_rt_barriers_for(None, AMD, false));
        assert!(!deferred_rt_barriers_for(None, AMD, true));
        assert!(!deferred_rt_barriers_for(None, INTEL, false));
        assert!(!deferred_rt_barriers_for(None, UNKNOWN, false));

        // Explicit `=0` / `off` disables even on native Windows NVIDIA.
        for off in ["0", "off", "false", "no", " 0 "] {
            assert!(
                !deferred_rt_barriers_for(Some(OsStr::new(off)), VENDOR_NVIDIA, false),
                "{off:?} must disable deferred RT barriers on native NVIDIA"
            );
        }

        // Explicit `=1` / `on` enables on AMD, Intel, unknown, and Wine.
        for on in ["1", "on", "true", "yes", " 1 "] {
            assert!(deferred_rt_barriers_for(Some(OsStr::new(on)), AMD, false));
            assert!(deferred_rt_barriers_for(Some(OsStr::new(on)), VENDOR_NVIDIA, true));
            assert!(deferred_rt_barriers_for(Some(OsStr::new(on)), UNKNOWN, false));
        }

        // Empty or unknown values preserve the platform default.
        assert!(deferred_rt_barriers_for(Some(OsStr::new("")), VENDOR_NVIDIA, false));
        assert!(!deferred_rt_barriers_for(Some(OsStr::new("")), AMD, false));
        assert!(deferred_rt_barriers_for(Some(OsStr::new("bogus")), VENDOR_NVIDIA, false));
        assert!(!deferred_rt_barriers_for(Some(OsStr::new("bogus")), AMD, false));
    }

    #[test]
    fn deferred_rt_orders_ranges_levels_and_close() {
        use crate::host::pix_test_support::MockListPixOp::*;
        let (list, log) = mock_deferred_host_list!();
        let post = Global(rt_post_global(false));
        begin_rt(&list, false, [(10, 20), (100, 110)].into_iter());
        begin_rt(&list, false, [(20, 30)].into_iter());
        assert_eq!(log.ops.lock().unwrap().len(), 1);
        begin_rt(&list, false, [(105, 106)].into_iter());
        assert_eq!(log.ops.lock().unwrap()[1], post);
        begin_rt(&list, true, [(40, 50)].into_iter());
        assert_eq!(log.ops.lock().unwrap()[3], post);
        list.close();
        log.assert_no_failures();
        assert_eq!(&log.ops.lock().unwrap()[5..], &[post, Close]);
    }

    #[test]
    fn deferred_rt_flushes_before_exceeding_the_range_limit() {
        use crate::host::pix_test_support::MockListPixOp::*;
        let limit = MAX_RT_RANGES as u64;
        // A two-range copy must not straddle the limit either.
        for used in [limit, limit - 1] {
            let (list, log) = mock_deferred_host_list!();
            for i in 0..used {
                begin_rt(&list, false, [(i, i + 1)].into_iter());
            }
            assert_eq!(log.ops.lock().unwrap().len(), 1);
            let incoming: Vec<_> = (used..=limit).map(|i| (i, i + 1)).collect();
            begin_rt(&list, false, incoming.iter().copied());
            assert_eq!(list.pending_barriers.lock().ranges, incoming);
            list.close();
            log.assert_no_failures();
            let ops = log.ops.lock().unwrap();
            let post = Global(rt_post_global(false));
            assert_eq!(ops.len(), 5);
            assert_eq!(ops[1], post);
            assert_eq!(ops[2], ops[0]);
            assert_eq!(ops[3], post);
            assert_eq!(ops[4], Close);
        }
    }

    #[test]
    fn oversized_rt_run_cannot_share_even_if_only_its_tail_overlaps() {
        use crate::host::pix_test_support::MockListPixOp::*;
        let (list, log) = mock_deferred_host_list!();
        let limit = MAX_RT_RANGES as u64;
        let tail = [(limit, limit + 1)];
        begin_rt(&list, false, tail.into_iter());
        begin_rt(&list, false, (0..=limit).map(|i| (i, i + 1)));
        assert!(list.pending_barriers.lock().ranges.len() <= MAX_RT_RANGES);
        begin_rt(&list, false, tail.into_iter());
        list.close();
        log.assert_no_failures();
        let ops = log.ops.lock().unwrap();
        let post = Global(rt_post_global(false));
        assert_eq!(ops.len(), 7);
        assert_eq!(ops[1], post);
        assert_eq!(ops[3], post);
        assert_eq!(ops[5], post);
        assert_eq!(ops[6], Close);
    }

    #[test]
    fn copy_source_tail_and_positions_pool_each_force_rt_ordering() {
        use crate::host::pix_test_support::MockListPixOp;
        // The compacted destination is smaller than the source. Both
        // positions ranges must remain tracked across a disjoint copy.
        for incoming in [(190, 210), (300, 310), (410, 420), (510, 520)] {
            let (mut list, log) = mock_deferred_host_list!();
            list.compute_list = true;
            begin_rt(&list, false, [(100, 200), (300, 320), (400, 420), (500, 520)].into_iter());
            begin_rt(&list, false, [(1, 10)].into_iter());
            begin_rt(&list, false, [incoming].into_iter());
            list.close();
            let ops = log.ops.lock().unwrap();
            assert_eq!(ops.len(), 5);
            assert_eq!(ops[1], MockListPixOp::Global(rt_post_global(true)));
            assert_eq!(ops[3], ops[1]);
            assert_eq!(ops[4], MockListPixOp::Close);
        }
    }

    #[test]
    fn deferred_rt_precedes_draw_dispatch_and_intervening_barriers_once() {
        use crate::host::pix_test_support::MockListPixOp;
        for consumer in [flush, sync_wait] {
            let (list, log) = mock_deferred_host_list!();
            begin_rt(&list, true, [(10, 20)].into_iter());
            consumer(&list);
            assert_eq!(log.ops.lock().unwrap()[1], MockListPixOp::Global(rt_post_global(false)));
            let n = log.ops.lock().unwrap().len();
            flush(&list);
            assert_eq!(log.ops.lock().unwrap().len(), n);
            log.assert_no_failures();
        }
    }

    #[test]
    fn title_groups_flushes_pending_rt_and_emits_immediately() {
        use crate::host::pix_test_support::MockListPixOp;
        let (list, log) = mock_deferred_host_list!();
        let buffer = BufferRecord {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            resource: 0, offset: 0, size: u64::MAX,
        };
        let group = Group { kind: GROUP_BUFFER, count: 1, records: std::ptr::from_ref(&buffer).cast() };
        begin_rt(&list, false, [(10, 20)].into_iter());
        assert_eq!(log.ops.lock().unwrap().len(), 1);
        title_groups(&list, 1, std::ptr::from_ref(&group).cast());
        list.close();
        log.assert_no_failures();
        let ops = log.ops.lock().unwrap();
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[1], MockListPixOp::Global(rt_post_global(false)));
        assert_eq!(ops[2], MockListPixOp::Global(Global { sync: buffer.sync, access: buffer.access }));
        assert_eq!(ops[3], MockListPixOp::Close);
    }

    #[test]
    fn pending_clear_discards_unemitted_rt_batch() {
        use crate::host::pix_test_support::MockListPixOp;
        let (list, log) = mock_deferred_host_list!();
        begin_rt(&list, false, [(10, 20)].into_iter());
        assert_eq!(log.ops.lock().unwrap().len(), 1);
        list.pending_barriers.clear();
        flush(&list);
        list.close();
        log.assert_no_failures();
        assert_eq!(log.ops.lock().unwrap().last(), Some(&MockListPixOp::Close));
        assert_eq!(log.ops.lock().unwrap().len(), 2);
    }

    #[test]
    fn stated_batch_keeps_copy_indices_and_last_layout_in_recorded_order() {
        let (list, _) = crate::host::pix_test_support::mock_host_list();
        let copies = [crate::resource::copyback_tests::host_texture(), crate::resource::copyback_tests::host_texture()];
        let textures = [ranged(2, WHOLE, 0, 8, 0), ranged(1, WHOLE, 0, 3, 0), tex(2, 0, 8, 7, 0)];
        let says = [(1, true, false), (0, true, true), (1, false, true)];
        list.stated_batch(&copies, &textures, &says);
        assert_eq!(list.layout_now(&copies[0]), Some(3));
        assert_eq!(list.layout_now(&copies[1]), Some(7));
        assert_eq!(copies[1].layout_of(0), Some(0), "submission has not run yet");
        assert_eq!(list.alias_write_epoch(&copies[0], &copies[1]).1, 1);
    }

    fn buffer(sync: [u32; 2], access: [u32; 2]) -> BufferRecord {
        BufferRecord { sync, access, resource: 0x1000, offset: 0, size: u64::MAX }
    }

    fn buffers(entries: &[BufferRecord]) -> Group {
        Group { kind: GROUP_BUFFER, count: entries.len() as u32, records: entries.as_ptr().cast() }
    }

    #[test]
    fn pure_reads_after_full_skip_the_entire_barrier_call() {
        use crate::host::pix_test_support::{MockListPixOp::Global as MockGlobal, mock_host_list};
        let (list, log) = mock_host_list();
        let reads = [
            buffer([SYNC_COMPUTE_SHADING, 0x8], [ACCESS_SHADER_RESOURCE, 0x2]),
            buffer([0x8, SYNC_COPY], [0x1, ACCESS_COPY_SOURCE]),
            buffer([0x4, 0x10], [0x4, ACCESS_SHADER_RESOURCE]),
            buffer([0x8, 0x8], [0x1 | 0x2, 0x2 | ACCESS_SHADER_RESOURCE]),
        ];
        let groups = [buffers(&reads[..2]), buffers(&reads[2..])];
        let submit = || title_groups(&list, 2, groups.as_ptr().cast());
        // An earlier list could have made a write visible to only the first reader.
        assert!(!submit());
        sync_wait(&list);
        assert!(!submit());
        assert!(!submit());
        log.assert_no_failures();
        let ops = log.ops.lock().unwrap();
        assert_eq!(ops.len(), 5, "{ops:?}");
        assert!(ops[..4].iter().all(|op| matches!(op, MockGlobal(g) if *g != FULL)), "{ops:?}");
        assert_eq!(ops[4], MockGlobal(FULL));
    }

    #[test]
    fn buffer_writes_unknowns_and_split_halves_still_order_after_full() {
        use crate::host::pix_test_support::{MockListPixOp::Global as MockGlobal, mock_host_list};
        let (list, log) = mock_host_list();
        let check = |entry| {
            let entries = [entry];
            let group = buffers(&entries);
            sync_wait(&list);
            title_groups(&list, 1, std::ptr::from_ref(&group).cast());
            let ops = std::mem::take(&mut *log.ops.lock().unwrap());
            assert!(matches!(ops.as_slice(), [MockGlobal(full), MockGlobal(_)] if *full == FULL), "{:?}: {ops:?}", entries[0].access);
        };
        for access in [
            ACCESS_COMMON, ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST,
            ACCESS_RENDER_TARGET, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_RTAS_WRITE, 0x100, 0x1000,
            ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS, 0x4000_0000,
        ] {
            for pair in [[access, ACCESS_SHADER_RESOURCE], [ACCESS_SHADER_RESOURCE, access], [access, access]] {
                check(buffer([SYNC_ALL; 2], pair));
            }
        }
        let split = windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_SPLIT.0 as u32;
        for sync in [[SYNC_COPY, split], [split, SYNC_COMPUTE_SHADING], [0x4000, 0x100000]] {
            check(buffer(sync, [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE]));
        }
        check(buffer([SYNC_COPY, SYNC_EXECUTE_INDIRECT], [ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT]));
        log.assert_no_failures();
    }

    #[test]
    fn a_write_between_reads_and_full_ends_coverage() {
        let mut batch = Read::default();
        let entries = [
            buffer([0x8, SYNC_COPY], [0x1, ACCESS_COPY_SOURCE]),
            buffer([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]),
        ];
        let group = buffers(&entries);
        read(1, std::ptr::from_ref(&group).cast(), &mut batch, true);
        assert_eq!(batch.kept, [Global { sync: entries[1].sync, access: entries[1].access }]);
        let (list, log) = crate::host::pix_test_support::mock_host_list();
        sync_wait(&list);
        title_groups(&list, 1, std::ptr::from_ref(&group).cast());
        let next = [buffer([SYNC_COMPUTE_SHADING, 0x8], [ACCESS_SHADER_RESOURCE, 0x2])];
        title_groups(&list, 1, std::ptr::from_ref(&buffers(&next)).cast());
        log.assert_no_failures();
        assert_eq!(log.ops.lock().unwrap().len(), 3);
    }

    #[test]
    fn texture_layout_changes_and_discards_reach_the_list_but_empty_groups_do_not() {
        use crate::host::pix_test_support::{MockListPixOp::{Barrier, Global as MockGlobal}, mock_host_list};
        let (list, log) = mock_host_list();
        let mut change = tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0);
        change.sync = [SYNC_COMPUTE_SHADING, SYNC_COPY];
        change.access = [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE];
        let discard = tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, 1);
        // The mock counts groups without dereferencing their resource pointers.
        record(&list.list7, &[], &[], &[]);
        record(&list.list7, &[], &[], &[change]);
        record(&list.list7, &[FULL], &[], &[discard]);
        log.assert_no_failures();
        assert_eq!(*log.ops.lock().unwrap(), [Barrier(1), MockGlobal(FULL), Barrier(1)]);
    }

    #[test]
    fn empty_barrier_batch_with_twin_pass_clears_full_adjacency() {
        assert!(after_full_state(true, &[], false, []));
        assert!(!after_full_state(false, &[], false, []));
        assert!(!after_full_state(true, &[], false, [false]));
        assert!(!after_full_state(true, &[], false, [true]));
        assert!(!after_full_state(true, &[], false, [false, true]));
    }

    #[test]
    fn full_barrier_with_trailing_twin_in_clears_adjacency_while_preceding_twin_out_keeps_it() {
        assert!(after_full_state(false, &[FULL], false, []));
        assert!(after_full_state(false, &[FULL], false, [false]));
        assert!(!after_full_state(false, &[FULL], false, [true]));
        assert!(!after_full_state(true, &[FULL], false, [false, true]));
        assert!(!after_full_state(true, &[FULL], true, []));
        let non_full = Global { sync: [SYNC_COPY, SYNC_COMPUTE_SHADING], access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE] };
        assert!(!after_full_state(true, &[non_full], false, [false]));
    }

    /// A texture in the common layout (where enhanced barriers meet the
    /// legacy common state) is taken to the unordered access layout for a
    /// compute shader's writes and back: the specification's layout for
    /// UNORDERED_ACCESS, with COMPUTE_SHADING ordering the writes, and the
    /// common layout held with all sync and the common access on the far
    /// side.
    #[test]
    fn around_unordered_access_goes_through_common() {
        let [to, back] = around_raw(std::ptr::null_mut(), WHOLE, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS);
        assert_eq!(to.layout, [0, 3], "COMMON to UNORDERED_ACCESS");
        assert_eq!(to.sync, [0x1, 0x80], "ALL, then COMPUTE_SHADING");
        assert_eq!(to.access, [0, 0x10], "COMMON, then UNORDERED_ACCESS");
        assert_eq!(back.layout, [3, 0], "UNORDERED_ACCESS back to COMMON");
        assert_eq!(back.sync, [0x80, 0x1], "COMPUTE_SHADING, then ALL");
        assert_eq!(back.access, [0x10, 0], "UNORDERED_ACCESS, then COMMON");
        assert_eq!((to.sub, back.sub), (WHOLE, WHOLE));
        // Positive control: a copy's read still goes through COPY_SOURCE.
        let [copy, _] = around_raw(std::ptr::null_mut(), WHOLE, LAYOUT_COMMON, ACCESS_COPY_SOURCE);
        assert_eq!((copy.layout, copy.sync), ([0, 7], [0x1, 0x200]));
    }

    /// Every `D3D12_BARRIER_LAYOUT` value and how a compute shader reads a
    /// texture in it on a direct queue, by the specification's "Layout
    /// Access Compatibility": the layouts that hold SHADER_RESOURCE, those
    /// with the one access the title uses them for, and the rest refused.
    #[test]
    fn compute_reads_are_classified_for_every_layout() {
        use windows::Win32::Graphics::Direct3D12::*;
        let readable = [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_PRESENT, // COMMON's other name
            D3D12_BARRIER_LAYOUT_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        ];
        let moved = [
            (D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_ACCESS_RENDER_TARGET),
            (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_DEST),
            (D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE, D3D12_BARRIER_ACCESS_RESOLVE_SOURCE),
            (D3D12_BARRIER_LAYOUT_RESOLVE_DEST, D3D12_BARRIER_ACCESS_RESOLVE_DEST),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_DEST),
        ];
        let refused = [
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ,
            D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE,
            D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ,
            D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE,
            D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ,
            D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
            D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT(LAYOUT_DISPLAYED as i32), // never a host layout ([`side`])
            D3D12_BARRIER_LAYOUT(32),
            D3D12_BARRIER_LAYOUT(i32::MAX),
        ];
        let null = std::ptr::null_mut();
        for layout in readable {
            let layout = layout.0 as u32;
            assert_eq!(classify_compute_read(layout), Some(ReadBracket::AlreadyReadable), "layout {layout}");
            let [there, back] = compute_read_raw(null, WHOLE, layout).expect("readable");
            assert_eq!((there.layout, back.layout), ([layout; 2], [layout; 2]), "the layout stays");
            assert_eq!((there.sync, back.sync), ([0x1, 0x80], [0x80, 0x1]), "ALL, COMPUTE_SHADING, ALL");
            assert_eq!((there.access, back.access), ([0, 0x80], [0x80, 0]), "COMMON, SHADER_RESOURCE, COMMON");
        }
        for (layout, access) in moved {
            let (before_layout, before_access) = (layout.0 as u32, access.0 as u32);
            assert_eq!(
                classify_compute_read(before_layout),
                Some(ReadBracket::Transition { before_layout, before_access }),
                "layout {before_layout}"
            );
            let [there, back] = compute_read_raw(null, [0; 6], before_layout).expect("readable once moved");
            assert_eq!((there.layout, back.layout), ([before_layout, 6], [6, before_layout]));
            assert_eq!((there.sync, back.sync), ([0x1, 0x80], [0x80, 0x1]));
            assert_eq!((there.access, back.access), ([before_access, 0x80], [0x80, before_access]));
            assert_eq!((there.sub, back.sub, there.flags, back.flags), ([0; 6], [0; 6], 0, 0), "no discard");
        }
        for layout in refused {
            assert_eq!(classify_compute_read(layout.0 as u32), None, "layout {}", layout.0);
            assert!(compute_read_raw(null, WHOLE, layout.0 as u32).is_none(), "layout {}", layout.0);
        }
        // Every value of the enumeration is in one list: -1 to 31.
        let mut all: Vec<i32> = readable.iter().chain(&refused).map(|l| l.0).chain(moved.iter().map(|m| m.0.0)).collect();
        all.sort_unstable();
        all.dedup();
        assert!((-1..32).all(|l| all.contains(&l)), "{all:?}");
    }

    /// The bracket on the card, the debug layer judging: a title texture is
    /// given a colour, taken to each layout a compute shader may find it in,
    /// and read there by a dispatch between the two barriers. Each reads the
    /// colour and the layer has nothing to say. The same read of a render
    /// target with no bracket is the control: the layer does object to it.
    #[test]
    #[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
    fn compute_reads_are_clean_in_every_layout_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        const READ: &str = "Texture2D<float4> t : register(t0); RWByteAddressBuffer o : register(u0);
            [RootSignature(\"DescriptorTable(SRV(t0)), UAV(u0)\")]
            [numthreads(1, 1, 1)] void main() { o.Store4(0, asuint(t[uint2(3, 5)])); }";
        const COLOUR: [f32; 4] = [1.0, 0.0, 1.0, 0.0];
        let host = crate::host::host().expect("D3D12 host with enhanced barriers");
        let device = &host.device;
        let said = device.cast::<ID3D12InfoQueue>().expect("enable LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
        // The layer's errors since the last call.
        let errors = || {
            let mut found = Vec::new();
            // SAFETY: the message queue's own calls; a message is read into
            // as many bytes as it says it takes, aligned for its header.
            unsafe {
                for i in 0..said.GetNumStoredMessages() {
                    let mut len = 0;
                    said.GetMessage(i, None, &mut len).unwrap();
                    let mut bytes = vec![0u64; len.div_ceil(8)];
                    let message = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    said.GetMessage(i, Some(message), &mut len).unwrap();
                    if (*message).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                        let text = std::ffi::CStr::from_ptr((*message).pDescription.cast());
                        found.push(format!("{}: {}", (*message).ID.0, text.to_string_lossy()));
                    }
                }
                said.ClearStoredMessages();
            }
            found
        };
        // SAFETY (this block and the ones below): plain calls on live
        // objects of this test's own, which outlive the synchronous runs.
        let (queue, allocator, fence, views, target) = unsafe {
            let direct = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
            let heap = |kind, flags| D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: 1, Flags: flags, NodeMask: 0 };
            (
                device.CreateCommandQueue::<ID3D12CommandQueue>(&direct).unwrap(),
                device.CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap(),
                device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).unwrap(),
                device
                    .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&heap(
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ))
                    .unwrap(),
                device
                    .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_FLAG_NONE))
                    .unwrap(),
            )
        };
        let buffer = |kind, flags, state| {
            let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 16,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.unwrap();
            made.unwrap()
        };
        let landed = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut value = 0;
        // Runs a list of `texture` in `layout`, read with or without the
        // bracket: what the dispatch read, or the layer's errors.
        let mut run = |texture: &crate::resource::HostTexture, layout: u32, bracketed: bool| {
            let out = buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let code = crate::host::compile(READ, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
            let sub = if texture.shape() == [1, 1, 1] { WHOLE } else { [0; 6] };
            let entry = |from: u32, to: u32| {
                let of = |layout| match classify_compute_read(layout) {
                    Some(ReadBracket::Transition { before_access, .. }) => before_access,
                    _ => ACCESS_COMMON,
                };
                let resource = texture.texture.as_raw();
                Texture { sync: [SYNC_ALL; 2], access: [of(from), of(to)], layout: [from, to], resource, sub, flags: 0 }
            };
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
                let pipeline = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                let pipeline: ID3D12PipelineState = device.CreateComputePipelineState(&pipeline).unwrap();
                allocator.Reset().unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipeline).unwrap();
                let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                };
                device.CreateShaderResourceView(&texture.texture, Some(&read), views.GetCPUDescriptorHandleForHeapStart());
                let rtv = target.GetCPUDescriptorHandleForHeapStart();
                device.CreateRenderTargetView(&texture.texture, None, rtv);
                record_textures(&list, &[entry(LAYOUT_COMMON, LAYOUT_RENDER_TARGET)]);
                list.ClearRenderTargetView(rtv, &COLOUR, None);
                record_textures(&list, &[entry(LAYOUT_RENDER_TARGET, layout)]);
                let around = bracketed.then(|| bracket_compute_read(texture, layout).expect("a layout to read in"));
                if let Some([there, _]) = &around {
                    record_textures(&list, std::slice::from_ref(there));
                }
                list.SetDescriptorHeaps(&[Some(views.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                if let Some([_, back]) = &around {
                    record_textures(&list, std::slice::from_ref(back));
                }
                record_textures(&list, &[entry(layout, LAYOUT_COMMON)]);
                let copied = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COPY], access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE] };
                record(&list.cast().unwrap(), &[copied], &[], &[]);
                list.CopyBufferRegion(&landed, 0, &out, 0, 16);
                let closed = list.Close();
                if closed.is_ok() {
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    value += 1;
                    queue.Signal(&fence, value).unwrap();
                    fence.SetEventOnCompletion(value, Default::default()).unwrap(); // null event waits synchronously
                }
                let found = errors();
                if !found.is_empty() {
                    return Err(found);
                }
                closed.unwrap();
                let mut at = std::ptr::null_mut();
                landed.Map(0, None, Some(&mut at)).unwrap();
                let texel = at.cast::<[f32; 4]>().read();
                landed.Unmap(0, None);
                Ok(texel)
            }
        };
        let textures = [1u16, 3].map(|mips| {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 32,
                DepthOrArraySize: 1,
                MipLevels: mips,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut title = std::ptr::null();
            let made = crate::resource::create_committed(
                std::ptr::null(),
                std::ptr::from_ref(&heap).cast(),
                0,
                std::ptr::from_ref(&desc).cast(),
                0,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut title,
            );
            assert_eq!(made, crate::object::S_OK);
            crate::resource::host_copy(title).expect("host texture")
        });
        errors();
        for texture in &textures {
            let mut read = 0;
            for layout in (0..32).filter(|&l| classify_compute_read(l).is_some()) {
                assert_eq!(run(texture, layout, true), Ok(COLOUR), "layout {layout}, {} mips", texture.shape()[0]);
                read += 1;
            }
            assert_eq!(read, 15, "the layouts read in");
            let found = run(texture, LAYOUT_RENDER_TARGET, false).expect_err("a render target read with no barrier");
            eprintln!("{} mips: clean in {read} layouts; with no bracket: {}", texture.shape()[0], found[0]);
        }
    }

    /// A barrier covers each named subresource once, whether it selects
    /// all, one by index, or a range of mips and slices of an array.
    #[test]
    fn each_subresource_of_a_range_is_cleared_once() {
        let pairs = |(m, s): (std::ops::Range<u32>, std::ops::Range<u32>)| {
            m.flat_map(move |mip| s.clone().map(move |slice| (mip, slice))).collect::<Vec<_>>()
        };
        let all = pairs(clear_ranges(4, 3, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]));
        assert_eq!(all.len(), 12);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 12, "a subresource cleared twice: {all:?}");
        // Subresource 5 of 4 mips: mip 1 of slice 1.
        assert_eq!(pairs(clear_ranges(4, 3, [5, 0, 0, 0, 0, 0])), [(1, 1)]);
        // Mips 1-2 of slices 0-2, and a range cut to the texture's.
        assert_eq!(pairs(clear_ranges(4, 3, [1, 2, 0, 3, 0, 0])), [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]);
        assert_eq!(pairs(clear_ranges(4, 3, [3, 5, 2, 9, 0, 0])), [(3, 2)]);
    }

    #[test]
    fn array_clear_views_cover_the_selected_slices_of_one_mip() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        for dimension in [D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D] {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: dimension,
                DepthOrArraySize: 8,
                MipLevels: 4,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            };
            let kind = rtv_kind(dimension, true).expect("an array has an RTV kind");
            let (mips, slices) = clear_view_ranges(&desc, [1, 2, 3, 4, 0, 1]);
            assert_eq!(mips, 1..3);
            for mip in mips {
                let view = clear_view(&desc, kind, mip, &slices);
                assert_eq!(view.Format, DXGI_FORMAT_R8G8B8A8_UNORM);
                if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                    assert_eq!(view.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE1DARRAY);
                    // SAFETY: clear_view initialized the 1D array member for this dimension.
                    let a = unsafe { view.Anonymous.Texture1DArray };
                    assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize), (mip, 3, 4));
                } else {
                    assert_eq!(view.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DARRAY);
                    // SAFETY: clear_view initialized the 2D array member for this dimension.
                    let a = unsafe { view.Anonymous.Texture2DArray };
                    assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (mip, 3, 4, 0));
                }
            }
        }
    }

    #[test]
    fn cleared_slots_reserves_one_view_per_nonempty_mip_of_the_largest_clear() {
        use windows::Win32::Graphics::Direct3D12::*;
        for (dimension, depth, slices) in [
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 8, 8),
            (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 8, 8),
            (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8, 1),
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 1),
            (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1, 1),
        ] {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: dimension,
                DepthOrArraySize: depth,
                MipLevels: 4,
                ..Default::default()
            };
            let ranges = |sub| clear_view_ranges(&desc, sub);
            let all = ranges([ALL_SUBRESOURCES, 0, 0, 0, 0, 0]);
            assert_eq!(all, (0..4, 0..slices));
            let part = ranges([1, 2, 0, u32::MAX, 0, 1]);
            assert_eq!(cleared_slots([part.clone()]), 2);
            assert_eq!(cleared_slots([all, part]), 4);
            assert_eq!(cleared_slots([ranges([1, 2, slices, 1, 0, 1])]), 0);
            assert_eq!(cleared_slots([ranges([4, 1, 0, 1, 0, 1])]), 0);
        }
    }

    /// A range's counts may name all that remain: neither runs past its
    /// type nor names nothing.
    #[test]
    fn a_range_of_all_that_remains_is_cut_to_the_texture() {
        assert_eq!(clear_ranges(4, 3, [1, u32::MAX, 2, u32::MAX, 0, 1]), (1..4, 2..3));
    }

    #[test]
    fn a_three_dimensional_clear_visits_each_mip_once() {
        // A 3D resource has one array slice; clear_range uses WSize=u32::MAX
        // for its Texture3D view so that each mip clears the full volume.
        assert_eq!(
            clear_ranges(4, 1, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]),
            (0..4, 0..1)
        );
    }

    /// Which entries give a pooled texture zeros, and how: those that
    /// discard it into a layout its shaders read it in, or read and write
    /// it in. The others are told apart for the count.
    #[test]
    fn a_pooled_texture_discarded_for_shaders_is_given_zeros() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL as DEPTH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED, D3D12_RESOURCE_FLAG_NONE as NONE,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let u = LAYOUT_UNDEFINED;
        for to in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
        ] {
            let taken = |flags, made, format, samples| taken([u, to], flags, made, format, samples);
            assert_eq!(taken(1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared), "layout {to}");
            assert_eq!(taken(1, UNORDERED, R11G11B10, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, TARGET | UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(0, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Kept), "layout {to}");
            assert_eq!(taken(1, TARGET, R11G11B10, 4), Some(Taken::Samples), "layout {to}");
            assert_eq!(taken(1, DEPTH, 40, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(1, NONE, R11G11B10, 1), Some(Taken::Other), "layout {to}");
        }
        for to in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST] {
            assert_eq!(taken([u, to], 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Written), "layout {to}");
        }
        // Not taken into use: it was before, or is let go.
        assert_eq!(taken([LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS], 1, TARGET, R11G11B10, 1), None);
        assert_eq!(taken([LAYOUT_SHADER_RESOURCE, u], 1, TARGET, R11G11B10, 1), None);
        // The host's own constants for the clear's barriers (D3D12's).
        assert_eq!((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET), (0x40, 0x8));
    }

    /// Which pooled textures are made with the render target flag added:
    /// those with unordered access and nothing else the flag would change
    /// the clear route for ([`clearable_with`]).
    #[test]
    fn a_pooled_texture_with_unordered_access_alone_is_made_clearable() {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        const DENY_SHADER_RESOURCE: u32 = 8;
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let any = |_: u32| true;
        assert!(clearable_with(UNORDERED, R11G11B10, 1, any));
        assert!(clearable_with(UNORDERED | DENY_SHADER_RESOURCE, R11G11B10, 1, any));
        // Already a target, or a depth texture: nothing to add.
        assert!(!clearable_with(TARGET | UNORDERED, R11G11B10, 1, any));
        assert!(!clearable_with(DEPTH | UNORDERED, 40, 1, any));
        // No unordered access: it is not copied into either.
        assert!(!clearable_with(0, R11G11B10, 1, any));
        assert!(!clearable_with(TARGET, R11G11B10, 1, any));
        // Several samples, a typeless format, and a format the host does not render to.
        assert!(!clearable_with(UNORDERED, R11G11B10, 4, any));
        assert!(!clearable_with(UNORDERED, RGBA8_TYPELESS, 1, any));
        assert!(!clearable_with(UNORDERED, R11G11B10, 1, |_| false));
        // The host is asked about the texture's own format.
        assert!(clearable_with(UNORDERED, R11G11B10, 1, |format| format == R11G11B10));
        assert!(!clearable_with(UNORDERED, 28, 1, |format| format == R11G11B10));
    }

    /// With the flag a texture the rule takes is given zeros by a clear; a
    /// texture the rule leaves stays on the route it had.
    #[test]
    fn the_flag_the_rule_adds_moves_a_texture_from_the_copy_to_the_clear() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let layout = [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS];
        assert!(clearable_with(4, R11G11B10, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, R11G11B10, 1), Some(Taken::Copied));
        assert_eq!(taken(layout, 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared));
        assert!(!clearable_with(4, RGBA8_TYPELESS, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied));
    }

    #[test]
    fn structure_copy_waits_name_the_copy_stage() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
        };
        assert_eq!(SYNC_BUILD_RTAS, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
        assert_eq!(SYNC_COPY_RTAS, D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
        assert_eq!(ACCESS_RTAS_READ, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32);
        assert_eq!(ACCESS_RTAS_WRITE, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32);

        // Legacy Wine-only path: Wait::StructureCopyBefore / Wait::StructureCopyAfter.
        let legacy_before = Wait::StructureCopyBefore.global();
        assert_eq!(legacy_before.sync[0] & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS), SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(legacy_before.sync[1], SYNC_COPY_RTAS);
        assert_eq!(legacy_before.access, [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ]);

        let legacy_after = Wait::StructureCopyAfter.global();
        assert_eq!(legacy_after.sync[0] & SYNC_COPY_RTAS, SYNC_COPY_RTAS);
        assert_eq!(legacy_after.sync[1], SYNC_ALL);
        assert_eq!(legacy_after.access, [ACCESS_RTAS_WRITE, ACCESS_COMMON]);

        // Opt-in deferred path: vkd3d-proton also needs the copy stage explicitly on both sides.
        let (list, log) = mock_deferred_host_list!();
        begin_rt(&list, false, [(1, 2)].into_iter());
        flush(&list);
        let ops = log.ops.lock().unwrap();
        let [crate::host::pix_test_support::MockListPixOp::Global(before),
             crate::host::pix_test_support::MockListPixOp::Global(after)] = ops.as_slice() else {
            panic!("expected both RT copy barriers, got {ops:?}");
        };
        assert_ne!(before.sync[0] & SYNC_COPY, 0);
        assert_ne!(before.access[0] & ACCESS_COPY_DEST, 0);
        assert_ne!(before.sync[1] & SYNC_COPY_RTAS, 0);
        assert_ne!(before.access[1] & ACCESS_RTAS_READ, 0);
        assert_ne!(before.access[1] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(after.sync[0] & SYNC_COPY_RTAS, 0);
        assert_ne!(after.access[0] & ACCESS_RTAS_WRITE, 0);
    }

    /// The wait is ahead of the one program, on an Intel adapter, unless asked otherwise.
    #[test]
    fn exposure_wait_is_for_one_program_on_intel_adapters() {
        // Unset: by the adapter's vendor.
        assert!(exposure_waits(None, true, EXPOSURE_SUMS));
        assert!(exposure_waits(None, true, "214CAE4F6E1EF745"));
        assert!(!exposure_waits(None, false, EXPOSURE_SUMS));
        // Asked: whatever the adapter.
        assert!(exposure_waits(Some(true), false, EXPOSURE_SUMS));
        assert!(!exposure_waits(Some(false), true, EXPOSURE_SUMS));
        // No other program, however asked: the one before it, the tonemap, none.
        for hash in [EXPOSURE_CLEARS, "6318f669e4f17d65", "", "214cae4f6e1ef74", "214cae4f6e1ef7450"] {
            for asked in [None, Some(true), Some(false)] {
                for intel in [false, true] {
                    assert!(!exposure_waits(asked, intel, hash), "{hash:?} {asked:?} intel={intel}");
                }
            }
        }
    }

    /// The wait is one D3D12 takes as a global barrier, names the compute stage and
    /// unordered access alone, and orders no indirect arguments (it widens nothing).
    #[test]
    fn exposure_wait_is_a_compute_unordered_access_barrier() {
        assert_eq!(EXPOSURE_WAIT.sync, [SYNC_COMPUTE_SHADING; 2]);
        assert_eq!(EXPOSURE_WAIT.access, [ACCESS_UNORDERED_ACCESS; 2]);
        assert!(EXPOSURE_WAIT.global_takes());
        assert!(EXPOSURE_WAIT.known());
        assert!(!EXPOSURE_WAIT.orders_indirect());
        assert_ne!(EXPOSURE_WAIT, FULL);
    }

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
    fn the_exposure_flush_is_for_the_two_programs_on_intel_under_windows() {
        assert_eq!(EXPOSURE_FLUSH.sync, [SYNC_ALL, SYNC_COMPUTE_SHADING]);
        assert_eq!(EXPOSURE_FLUSH.access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(EXPOSURE_FLUSH.global_takes());
        assert!(EXPOSURE_FLUSH.known());
        for hash in [EXPOSURE_SUMS, EXPOSURE_METERS, "E622B718B6D9B057"] {
            assert!(exposure_flushes(None, true, hash), "{hash}");
            assert!(!exposure_flushes(None, false, hash), "{hash}: no other host");
            assert!(exposure_flushes(Some(true), false, hash), "{hash}: asked for");
            assert!(!exposure_flushes(Some(false), true, hash), "{hash}: asked off");
        }
        for asked in [None, Some(true)] {
            assert!(!exposure_flushes(asked, true, EXPOSURE_CLEARS));
            assert!(!exposure_flushes(asked, true, "0000000000000000"));
        }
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

    /// A list's own entries give a layout only where one covers the
    /// subresource, the last of them; with none there is nothing to fall
    /// back on, which [`resolve_subresource_layout`] takes `initial` for.
    #[test]
    fn a_list_states_a_layout_only_for_what_its_entries_cover() {
        let shape = [4, 3, 1];
        let mip_one = ([1, 1, 0, 3, 0, 1], LAYOUT_COPY_DEST);
        let of = |entries: &[([u32; 6], u32)], at| stated_subresource_layout(shape, entries.iter().copied(), at);
        assert_eq!(of(&[], 0), None);
        assert_eq!(of(&[mip_one], 0), None, "another mip's entry");
        assert_eq!(of(&[mip_one], 5), Some(LAYOUT_COPY_DEST), "mip 1 of slice 1");
        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, [mip_one], 0), Some(LAYOUT_COMMON));
        let whole = [(WHOLE, LAYOUT_RENDER_TARGET), (WHOLE, LAYOUT_GENERIC_READ), mip_one];
        assert_eq!(of(&whole, 0), Some(LAYOUT_GENERIC_READ), "the last that covers it");
        assert_eq!(of(&whole, 12), None, "no such subresource");
    }

    /// The pair around a compute read is one D3D12 takes as global
    /// barriers, and orders the compute stage against everything on both
    /// sides. Naming the read behind any access would be refused.
    #[test]
    fn the_global_pair_around_a_compute_read_is_taken_by_the_host() {
        let [before, after] = global_compute_read();
        assert_eq!((before.sync, after.sync), ([0x1, 0x80], [0x80, 0x1]), "ALL, COMPUTE_SHADING, ALL");
        assert_eq!((before.access, after.access), ([0, 0], [0x80, 0]), "any, then SHADER_RESOURCE to any");
        for g in [before, after] {
            assert!(g.global_takes() && g.known(), "{g:?}");
        }
        assert!(!Global { access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], ..before }.global_takes());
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
    fn widen_srv_for_copy_keeps_copy_compatible_shader_reads() {
        assert!(widen_srv_for_copy());
        assert_eq!(made_in(LAYOUT_SHADER_RESOURCE, false), LAYOUT_GENERIC_READ);
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY),
        );
        assert_eq!(
            side(LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_COMPUTE_SHADING | SYNC_COPY),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, false, widen_srv_for_copy()),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_ALL_SHADING | SYNC_COPY),
        );
        assert!(holds(LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COMMON, ACCESS_COPY_SOURCE));
        assert!(!holds(LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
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

        // 1. Narrow title sync and explicit non-zero access are preserved verbatim
        //    for plain shader-resource reads; index-buffer barriers widen with
        //    `SYNC_COMPUTE_SHADING` + `ACCESS_SHADER_RESOURCE` for RT/compute reads.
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
        assert_eq!(r.buffers[0].sync, [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT | SYNC_COMPUTE_SHADING]);
        assert_eq!(r.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER | ACCESS_SHADER_RESOURCE]);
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
        let list_a = 0x5000usize;
        let list_b = 0x6000usize;
        let buf_a = 0x1100usize as *mut core::ffi::c_void;
        let mk = |sync, access| Buffer { sync, access, resource: buf_a, offset: 0, size: u64::MAX };

        // 1. First barrier on a buffer in a fresh command list widens SyncBefore/AccessBefore
        //    to (SYNC_ALL, BUFFER_ACCESS_MASK) to guarantee containment behind any earlier list
        //    in the same ECL (even when recorded out of order), keeping SyncAfter narrow.
        let b1 = tracker.contain_and_update(
            list_a,
            mk([SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT], [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER]),
        );
        assert_eq!(b1.sync, [SYNC_ALL, SYNC_INDEX_INPUT]);
        assert_eq!(b1.access, [BUFFER_ACCESS_MASK, ACCESS_INDEX_BUFFER]);

        // 2. Copy bracket opens with SYNC_ALL (contains SYNC_INDEX_INPUT) and closes to SYNC_ALL.
        let open = tracker.contain_and_update(list_a, mk([SYNC_ALL, SYNC_COPY], [BUFFER_ACCESS_MASK, ACCESS_COPY_SOURCE]));
        assert_eq!(open.sync, [SYNC_ALL, SYNC_COPY]);
        let close = tracker.contain_and_update(list_a, mk([SYNC_COPY, SYNC_ALL], [ACCESS_COPY_SOURCE, BUFFER_ACCESS_MASK]));
        assert_eq!(close.sync, [SYNC_COPY, SYNC_ALL]);

        // 3. Narrow barrier immediately after `close_copy` widens ONLY SyncBefore/AccessBefore
        //    to (SYNC_ALL, BUFFER_ACCESS_MASK) for Sequential Barriers containment, keeping
        //    SyncAfter/AccessAfter narrow!
        let b2 = tracker.contain_and_update(
            list_a,
            mk([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
        );
        assert_eq!(b2.sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);
        assert_eq!(b2.access, [BUFFER_ACCESS_MASK, ACCESS_SHADER_RESOURCE]);

        // 4. Subsequent narrow barrier in the same list whose SyncBefore covers b2's narrow
        //    SyncAfter stays 100% narrow on BOTH sides!
        let b3 = tracker.contain_and_update(
            list_a,
            mk(
                [SYNC_PIXEL_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
            ),
        );
        assert_eq!(b3.sync, [SYNC_PIXEL_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING]);
        assert_eq!(b3.access, [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE]);

        // 5. Follow-up after an indirect-widened barrier widens SyncBefore minimally to
        //    (EXECUTE_INDIRECT | COMPUTE_SHADING) — NOT SYNC_ALL!
        let b4 = tracker.contain_and_update(
            list_a,
            mk([SYNC_EXECUTE_INDIRECT, SYNC_COMPUTE_SHADING], [ACCESS_INDIRECT_ARGUMENT, ACCESS_UNORDERED_ACCESS]),
        );
        assert_eq!(b4.sync, [SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(b4.access, [ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);

        // 6. Another list recorded before `list_a` still gets SYNC_ALL on its first barrier,
        //    so executing `[list_a, list_b]` or `[list_b, list_a]` is always spec-valid.
        let lb1 = tracker.contain_and_update(
            list_b,
            mk([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
        );
        assert_eq!(lb1.sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);
        assert_eq!(lb1.access, [BUFFER_ACCESS_MASK, ACCESS_SHADER_RESOURCE]);
        let lb2 = tracker.contain_and_update(
            list_b,
            mk([SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]),
        );
        assert_eq!(lb2.sync, [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(lb2.access, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);

        // Resetting `list_a` restores fresh-list behavior on reuse.
        tracker.clear_list(list_a);
        let b_reuse = tracker.contain_and_update(
            list_a,
            mk([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
        );
        assert_eq!(b_reuse.sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);

        // Every consecutive pair in the emitted sequence satisfies Sequential Barriers containment.
        for [prev, next] in [[b1, open], [open, close], [close, b2], [b2, b3], [b3, b4], [b4, lb1], [lb1, lb2]] {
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
    fn copy_source_holds_only_compatible_layouts() {
        for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ] {
            assert!(holds(layout, ACCESS_COPY_SOURCE), "layout {layout} should allow COPY_SOURCE");
        }
        for layout in [
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_COPY_DEST,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNDEFINED,
        ] {
            assert!(!holds(layout, ACCESS_COPY_SOURCE), "layout {layout} must be bracketed before COPY_SOURCE");
        }
    }

    #[test]
    fn multi_subresource_nonzero_mip_and_slice_layouts_require_copy_source_bracket() {
        // 4 mips x 3 array slices x 1 plane (12 subresources total)
        let shape = [4, 3, 1];
        let mip2_slice0 = 2; // mip 2, slice 0
        let mip1_slice2 = 1 + 2 * 4; // mip 1, slice 2 => flattened index 9

        let entries = [
            // Whole texture starts in shader resource
            (WHOLE, LAYOUT_SHADER_RESOURCE),
            // Transition mip 2, slice 0 (single-subresource index) to render target
            ([mip2_slice0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            // Transition mips 1..3 of slices 1..3 (range) to UAV
            ([1, 2, 1, 2, 0, 1], LAYOUT_UNORDERED_ACCESS),
            // Unrelated transition on slice 0 mip 0 must not overwrite mip 2 or slice 2
            ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
        ];

        let rt_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip2_slice0).unwrap();
        assert_eq!(rt_layout, LAYOUT_RENDER_TARGET);
        assert!(!holds(rt_layout, ACCESS_COPY_SOURCE));

        let uav_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip1_slice2).unwrap();
        assert_eq!(uav_layout, LAYOUT_UNORDERED_ACCESS);
        assert!(!holds(uav_layout, ACCESS_COPY_SOURCE));

        // Mip 0, slice 0 was moved to COPY_SOURCE and needs no layout bracket
        let copy_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 0).unwrap();
        assert_eq!(copy_layout, LAYOUT_COPY_SOURCE);
        assert!(holds(copy_layout, ACCESS_COPY_SOURCE));

        // Out-of-bounds subresource returns None
        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 12), None);
    }

    #[test]
    fn defined_terminal_after_side_still_cuts_the_next_list() {
        let cases = [
            (LAYOUT_DEPTH_STENCIL_WRITE, false, LAYOUT_DEPTH_STENCIL_WRITE),
            (LAYOUT_DEPTH_STENCIL_READ, false, LAYOUT_DEPTH_STENCIL_READ),
            (LAYOUT_COMMON, false, LAYOUT_COMMON),
            (LAYOUT_SHADER_RESOURCE, false, LAYOUT_GENERIC_READ),
            (LAYOUT_UNORDERED_ACCESS, true, LAYOUT_COMMON),
            (LAYOUT_RENDER_TARGET, false, LAYOUT_RENDER_TARGET),
        ];
        for (layout, depth_unordered, expected_layout) in cases {
            let (native, terminal) = after_side(layout, ACCESS_NO_ACCESS, SYNC_NONE, depth_unordered, true);
            assert_eq!(native, (expected_layout, ACCESS_COMMON, SYNC_ALL));
            let mut scope = std::collections::HashMap::new();
            assert!(!scope_cut(&mut scope, [(1, false, terminal)]));
            assert!(!scope_cut(&mut scope, [(2, false, false)]));
            assert!(scope_cut(&mut scope, [(1, false, false)]), "in-list work must not erase the title's scope end");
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
            check_case("narrow keep_buffer paired with copy & RTAS brackets and containment on D3D12", &mut |l, l7| {
                let mut r_in = Read::default();
                r_in.keep_buffer(
                    enh_buf.as_raw(),
                    Global {
                        sync: [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT],
                        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER],
                    },
                );
                assert_eq!(r_in.buffers[0].sync, [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT | SYNC_COMPUTE_SHADING]);
                assert_eq!(r_in.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDEX_BUFFER | ACCESS_SHADER_RESOURCE]);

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
            // lists submitted in a single `ExecuteCommandLists` batch, recorded
            // OUT OF EXECUTION ORDER (`list_b` recorded first, `list_a` second,
            // executed `[list_a, list_b]`): `list_a` ends in `close_copy`
            // (`SYNC_ALL`), while `list_b`'s first narrow `GROUP_BUFFER` barrier
            // widens SyncBefore to `SYNC_ALL` and its second stays narrow.
            {
                let label = "GROUP_BUFFER narrow Enhanced buffer containment across out-of-order lists in one ECL";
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
                // Record `l7_b` BEFORE `l7_a`, then execute `[cmd_a, cmd_b]`.
                record(&l7_b, &[], &r_b1.buffers, &[]);
                record(&l7_b, &[], &r_b2.buffers, &[]);
                record(&l7_a, &[], &[open_copy], &[]);
                record(&l7_a, &[], &[close_copy], &[]);
                clear_list_buffers(&l7_a);
                clear_list_buffers(&l7_b);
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

        // Batch 2 (non-FULL global): tex_a SRV -> COPY_SOURCE (peephole folds with Batch 1),
        // tex_b UNDEFINED -> UAV (disjoint resource -> joins same batch),
        // buf_a COPY -> UAV (unions into 1 buffer barrier).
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
        cb.push_group(&[], &[b2], &[t2, t_other]);

        assert_eq!(cb.batches.len(), 1);
        assert_eq!(cb.batches[0].globals.len(), 1);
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

        // Pushing FULL into the same batch subsumes both globals and buffers while preserving textures.
        cb.push_group(&[FULL], &[], &[]);
        assert_eq!(cb.batches.len(), 1);
        assert_eq!(cb.batches[0].globals, vec![FULL]);
        assert!(cb.batches[0].buffers.is_empty());
        assert_eq!(cb.batches[0].textures.len(), 2);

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

    #[test]
    fn undefined_discard_and_nonterminal_after_sides_stay_intact() {
        assert_eq!(
            after_side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false, true),
            ((LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE), true),
        );
        assert_eq!(
            after_side(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, false, true),
            ((LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL), false),
        );
        // A malformed NONE with a real access was already normalized by `side`.
        assert_eq!(
            after_side(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_NONE, false, true),
            ((LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_ALL), false),
        );
    }

    #[test]
    fn scope_ends_between_a_discard_and_the_next_use_of_the_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        // A list that takes texture 1 out of UNDEFINED and leaves it
        // UNDEFINED again (before and after SyncNONE) opens the scope.
        assert!(!scope_cut(&mut scope, [(1, true, true)]));
        // Another texture shares the scope.
        assert!(!scope_cut(&mut scope, [(2, false, false)]));
        // Texture 1 again: left with SyncAfter NONE, so a new scope.
        assert!(scope_cut(&mut scope, [(1, true, true)]));
        // The new scope holds only that list's textures.
        assert_eq!(scope.len(), 1);
        assert!(!scope_cut(&mut scope, [(3, true, false)]));
    }

    #[test]
    fn scope_ends_before_sync_before_none_on_a_named_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        // A barrier from UNDEFINED (SyncBefore NONE) on a texture the scope
        // already named.
        assert!(scope_cut(&mut scope, [(1, true, false)]));
        // Plain uses of a named texture never end the scope.
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        assert!(!scope_cut(&mut scope, [(1, false, false), (2, false, false)]));
        // But a use after a SyncAfter NONE does.
        assert!(!scope_cut(&mut scope, [(2, false, true)]));
        assert!(scope_cut(&mut scope, [(2, false, false)]));
    }

    /// The rule of [`scope_cut`] in two passes: the whole list against the
    /// previous lists, then its own accesses added.
    fn scope_cut_in_two_passes(scope: &mut std::collections::HashMap<usize, bool>, named: &[(usize, bool, bool)]) -> bool {
        let cut = named.iter().any(|(t, before_none, _)| scope.get(t).is_some_and(|after_none| *after_none || *before_none));
        if cut {
            scope.clear();
        }
        for &(t, _, after_none) in named {
            *scope.entry(t).or_insert(false) |= after_none;
        }
        cut
    }

    #[test]
    fn scope_cut_matches_the_two_pass_rule_over_random_lists() {
        // xorshift64: the same lists on every run.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) % below
        };
        let (mut cuts, mut kept) = (0, 0);
        for _ in 0..200 {
            let mut one = std::collections::HashMap::new();
            let mut two = std::collections::HashMap::new();
            for _ in 0..40 {
                // Up to 12 of 48 textures, each once, in a random order.
                let mut textures: Vec<usize> = (0..48).collect();
                let named: Vec<(usize, bool, bool)> = (0..next(13))
                    .map(|_| {
                        let t = textures.swap_remove(next(textures.len() as u64) as usize);
                        (t, next(12) == 0, next(12) == 0)
                    })
                    .collect();
                let cut = scope_cut(&mut one, named.iter().copied());
                assert_eq!(cut, scope_cut_in_two_passes(&mut two, &named), "{named:?}");
                assert_eq!(one, two, "{named:?}");
                if cut { cuts += 1 } else { kept += 1 }
            }
        }
        assert!(cuts > 100 && kept > 100, "both outcomes must be tried: {cuts} cuts, {kept} without");
    }

    #[test]
    fn a_cut_found_at_the_last_texture_keeps_only_this_lists_accesses() {
        let mut scope = std::collections::HashMap::new();
        assert!(!scope_cut(&mut scope, [(1, false, false), (2, false, true)]));
        // 1 and 3 are added before 2 shows the cut; 1's entry of the old
        // scope must not leak its state, nor 2's its SyncAfter NONE.
        assert!(scope_cut(&mut scope, [(1, false, true), (3, false, false), (2, false, false)]));
        assert_eq!(scope, std::collections::HashMap::from([(1, true), (3, false), (2, false)]));
    }

    fn tex(resource: usize, sub: u32, from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub: [sub, 0, 0, 0, 0, 0],
            flags,
        }
    }

    /// [`tex`] with a whole subresource range of its own.
    fn ranged(resource: usize, sub: [u32; 6], from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub,
            flags,
        }
    }

    /// Runs [`zeroed_batch`] on a fresh scratch and hands out copies of its
    /// three outputs, so the assertions read typed values.
    fn batch(textures: &[Texture], zeroed: &[usize]) -> (Vec<Texture>, Vec<Texture>, Vec<usize>) {
        let mut scratch = BatchScratch::new();
        zeroed_batch(textures, zeroed, &mut scratch);
        (scratch.first.clone(), scratch.then.clone(), scratch.cleared.clone())
    }

    /// A resource named again after its discard-into-read entry: cleared
    /// once in RENDER_TARGET, the intermediate entries dropped (they would
    /// transition it out of RENDER_TARGET, from a layout it is not in),
    /// and restored straight to the layout its last entry names.
    /// Unrelated entries pass through untouched; a different subresource
    /// range of the same resource never collapses.
    #[test]
    fn a_resource_named_twice_is_cleared_once_and_restored_to_its_final_layout() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, 4, 0),
            tex(0x1000, 0, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 1, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "one clear, at the picked entry");
        assert_eq!(first.len(), 3, "both later same-range entries dropped, the rest kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[0].access[1], ACCESS_RENDER_TARGET);
        assert_eq!(first[0].sync[1], SYNC_RENDER_TARGET);
        assert_eq!(first[1].resource as usize, 0x2000, "the unrelated entry passes through");
        assert_eq!(first[1].layout, textures[2].layout);
        assert_eq!(first[2].sub, textures[4].sub, "another subresource range is not collapsed");
        assert_eq!(first[2].layout, textures[4].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ], "restored to the final layout");
        assert_eq!(then[0].sync[1], textures[3].sync[1]);
        assert_eq!(then[0].access[1], textures[3].access[1]);
    }

    /// The common case is unchanged: a picked entry named nowhere else is
    /// retargeted, cleared, and restored to its own layout.
    #[test]
    fn a_resource_named_once_keeps_its_whole_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0]);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// The overlap predicate: the whole meets every range; two singles meet
    /// only at the same index; a single meets a range without the mip count;
    /// two ranges meet where their mip and slice spans cross.
    #[test]
    fn ranges_overlap_is_whole_and_index_and_span() {
        let whole = WHOLE;
        let s0 = [0, 0, 0, 0, 0, 0];
        let s1 = [1, 0, 0, 0, 0, 0];
        let r12 = [1, 2, 0, 2, 0, 1];
        assert!(ranges_overlap(whole, s1));
        assert!(ranges_overlap(s1, whole));
        assert!(!ranges_overlap(s0, s1), "two different singles are different subresources");
        assert!(ranges_overlap([0, 0, 0, 1, 0, 1], s0), "singles of one index meet whatever the rest of their arrays carry");
        assert!(!ranges_overlap(s0, [1, 0, 0, 1, 0, 1]), "singles of distinct indices do not meet");
        assert!(ranges_overlap(s1, s1));
        assert!(ranges_overlap(s1, r12), "a single cannot be placed against a range without the mip count");
        assert!(ranges_overlap(r12, [2, 2, 1, 2, 0, 1]), "mips 1-2 slices 0-1 meet mips 2-3 slices 1-2");
        assert!(!ranges_overlap(r12, [3, 1, 2, 1, 0, 1]), "mips 1-2 slices 0-1 meet neither mip 3 slice 2");
        assert!(ranges_overlap(r12, r12));
    }

    /// A whole range picked, named again later by a single subresource: the
    /// ranges overlap without being equal, so the batch stays as the title
    /// stated it — no clear, no rewrite, no restore ([`zeroed_batch`]).
    #[test]
    fn an_overlapping_later_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 3);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// Two ranges of one resource that cross — mips 1-2 of slices 0-1 and
    /// mips 2-3 of slices 1-2 meet at mip 2, slice 1 — leave the batch as
    /// the title stated it; ranges that do not cross still collapse into
    /// the picked entry.
    #[test]
    fn crossing_ranges_leave_the_batch_and_disjoint_ones_collapse() {
        let crossing = [2, 2, 1, 2, 0, 1];
        let apart = [3, 1, 2, 1, 0, 1];
        let picked = [1, 2, 0, 2, 0, 1];
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, crossing, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the crossing leaves no clear");
        assert!(then.is_empty(), "the crossing leaves no restore");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, apart, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            ranged(0x1000, picked, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, vec![0], "the disjoint range does not leave the batch");
        assert_eq!(first.len(), 2, "the equal later entry dropped, the disjoint one kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].sub, apart, "the disjoint range passes through");
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ]);
    }

    /// A single subresource against a later range of mips and slices: the
    /// index cannot be placed against the range without the texture's mip
    /// count, so it is taken to meet it and the batch stays as stated.
    #[test]
    fn a_single_subresource_against_a_later_range_is_taken_to_meet_it() {
        let textures = [
            tex(0x1000, 5, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 2, 0, 2, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty());
        assert!(then.is_empty());
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
    }

    /// The single form names one index and ignores the rest of its array
    /// ([`subresource_in_range`]), so two singles of one resource with
    /// different arrays but the same index meet: the pick is not injected,
    /// the batch stands as the title stated it — no clear, no restore, and
    /// the later entry's shader-read-to-copy-source stands against the
    /// layout the resource is actually in ([`zeroed_batch`]).
    #[test]
    fn two_singles_of_one_index_leave_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [0, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the same-index single leaves no clear");
        assert!(then.is_empty(), "the same-index single leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// The boundary: singles of distinct indices are different
    /// subresources, so the pick still collapses — index 0 cleared in
    /// RENDER_TARGET and restored to its own layout, index 1's entry
    /// passing through as stated ([`zeroed_batch`]).
    #[test]
    fn singles_of_distinct_indices_still_collapse() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "distinct indices do not meet: the pick stands");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// Both overlapping entries picked: a whole range and a single
    /// subresource of one resource, both discarded into a read layout.
    /// The first sees the later overlap and the second sees the earlier
    /// one, so neither is injected — no clear, no restore, and every
    /// barrier stands as the title stated it ([`zeroed_batch`]).
    #[test]
    fn both_overlapping_entries_in_the_set_leave_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 1]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// A picked entry whose overlapping range comes first and is no
    /// candidate itself: the symmetric check still sees it, so the batch
    /// stays as the title stated it.
    #[test]
    fn an_overlapping_earlier_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[1]);
        assert!(cleared.is_empty(), "the earlier overlap leaves no clear");
        assert!(then.is_empty(), "the earlier overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// When the clears' view slots cannot be reserved, the injection drops:
    /// the title's own batch stands with nothing cleared and nothing
    /// restored, never a transition through RENDER_TARGET as though the
    /// clear had happened ([`zero_plan`]). Nothing to reserve: the
    /// injection stands without a reservation.
    #[test]
    fn a_failed_view_reserve_leaves_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let mut scratch = BatchScratch::new();
        assert!(
            zero_plan(&textures, &[0], 16, |_| Err(()), &mut scratch).is_none(),
            "the reserve failure drops the injection"
        );
        assert!(zero_plan(&textures, &[0], 16, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0]);
        assert_eq!(scratch.then.len(), 1);
        assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        let calls = std::cell::Cell::new(0);
        zero_plan(&textures, &[0], 0, |_| {
            calls.set(calls.get() + 1);
            Ok(())
        }, &mut scratch)
        .unwrap();
        assert_eq!(calls.get(), 0, "nothing to reserve: no reservation is made");
    }

    /// A failed plan after a planned one carries no stale state: the failure
    /// empties the scratch's clears and restores, so the caller's "nothing
    /// cleared, nothing restored" does not pick up the last call's
    /// ([`zero_plan`]). Without that emptying the next call would clear the
    /// last call's picks a second time and record its restores.
    #[test]
    fn a_failed_plan_after_a_planned_one_carries_no_stale_state() {
        let planned = [tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1)];
        let failed = [tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0)];
        let mut scratch = BatchScratch::new();
        assert!(zero_plan(&planned, &[0], 0, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0], "the planned call clears its pick");
        assert!(zero_plan(&failed, &[0], 16, |_| Err(()), &mut scratch).is_none());
        assert!(scratch.cleared.is_empty(), "the failure leaves no clear behind");
        assert!(scratch.then.is_empty(), "the failure leaves no restore behind");
        assert!(scratch.first.is_empty(), "the failure leaves no rewritten entries behind");
    }

    /// A call that takes a texture into use and lets it go again may take
    /// another of the same memory into use behind it: the first is given no
    /// zeros, which would land in the second.
    #[test]
    fn a_texture_the_call_lets_go_again_is_given_no_zeros() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 2]);
        assert_eq!(cleared, [2]);
        assert_eq!(first.iter().map(|t| t.layout).collect::<Vec<_>>(), [
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
        ]);
        assert_eq!(then.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        let (there, back) = copied_batch(&textures, &[0, 2]);
        assert_eq!(there.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        assert_eq!(back.len(), 1);
    }

    /// The copies' barriers leave from and return to where the title's
    /// chain of the texture ends, once for a texture named twice, and wait
    /// for all work ahead; a range that overlaps another gets none.
    #[test]
    fn zeros_are_copied_in_behind_the_titles_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            tex(0x1000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            ranged(0x2000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
        ];
        let (there, back) = copied_batch(&textures, &[0, 2, 4]);
        assert_eq!((there.len(), back.len()), (1, 1));
        let (there, back) = (there[0], back[0]);
        assert_eq!((there.resource as usize, back.resource as usize), (0x1000, 0x1000));
        assert_eq!((there.layout, back.layout), ([LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST], [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]));
        assert_eq!((there.sync, back.sync), ([SYNC_ALL, SYNC_COPY], [SYNC_COPY, textures[4].sync[1]]));
        assert_eq!((there.access[1], back.access), (ACCESS_COPY_DEST, [ACCESS_COPY_DEST, textures[4].access[1]]));
        assert_eq!((there.flags, back.flags), (0, 0), "the zeros are not discarded");
    }

    /// Zeros wait for the memory's last use where the title's entry waits
    /// for nothing; a wait the title states stays as it is.
    #[test]
    fn zeros_wait_for_what_used_the_memory_before() {
        let mut entry = tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        for (stated, waits) in [(SYNC_NONE, SYNC_ALL), (SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING)] {
            entry.sync = [stated, SYNC_COMPUTE_SHADING];
            entry.access[0] = ACCESS_NO_ACCESS;
            wait_for_the_memory(&mut entry);
            assert_eq!((entry.sync, entry.access[0]), ([waits, SYNC_COMPUTE_SHADING], ACCESS_NO_ACCESS));
        }
    }

    #[test]
    fn zero_texels_retries_a_failed_allocation_next_frame() {
        let zeros = std::sync::OnceLock::new();
        let failed = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(zero_texels_with(&zeros, &failed, || 0, || None), None);
        let retry = || panic!("retried in the same frame");
        assert_eq!(zero_texels_with(&zeros, &failed, || 0, retry), None);
        assert_eq!(zero_texels_with(&zeros, &failed, || 1, || Some(7)), Some(&7));
    }

    #[test]
    fn zero_texels_reuses_the_buffer_without_reading_the_frame() {
        let zeros = std::sync::OnceLock::new();
        let failed = std::sync::atomic::AtomicU64::new(0);
        let first = zero_texels_with(&zeros, &failed, || 5, || Some(7)).unwrap();
        let frame = || panic!("read the frame");
        let next = zero_texels_with(&zeros, &failed, frame, || panic!("allocated again")).unwrap();
        assert!(std::ptr::eq(first, next));
    }

    #[test]
    fn zero_texels_keeps_newer_failed_frame_across_overlapping_and_spanning_failures() {
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
        let zeros = std::sync::OnceLock::new();
        let failed = std::sync::atomic::AtomicU64::new(0);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let (zeros_ref, failed_ref) = (&zeros, &failed);
        std::thread::scope(|s| {
            let worker = s.spawn(move || {
                let res = zero_texels_with(zeros_ref, failed_ref, || 10, || {
                    entered_tx.send(()).expect("signal frame 10 entry");
                    release_rx.recv_timeout(TIMEOUT).expect("wait for frame 11 failure");
                    None
                });
                assert_eq!(res, None);
            });
            entered_rx.recv_timeout(TIMEOUT).expect("frame 10 worker entered make");
            assert_eq!(zero_texels_with(&zeros, &failed, || 11, || None), None);
            release_tx.send(()).expect("release frame 10 worker");
            worker.join().expect("frame 10 worker completed");
        });

        assert_eq!(zero_texels_with(&zeros, &failed, || 11, || panic!("retried in frame 11")), None);
        assert_eq!(zero_texels_with(&zeros, &failed, || 12, || Some(7)), Some(&7));

        let zeros_span = std::sync::OnceLock::new();
        let failed_span = std::sync::atomic::AtomicU64::new(0);
        let frame = std::sync::atomic::AtomicU64::new(20);
        let clock = || frame.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            zero_texels_with(&zeros_span, &failed_span, clock, || {
                frame.store(21, std::sync::atomic::Ordering::Relaxed);
                None
            }),
            None
        );
        assert_eq!(
            zero_texels_with(&zeros_span, &failed_span, clock, || panic!("retried in finish frame 21")),
            None
        );
        frame.store(22, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(zero_texels_with(&zeros_span, &failed_span, clock, || Some(9)), Some(&9));
    }

    /// The boxes of a subresource cover each row of each slice once, none
    /// taking more than the buffer of zeros holds.
    #[test]
    fn boxes_of_zeros_cover_a_subresource_once() {
        // 3840x2160 and 160x90x128 of 8 bytes a texel, one row past a
        // buffer, slices larger than it, and a single texel.
        for (height, depth, pitch) in [(2160, 1, 30720), (90, 128, 1280), (1025, 1, 8192), (1100, 3, 8192), (1, 1, 256)] {
            let mut seen = vec![0u8; (height * depth) as usize];
            for [y, z, rows, slices] in zero_boxes(height, depth, pitch) {
                assert!(u64::from(rows) * u64::from(slices) * u64::from(pitch) <= ZERO_TEXELS);
                for z in z..z + slices {
                    for y in y..y + rows {
                        seen[(z * height + y) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{height} rows, {depth} slices of {pitch} bytes a row");
        }
        assert_eq!(zero_boxes(2160, 1, 30720).count(), 8);
        assert_eq!(zero_boxes(90, 128, 1280).count(), 2);
    }

    /// Every texture dimension the allocator places a render target in has
    /// a view kind, so no pooled target's clear is silently skipped; a
    /// buffer is no render target.
    #[test]
    fn every_texture_dimension_has_a_render_target_view_kind() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, false), Some(RtvKind::Texture1D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, true), Some(RtvKind::Texture1DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, false), Some(RtvKind::Texture2D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, true), Some(RtvKind::Texture2DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE3D, true), Some(RtvKind::Texture3D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_BUFFER, false), None);
    }

    #[test]
    fn window_visibility_orders_its_writes_for_later_consumers() {
        let order = Wait::after_compute("a1f6cdf8874960a9").unwrap().global();
        assert!(order.global_takes() && order.orders_indirect());
        assert_eq!(order.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL]);
        assert_eq!(order.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]);
        assert!(Wait::after_compute("577248728544d74b").is_none());
    }

    #[test]
    fn barrier_batch_full_global_subsumes_buffer_barriers() {
        let buf_a = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: 0x1000usize as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        };
        let buf_b = Buffer {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
            resource: 0x2000usize as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        };
        // Case 1: buffers pushed before FULL are cleared once FULL arrives.
        let mut coalesced = CoalescedBarriers::default();
        coalesced.push_group(&[], &[buf_a], &[]);
        assert_eq!(coalesced.batches.len(), 1);
        assert_eq!(coalesced.batches[0].buffers.len(), 1);
        assert!(coalesced.has_buffers());
        assert!(!coalesced.has_textures());
        assert!(!coalesced.ends_with_full_global());
        coalesced.push_group(&[FULL], &[], &[]);
        assert_eq!(coalesced.batches.len(), 1);
        assert_eq!(coalesced.batches[0].globals, vec![FULL]);
        assert!(coalesced.batches[0].buffers.is_empty());
        assert!(!coalesced.has_buffers());
        assert!(coalesced.ends_with_full_global());

        // Case 2: buffers pushed after FULL in the same batch are dropped.
        coalesced.push_group(&[], &[buf_b], &[]);
        assert_eq!(coalesced.batches.len(), 1);
        assert_eq!(coalesced.batches[0].globals, vec![FULL]);
        assert!(coalesced.batches[0].buffers.is_empty());
    }

    #[test]
    fn deferred_rt_post_buffers_merge_into_flush_and_overlap_is_narrow() {
        use crate::host::pix_test_support::MockListPixOp;
        let (list, log) = mock_deferred_host_list!();

        // Narrow mid-batch overlap barrier stays strictly within SYNC_BUILD_RTAS.
        let overlap = rt_build_overlap_global();
        assert_eq!(overlap.sync, [SYNC_BUILD_RTAS, SYNC_BUILD_RTAS]);
        assert_eq!(overlap.access, [RT_WRITES, RT_WRITES | ACCESS_RTAS_READ]);

        begin_rt(&list, false, [(100, 200)].into_iter());
        let after_begin = log.ops.lock().unwrap().len();
        assert_eq!(after_begin, 1);

        // Defer a ScratchOnly post-build Enhanced buffer barrier with non-zero access masks.
        let scratch_buf = Buffer {
            sync: [SYNC_COMPUTE_SHADING | SYNC_BUILD_RTAS, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, BUFFER_ACCESS_MASK],
            resource: 0x3000usize as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        };
        defer_rt_post_buffers(&list, &[scratch_buf], false);
        // Nothing emitted yet: deferred until flush/close.
        assert_eq!(log.ops.lock().unwrap().len(), after_begin);

        // Flush emits rt_post_global + deferred buffer barrier together in one Barrier call
        // (mock logs one Global op and one Barrier(1) op for the two barrier groups).
        flush(&list);
        {
            let ops = log.ops.lock().unwrap();
            assert_eq!(ops.len(), after_begin + 2);
            assert_eq!(ops[after_begin], MockListPixOp::Global(rt_post_global(false)));
            assert_eq!(ops[after_begin + 1], MockListPixOp::Barrier(1));
        }

        // Mid-batch overlap emits the narrow SYNC_BUILD_RTAS -> SYNC_BUILD_RTAS global barrier.
        rt_build_overlap(&list);
        {
            let ops = log.ops.lock().unwrap();
            assert_eq!(*ops.last().unwrap(), MockListPixOp::Global(overlap));
        }

        // MAX_RT_RANGES raised to 256 so 128 disjoint BLAS builds share one batch.
        assert_eq!(MAX_RT_RANGES, 256);

        list.close();
        log.assert_no_failures();
    }
}
