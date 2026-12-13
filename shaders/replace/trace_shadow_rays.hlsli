// trace_shadow_rays.hlsli: the trace of the light shadow passes' CS_TraceShadowRays programs, shared by
// the replacements of _Full (07c93bfb77fecebb), _Eighth (96ccb14ef981fd85), _Quarter (0e64f14fae060d04),
// _Half (002e93a6cc2aa355) and FullAdaptive (dbdbf36298727135). Each program runs it twice per trace, on two
// copies of it: on the structure the light record's view-heap slot names, and on the pass's fixed view when
// that slot is 0 (dbdb has two traces, so four copies).
//
// What is shared and why it may be:
// - the walk is a host ray query with the console walk's flags and mask, the same in all twelve copies (the
//   readings' site tables: flags 0x14, mask 0xD5, the opaque test live, a commit ends the walk), and its
//   stop, the literal cap 0xFFFF in all twelve (shadow_rays_trace_at);
// - the candidate body is 07c9's translated code (its unmatched path, console 0x33E8-0x4220; the matched
//   path 0x257C-0x33E0 is the same code, cdiff 633 of 640 instructions, apart from the reject and the dead
//   test below). The 32-bit programs' bodies are the same loads, constants and samples (signature
//   comparison 0.877 with 07c9's; 0e64 and 002e are 96cc's code). Where they differ, the host takes what
//   this text does:
//   - 96cc and 0e64 read the UV buffer's second-stream stride (0e64 also its base) from the first lane
//     outside a waterfall loop (96cc 0x34B8, 0e64 0x346C/0x3470); 07c9's code, used here, reads each
//     lane's own;
//   - the 32-bit forms branch on the owner match for the whole wave (96cc 0x2A68-0x2A6C) and read the
//     instance's fields at scalar addresses: on the console every lane in a body is at one instance (the
//     top level is walked wave-coherently); on the host each lane has its own candidate, and the match,
//     the reject and the instance's fields are the lane's own;
//   - the console's waterfall loops over per-lane descriptors are the lane's own descriptor, indexed per
//     lane (NonUniformResourceIndex).
//
// The names are the decompile's numbers of 07c9's translation, its descriptor-heap
// arrays put back as ResourceDescriptorHeap (README "Descriptors").

#include "view_heap_layout.hlsli"

struct BindlessCBV_1_1_1
{
    float4 _m0[4096];
};

// A table's constant view, by its dword of the table's list (t252): with the top bit set its constants lie in
// the heap view (the raw view of the title's graphics heap as the card reads it in place, at the view heap
// slot after the null slot that ends the title's slots) at the offset in its low 28 bits times 16; otherwise
// the dword is the slot of a raw view that begins at them. Row `row` of them (16 bytes).
float4 table_cbv(uint e, uint row)
{
    bool placed = (e >> 31u) != 0u;
    ByteAddressBuffer b = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    return asfloat(b.Load4((placed ? (e << 4u) : 0u) + (row << 4u)));
}
// The bytes (0, 4, 8 or 12) by which the raw view at each host view heap slot begins before the
// console's view (larp_shader::emit::SLOT_SHIFTS, t253 space1): added to every byte offset through a
// view from the heap, except where the sum passes 2^32, as the translation does.
ByteAddressBuffer view_shifts : register(t253, space1);
uint slot_shift(uint slot) { return view_shifts.Load<uint>(min(slot, 2097151u) * 4u); }
uint shifted_by(uint s, uint off) { uint b = off + s; return b < s ? off : b; }
uint shifted(uint slot, uint off) { return shifted_by(slot_shift(slot), off); }
// Whether view heap slot `slot` (a light record's) shows a host ray-tracing structure: one of the title's
// slots whose shift is the structure mark (larp_shader::emit::SHIFT_STRUCTURE), which the layer writes with
// the slot's structure view and only then. Any other slot is not traced (the ray misses): a texture, buffer
// or null view read as a structure is undefined, and on AMD RDNA 2 the walk took its bytes as a node
// address and page-faulted or hung the GPU at the world's first frames.
static const uint SHIFT_STRUCTURE = 0x80u;
bool shows_structure(uint slot) { return slot < TITLE_LIMIT && view_shifts.Load<uint>(slot * 4) == SHIFT_STRUCTURE; }
ByteAddressBuffer heap_srv_raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_uav_raw(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darray(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buf(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float> heap_rwtex2d_float(uint i) { RWTexture2D<float> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtex2d(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float> heap_rwbuf_float(uint i) { RWBuffer<float> r = ResourceDescriptorHeap[i]; return r; }

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

// What the pass gives every candidate of one lane's ray (the program's registers, set before the walk).
struct ShadowRaysPass
{
    uint records;     // heap slot of the records R (slot 0 +0x280), clamped as the translation clamps it
    uint palette;     // heap slot of the palette of alpha test 2 (slot 0 +0x1C0)
    uint key52;       // owner key ((record +0x24 << 5) & 0xFFE00000) | (record +0x6C & 0x1FFFFF): 07c9 s52
    uint key53;       // (record +0x6C bit 23 ? 0x80000000 : 0) | bfe(record +0x8C, 3, 21): 07c9 s53
    float lod_scale;  // the LOD's factor of t: 07c9 v26
    float3 zero_term; // the vector whose length enters the LOD times 0 (07c9 v19 v20 v21, the origin)
};

// A candidate as the body reads it: the query's candidate getters.
struct ShadowRaysCandidate
{
    float t;           // v50: CandidateTriangleRayT
    float i;           // v59, I / den: CandidateTriangleBarycentrics().x
    float j;           // v60, J / den: CandidateTriangleBarycentrics().y
    uint contribution; // instance +52 & 0xFFFFFF: CandidateInstanceContributionToHitGroupIndex
    uint geometry;     // triangle +48 >> 8: CandidateGeometryIndex
    uint instance_id;  // instance +48 & 0xFFFFFF: CandidateInstanceID
    uint primitive;    // triangle +52 / +56 by the pointer's kind: CandidatePrimitiveIndex
};

// What the code after the walk reads (07c9 "Live at X"): the hit, t, I and J, and through the committed
// pointers the contribution, the geometry index and the primitive index; and the hit kind the commit writes
// (07c9 v37, 96cc v14: 0xFE front face, 0xFF back face, CommittedTriangleFrontFace), 0 when nothing is committed.
// And what the walk's stop leaves (shadow_rays_trace_at): `count`, the candidate loop's passes (the 32-bit
// programs' count register, which X tests > 0xFFFE: 96cc v38, 0e64 v36, 002e v31, dbdb v34 / v35), and `cap`,
// all ones where the loop stopped at the cap, else 0 (07c9 v53, which X tests == -1).
struct ShadowRaysHit
{
    bool hit;
    float t;
    float i;
    float j;
    uint contribution;
    uint geometry;
    uint primitive;
    uint kind;
    uint count;
    uint cap;
};

// The candidate body (07c9 C 0x2450, J 0x4224): 0xFFFFFFFF commits the candidate, 0 rejects it. `kind` is the
// hit kind the walk holds at its entry and `bound` the t the matched path compares with (below).
// `rec_buf` and `rec_shift` are hoisted once per trace from `p.records`.
uint shadow_rays_body_fast(ShadowRaysCandidate c, ShadowRaysPass p, ByteAddressBuffer rec_buf, uint rec_shift,
                           SamplerState s0, uint kind, float bound)
{
    uint _10174 = c.contribution; // instance +52 (0x2484)
    uint _10176 = 16383u & _10174;
    uint _10272 = c.geometry; // triangle +48 >> 8 (0x24E8; instance +60, 0x24B8, only its base)
    uint _10278 = _10272 + _10176; // r (0x250C)
    uint _10280 = ((16777215u & _10174) >> 20u) & 15u;
    uint _10331 = 16777215u & c.instance_id; // instance +48 & 0xFFFFFF (0x2518)
    uint _10336 = (((_10331 >> 7u) & 131071u) << 4u) | _10280;
    // The owner match (0x2510-0x2574). Check before loading R[r] so self-shadow rejects skip memory loads.
    bool _10339 = (p.key53 & 2147483647u) == _10336;
    bool _10340 = p.key52 == (((_10331 & 127u) << 21u) | _10336);
    if ((_10339 || _10340) && (((p.key53 >> 31u) != 0u) || ((kind == 254u) && (bound < c.t))))
    {
        return 0u;
    }

    uint _10316 = _10278 * 116u;
    uint _10329 = rec_buf.Load<uint>(shifted_by(rec_shift, (min(_10316, 2147483584u) >> 2u) * 4u)); // R[r] +0 (0x2524)
    // The decision (both paths): reject when R +0 & 0x3C000; commit when !(0 < R +84); else alpha test 1,
    // and alpha test 2 when it passes and R +0 bit 18 is set.
    if (0u != (245760u & _10329))
    {
        return 0u;
    }
    float alpha_thresh = asfloat(rec_buf.Load<uint>(shifted_by(rec_shift, (min(_10316 + 84u, 2147483584u) >> 2u) * 4u)));
    if (!(0.0f < alpha_thresh))
    {
        return 4294967295u;
    }

    // Load R[r] +4 (flags), +12 (index buffer slot), +16 (UV buffer slot) in one Load4.
    uint4 rec_4_16 = rec_buf.Load4(shifted_by(rec_shift, (min(_10316 + 4u, 2147483584u) >> 2u) * 4u));
    bool _11933 = 1u == (1u & (rec_4_16.x >> 6u));
    uint _11832 = min(min(((rec_4_16.z << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT);
    uint _11938 = min(min(((rec_4_16.w << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT);

    // Index buffer: hoist shift and NonUniformResourceIndex handle once, vectorize contiguous pairs to Load2.
    uint ib_shift = slot_shift(_11832);
    ByteAddressBuffer ib = heap_srv_raw(NonUniformResourceIndex(_11832));
    uint2 _11842 = ib.Load2(shifted_by(ib_shift, 0u));
    uint _11849 = ((_11842.x << 4u) & 2097136u) | 12u;
    uint _11857 = ib.Load<uint>(shifted_by(ib_shift, (min(((c.primitive << 2u) + _11849), 2147483584u) >> 2u) * 4u));
    uint _11862 = min((12u + (32752u & (_11857 >> 17u))), 2147483584u) >> 2u;
    uint2 _11869 = ib.Load2(shifted_by(ib_shift, _11862 * 4u));
    uint _11882 = (_11849 + (_11842.y << 2u)) + ((((_11869.x << 2u) & 65536u) | (65535u & _11869.y)) << 1u);
    uint _11884 = _11882 + (254u & (_11857 << 1u));
    uint _11891 = ib.Load<uint>(shifted_by(ib_shift, (min((2147483644u & _11884), 2147483584u) >> 2u) * 4u));
    uint _11898 = _11882 + (254u & (_11857 >> 6u));
    uint _11900 = (1u == (1u & (_11884 >> 1u))) ? (_11891 >> 16u) : (65535u & _11891);
    uint _11907 = ib.Load<uint>(shifted_by(ib_shift, (min((2147483644u & _11898), 2147483584u) >> 2u) * 4u));
    uint _11914 = _11882 + (254u & (_11857 >> 13u));
    uint _11923 = ib.Load<uint>(shifted_by(ib_shift, (min((2147483644u & _11914), 2147483584u) >> 2u) * 4u));
    uint _11932 = (1u == (1u & (_11914 >> 1u))) ? (_11923 >> 16u) : (65535u & _11923);

    // UV buffer: hoist shift and NonUniformResourceIndex handle once; single branch on format; hoist offset 124 scale load.
    uint uv_shift = slot_shift(_11938);
    ByteAddressBuffer uv_buf = heap_srv_raw(NonUniformResourceIndex(_11938));
    uint _11944 = uv_buf.Load<uint>(shifted_by(uv_shift, 12u));
    uint _11948 = 33554428u & (_11944 >> 7u);
    uint _11954 = 60u & (_11944 >> 3u);
    bool _11950 = 2u == (15u & _11944);
    uint _11952 = ((_11933 ? _11932 : _11900) << 8u) >> 8u;
    uint _12005 = (((1u == (1u & (_11898 >> 1u))) ? (_11907 >> 16u) : (65535u & _11907)) << 8u) >> 8u;
    uint _12056 = ((_11933 ? _11900 : _11932) << 8u) >> 8u;
    uint _11956 = (_11952 * _11954) + _11948;
    uint _12007 = (_12005 * _11954) + _11948;
    uint _12058 = (_12056 * _11954) + _11948;
    float2 uv0, uv1, uv2;
    if (_11950)
    {
        uv0 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_11956, 2147483584u) >> 2u) * 4u)));
        uv1 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_12007, 2147483584u) >> 2u) * 4u)));
        uv2 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_12058, 2147483584u) >> 2u) * 4u)));
    }
    else
    {
        float uv_scale = asfloat(uv_buf.Load<uint>(shifted_by(uv_shift, 124u)));
        uint p0 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_11956, 2147483584u) >> 2u) * 4u));
        uint p1 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_12007, 2147483584u) >> 2u) * 4u));
        uint p2 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_12058, 2147483584u) >> 2u) * 4u));
        uv0 = uv_scale * max(float2(int2(int(p0 << 16u) >> 16, int(p0) >> 16)) / 32767.0f, -1.0f);
        uv1 = uv_scale * max(float2(int2(int(p1 << 16u) >> 16, int(p1) >> 16)) / 32767.0f, -1.0f);
        uv2 = uv_scale * max(float2(int2(int(p2 << 16u) >> 16, int(p2) >> 16)) / 32767.0f, -1.0f);
    }

    float _11829 = (1.0f - c.i) - c.j;
    float2 uv = mad(c.j, uv2, mad(_11829, uv0, c.i * uv1));
    uint _12140 = min((_10316 + 68u), 2147483584u) >> 2u;
    float4 _12153 = asfloat(rec_buf.Load4(shifted_by(rec_shift, _12140 * 4u)));
    uint _12165 = rec_buf.Load<uint>(shifted_by(rec_shift, (min((_10316 + 52u), 2147483584u) >> 2u) * 4u));
    float2 uv_mapped = mad(_12153.xy, uv, _12153.zw);
    // p.zero_term is the ray origin (already non-NaN guarded); sqrt(dot(origin, origin)) * 0.0f is 0.0f.
    float _12175 = p.lod_scale * c.t;

    // The texture's size and levels (console 0x2D60-0x2E80): hoist single non-uniform handle for GetDimensions + SampleLevel.
    Texture2D<float4> alpha_tex = heap_tex2d(NonUniformResourceIndex(min(min(((_12165 << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT)));
    uint _12242;
    uint2 _12192 = spvTextureSize(alpha_tex, 0u, _12242);
    uint _12195 = _12192.x - 1u;
    uint _12184 = ((_12195 << 30u) >> 30u) | ((((_12195 >> 2u) & 16383u) | ((_12192.y - 1u) << 14u)) << 2u);
    uint _12229 = (((((_12192.x - 1u) >> 2u) & 16383u) | ((_12192.y - 1u) << 14u)) >> 14u) & 65535u;
    uint _12247 = ((2415923116u | ((_12242 - 1u) << 16u)) >> 12u) & 15u;
    uint _12250 = _12247 & 31u;
    float _12253 = _12175 + _12175;
    float _12254 = float(int((_12229 + 1u) >> _12250));
    float _12256 = float(int((((_12184 << 16u) >> 16u) + 1u) >> _12250));
    uint _12260 = asuint(_12256) | asuint(_12254);
    float _12266 = 7.0f + log2(_12253);
    float _12271 = ((asuint(_12266) & 2147483647u) == 0u) ? 0.0f : max(0.0f, _12266);
    float _12273 = (-1.0f) + log2(((_12260 & 2147483647u) == 0u) ? asfloat(_12260) : min(_12256, _12254));
    float _12274 = (-5.0f) + _12273;
    float _12279 = ((asuint(_12274) & 2147483647u) == 0u) ? 0.0f : max(0.0f, _12274);
    uint _12282 = asuint(_12271) | asuint(_12279);
    float _12286 = ((_12282 & 2147483647u) == 0u) ? asfloat(_12282) : min(_12271, _12279);
    float _12296 = alpha_tex.SampleLevel(s0, uv_mapped, _12286).w;
    bool _12299 = _12296 >= alpha_thresh;
    if (!_12299)
    {
        return 0u;
    }
    bool _12301 = 1u == (1u & (_10329 >> 18u));
    if (!_12301)
    {
        return 4294967295u;
    }

    // Alpha test 2: hoist palette shift/handle and vectorize palette Load3 + UV Load2.
    uint _12310 = uv_buf.Load<uint>(shifted_by(uv_shift, 4u));
    uint _12315 = uv_buf.Load<uint>(shifted_by(uv_shift, 16u));
    uint pal_shift = slot_shift(p.palette);
    ByteAddressBuffer pal_buf = heap_srv_raw(p.palette);
    uint _12350 = 33554428u & (_12315 >> 7u);
    uint _12354 = 60u & (_12315 >> 3u);
    bool _12352 = 2u == (15u & _12315);
    uint _12364 = rec_buf.Load<uint>(shifted_by(rec_shift, (min((_10316 + 56u), 2147483584u) >> 2u) * 4u));
    float _12368 = 0.0039215688593685626983642578125f * float((uv_buf.Load<uint>(shifted_by(uv_shift, (min((((60u & (_12310 >> 3u)) * _11952) + (33554428u & (_12310 >> 7u))), 2147483584u) >> 2u) * 4u)) >> 8u) & 255u);
    uint _12372 = _12364 + (uint(63.0f * _12368) << 4u);
    float3 _12386 = asfloat(pal_buf.Load3(shifted_by(pal_shift, (min((656u + _12372), 2147483584u) >> 2u) * 4u)));
    float3 _12402 = asfloat(pal_buf.Load3(shifted_by(pal_shift, (min((528u + _12372), 2147483584u) >> 2u) * 4u)));
    uint _12356 = (_12354 * _11952) + _12350;
    uint _12457 = (_12354 * _12005) + _12350;
    uint _12504 = (_12354 * _12056) + _12350;
    float2 uv2_0, uv2_1, uv2_2;
    if (_12352)
    {
        uv2_0 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_12356, 2147483584u) >> 2u) * 4u)));
        uv2_1 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_12457, 2147483584u) >> 2u) * 4u)));
        uv2_2 = asfloat(uv_buf.Load2(shifted_by(uv_shift, (min(_12504, 2147483584u) >> 2u) * 4u)));
    }
    else
    {
        float uv2_scale = asfloat(uv_buf.Load<uint>(shifted_by(uv_shift, 124u)));
        uint q0 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_12356, 2147483584u) >> 2u) * 4u));
        uint q1 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_12457, 2147483584u) >> 2u) * 4u));
        uint q2 = uv_buf.Load<uint>(shifted_by(uv_shift, (min(_12504, 2147483584u) >> 2u) * 4u));
        uv2_0 = uv2_scale * max(float2(int2(int(q0 << 16u) >> 16, int(q0) >> 16)) / 32767.0f, -1.0f);
        uv2_1 = uv2_scale * max(float2(int2(int(q1 << 16u) >> 16, int(q1) >> 16)) / 32767.0f, -1.0f);
        uv2_2 = uv2_scale * max(float2(int2(int(q2 << 16u) >> 16, int(q2) >> 16)) / 32767.0f, -1.0f);
    }
    float2 uv2_interp = mad(c.j, uv2_2, mad(_11829, uv2_0, c.i * uv2_1));
    float _12586 = mad(_12402.y, uv2_interp.y, mad(_12402.x, uv2_interp.x, _12402.z));
    float _12587 = mad(_12386.y, uv2_interp.y, mad(_12386.x, uv2_interp.x, _12386.z));
    uint pal_tex_slot = min(min(((pal_buf.Load<uint>(shifted_by(pal_shift, (min((1936u + _12372), 2147483584u) >> 2u) * 4u)) << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT);
    return (0.125f <= heap_tex2d(NonUniformResourceIndex(pal_tex_slot)).SampleLevel(s0, float2(_12586, _12587), _12286).w) ? 4294967295u : 0u;
}

uint shadow_rays_body_at(ShadowRaysCandidate c, ShadowRaysPass p, SamplerState s0, uint kind, float bound)
{
    return shadow_rays_body_fast(c, p, heap_srv_raw(p.records), slot_shift(p.records), s0, kind, bound);
}

// The body of a walk entered with hit kind 0 (the four programs above): the matched path's test always passes.
uint shadow_rays_body(ShadowRaysCandidate c, ShadowRaysPass p, SamplerState s0)
{
    return shadow_rays_body_at(c, p, s0, 0u, 0.0f);
}

// No hit: what X reads after a walk that commits nothing (t is t max, I, J and the pointers 0), and a count of
// 0 below the cap.
ShadowRaysHit shadow_rays_miss(float tmax)
{
    ShadowRaysHit h;
    h.hit = false;
    h.t = tmax;
    h.i = 0.0f;
    h.j = 0.0f;
    h.contribution = 0u;
    h.geometry = 0u;
    h.primitive = 0u;
    h.kind = 0u;
    h.count = 0u;
    h.cap = 0u;
    return h;
}

// One copy's walk (07c9 heap copy: E 0x1E08, W [0x1E00, 0x4398), X 0x4398; the fixed copy the same at
// +0x2A00) as a host ray query on `scene`.
// - Flags 0x14: ACCEPT_FIRST_HIT_AND_END_SEARCH (a commit, opaque or from the body, takes the lane out of
//   the walk, 0x4388-0x4390) and CULL_BACK_FACING_TRIANGLES (cull multiplier 1, 0x232C; the instance's
//   flags enter as D3D12 uses them). No opacity flag: the opaque test is live (triangle +48 bit 0 and the
//   instance's flags, 0x2400-0x2444), so the host decides from the geometry's and the instance's flags,
//   and only non-opaque candidates reach the body. Mask 0xD5 (instance +48 & 0xD5000000, 0x21B4).
// - The ray: [t min, t max) on the console (0x23D0, 0x23E0), [t min, t max] on the host; a candidate at
//   exactly t max may differ. D3D12 takes no t min below 0: the host traces
//   [max(t min, 0), t max], so a candidate in [t min, 0) is not found. A ray with a NaN, or with no
//   range left, is not traced; the console's walk finds nothing in an empty range either.
// - The root load (header +48) is the constant 1: the root skip of the 32-bit form is never taken.
// - The stop: every walk of the five programs counts its passes and leaves at a count of 0xFFFF, a literal in
//   the code, and X counts a capped lane as a hit. 07c9 counts the wave's passes (s19 += 1, then
//   `s_cmpk_gt_u32 s19, 0xfffe` before the pass's node test: 0x1FC4/0x1FCC, fixed 0x49C4/0x49CC; the lanes
//   still in the walk get v53 = -1 and leave it), and X tests v53 == -1 (0x43A0, 0x6DA0). The 32-bit forms
//   count each lane's node visits (+1 at each top- and bottom-level pass) and end the lane after the pass
//   when !(0xFFFF > count) (`v_cmp_gt_u32 0xffff, count`: 96cc v38 0x4794, fixed 0x722C; 0e64 v36 0x4744,
//   0x71E4; 002e v31 0x468C, 0x712C; dbdb trace 1 v34 0x4824, v35 0x7374, trace 2 v34 0xCC34, v35 0xF754),
//   and X tests count > 0xFFFE (96cc 0x7334, 0x76E4; 0e64 0x72EC, 0x769C; 002e 0x7234, 0x75E4; dbdb 0x74A4,
//   0x788C, 0xF854, 0xFB7C). A capped lane has nothing committed (a commit ends the walk first), so X reads
//   the committed pointers as 0: the console's hit path then reads the structure's header through them, which
//   the host has not; the host gives what the query holds, the miss's values (t max; I, J, contribution,
//   geometry, primitive and kind 0). Here the candidate loop counts its passes from 0, one per candidate,
//   and before a candidate's body ends the query at count > 0xFFFE (the same test as 0xFFFF > count failing),
//   with `count` and `cap` (all ones) in the result. A pass of the console's walk is a node visit and a pass
//   of the candidate loop is a candidate, and a ray has at most as many candidates as node visits (07c9: as
//   the wave has passes): so the host's stop never ends a ray the console would not have ended, and it may
//   let one go on that the console would have ended.
// - The LDS stack and the walk's registers are gone with the walk.
// - `kind` and `bound`: the hit kind the walk is entered with and the matched path's bound (shadow_rays_body_at).
ShadowRaysHit shadow_rays_trace_at(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                   float tmax, ShadowRaysPass p, SamplerState s0, uint kind, float bound)
{
    ShadowRaysHit h = shadow_rays_miss(tmax);
    float t0 = max(tmin, 0.0f);
    if (!(t0 < tmax) || isnan(tmin) || any(isnan(origin)) || any(isnan(direction)))
    {
        return h;
    }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    RayDesc ray = { origin, t0, direction, tmax };
    q.TraceRayInline(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xD5u, ray);
    // Hoist loop-invariant records buffer handle and slot shift outside the candidate loop.
    ByteAddressBuffer rec_buf = heap_srv_raw(p.records);
    uint rec_shift = slot_shift(p.records);
    while (q.Proceed())
    {
        // The stop (above): a capped lane leaves with nothing committed.
        h.count += 1u;
        if (h.count > 65534u)
        {
            h.cap = 4294967295u;
            q.Abort();
            break;
        }
        // A non-opaque candidate: the body (C 0x2450 to J 0x4224).
        ShadowRaysCandidate c;
        c.t = q.CandidateTriangleRayT();
        float2 b = q.CandidateTriangleBarycentrics();
        c.i = b.x;
        c.j = b.y;
        c.contribution = q.CandidateInstanceContributionToHitGroupIndex();
        c.geometry = q.CandidateGeometryIndex();
        c.instance_id = q.CandidateInstanceID();
        c.primitive = q.CandidatePrimitiveIndex();
        // J (0x4224): v65 == -1 commits; the commit ends the lane's walk.
        if (shadow_rays_body_fast(c, p, rec_buf, rec_shift, s0, kind, bound) == 4294967295u)
        {
            q.CommitNonOpaqueTriangleHit();
            q.Abort();
        }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        h.hit = true;
        h.t = q.CommittedRayT();
        float2 b = q.CommittedTriangleBarycentrics();
        h.i = b.x;
        h.j = b.y;
        h.contribution = q.CommittedInstanceContributionToHitGroupIndex();
        h.geometry = q.CommittedGeometryIndex();
        h.primitive = q.CommittedPrimitiveIndex();
        h.kind = q.CommittedTriangleFrontFace() ? 254u : 255u;
    }
    return h;
}

// A walk entered with hit kind 0 (the four programs above).
ShadowRaysHit shadow_rays_trace(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                float tmax, ShadowRaysPass p, SamplerState s0)
{
    return shadow_rays_trace_at(scene, origin, tmin, direction, tmax, p, s0, 0u, 0.0f);
}
