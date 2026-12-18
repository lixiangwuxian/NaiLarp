use std::cell::{Cell, RefCell};

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;

use super::{Fallback, GraphicsState, with_rect_fallback};

/// A state with one input element per record: `[semantic_index, format,
/// input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`.
fn state_with(fields: &[[u32; 6]]) -> GraphicsState {
    let names: Vec<_> = fields
        .iter()
        .map(|f| std::ffi::CString::new(format!("SEM{}", f[0])).unwrap())
        .collect();
    let mut graphics = GraphicsState::default();
    graphics.set_input_layout(names, fields.iter().copied());
    graphics
}

const PER_VERTEX: u32 = 0;

#[test]
fn elements_keeps_the_offsets_of_valid_records() {
    // A 4-byte format at offset 16, then an appended 4-byte element: the
    // offsets the pre-fix code produced must be the ones it still produces.
    let graphics = state_with(&[
        [0, 41, 0, 16, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, 16);
    assert_eq!(elements[1].offset, 20);
    assert_eq!(elements[0].slot, 0);
    assert_eq!(elements[1].slot, 0);
}

#[test]
fn elements_saturates_the_running_offset_near_u32_max() {
    // A record with AlignedByteOffset = u32::MAX - 1 and a 4-byte format,
    // then an appended element: pre-fix the running offset panicked in
    // debug and wrapped to 2 in release, so the appended element read
    // offset 2; it must now saturate at u32::MAX.
    let graphics = state_with(&[
        [0, 41, 0, u32::MAX - 1, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, u32::MAX - 1);
    assert_eq!(elements[1].offset, u32::MAX);
}

/// What a creation does: made, refused by the host, or passed over
/// because its blob is on disk (`super::super::blobs::unless_on_disk`).
#[derive(Clone, Copy)]
enum Outcome {
    Made,
    Refused,
    OutOfMemory,
    DeviceRemoved,
    PassedOver,
}

/// Runs [`with_rect_fallback`] with creations that end as `outcomes`, in
/// order; returns how it ended, the stages asked for, and the retries.
fn run(gs: bool, outcomes: &[Outcome]) -> (Fallback<u32>, Vec<bool>, u32) {
    // Like `super::super::blobs::passed_over`: about the last creation.
    let passed = Cell::new(false);
    let asked = RefCell::new(Vec::new());
    let retries = Cell::new(0);
    let made = with_rect_fallback(
        gs,
        |with_gs| {
            let mut asked = asked.borrow_mut();
            let outcome = outcomes[asked.len()];
            asked.push(with_gs);
            passed.set(matches!(outcome, Outcome::PassedOver));
            match outcome {
                Outcome::Made => Ok(7),
                Outcome::Refused => Err(E_INVALIDARG.into()),
                Outcome::OutOfMemory => Err(E_OUTOFMEMORY.into()),
                Outcome::DeviceRemoved => Err(DXGI_ERROR_DEVICE_REMOVED.into()),
                Outcome::PassedOver => Err(E_ABORT.into()),
            }
        },
        || passed.get(),
        || retries.set(retries.get() + 1),
    );
    (made, asked.into_inner(), retries.get())
}

#[test]
fn the_fallback_without_the_geometry_stage_passed_over_is_not_refused() {
    // The geometry stage refused, the pipeline without it on disk: a warm
    // start, nothing for the host to refuse.
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn a_pipeline_passed_over_with_the_geometry_stage_is_not_tried_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn a_geometry_stage_the_host_refuses_falls_back_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn device_loss_never_drops_the_geometry_stage_to_retry() {
    let (made, asked, retries) = run(true, &[Outcome::DeviceRemoved, Outcome::Made]);
    assert!(matches!(made, Fallback::Refused(e) if e.code() == DXGI_ERROR_DEVICE_REMOVED));
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn rectangle_oom_keeps_the_existing_fallback() {
    let (made, asked, retries) = run(true, &[Outcome::OutOfMemory, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn refused_with_and_without_the_geometry_stage_is_refused() {
    let (made, asked, _) = run(true, &[Outcome::Refused, Outcome::Refused]);
    assert!(
        matches!(made, Fallback::Refused(ref e) if e.code() == E_INVALIDARG),
        "{made:?}"
    );
    assert_eq!(asked, [true, false]);
}

#[test]
fn a_pipeline_made_with_the_geometry_stage_keeps_it() {
    let (made, asked, retries) = run(true, &[Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, true)), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn without_a_geometry_stage_a_refusal_is_not_retried() {
    let (made, asked, retries) = run(false, &[Outcome::Refused]);
    assert!(matches!(made, Fallback::Refused(_)), "{made:?}");
    assert_eq!(asked, [false]);
    assert_eq!(retries, 0);
    let (made, ..) = run(false, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
}

#[test]
fn amd_root_optimizations_stay_off_for_non_amd() {
    assert!(!super::constants_first(false));
    assert!(super::deny_unused_stages(false));
    assert!(super::deny_unused_stages(true));
}

#[test]
fn denied_stages_deny_absent_graphics_stages_and_geometry() {
    use windows::Win32::Graphics::Direct3D12::*;

    let always_denied = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;

    let vs_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        vs_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
    );
    assert_ne!(vs_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    let ms_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        ms_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
    );

    let vs_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX]);
    assert_eq!(
        vs_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );

    let ms_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH]);
    assert_eq!(
        ms_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );
}

#[test]
fn root_cost_counts_constants_tables_and_views_per_stage() {
    use windows::Win32::Graphics::Direct3D12::*;

    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        // 4 dwords for VS
        super::user_data_param(4, D3D12_SHADER_VISIBILITY_VERTEX),
        // 2 dwords (root SRV) for VS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        // 6 dwords for PS
        super::user_data_param(6, D3D12_SHADER_VISIBILITY_PIXEL),
        // 1 dword (descriptor table) for PS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        // 2 dwords (root CBV) visible to ALL
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    // Total = 4 + 2 + 6 + 1 + 2 = 15.
    // Max stage = ALL (2) + max(VS=6, PS=7) = 9.
    assert_eq!(super::root_cost(&params), (15, 9));
}

#[test]
fn user_data_param_targets_user_data_space_b0_with_stage_visibility() {
    use windows::Win32::Graphics::Direct3D12::*;

    let p = super::user_data_param(8, D3D12_SHADER_VISIBILITY_PIXEL);
    assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
    assert_eq!(p.ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
    // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
    let c = unsafe { p.Anonymous.Constants };
    assert_eq!(c.ShaderRegister, 0);
    assert_eq!(c.RegisterSpace, larp_shader::emit::USER_DATA_SPACE);
    assert_eq!(c.Num32BitValues, 8);
}

#[test]
fn hoisted_user_data_takes_the_first_root_indices_in_stage_order() {
    use windows::Win32::Graphics::Direct3D12::*;

    let mut params = Vec::new();
    let at = super::hoist_user_data(
        &mut params,
        &[(4, D3D12_SHADER_VISIBILITY_VERTEX), (0, D3D12_SHADER_VISIBILITY_PIXEL), (6, D3D12_SHADER_VISIBILITY_PIXEL)],
    );
    assert_eq!(at, [Some((0, 4)), None, Some((1, 6))]);
    assert_eq!(params.len(), 2);
    for (p, (dwords, visibility)) in params.iter().zip([(4, D3D12_SHADER_VISIBILITY_VERTEX), (6, D3D12_SHADER_VISIBILITY_PIXEL)]) {
        assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(p.ShaderVisibility, visibility);
        // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
        assert_eq!(unsafe { p.Anonymous.Constants.Num32BitValues }, dwords);
    }
}

#[test]
fn root_descriptor_flags_marks_only_read_only_layer_srvs_static_and_serializes() {
    use windows::Win32::Graphics::Direct3D12::*;

    // Provably read-only layer root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`) get
    // DATA_STATIC_WHILE_SET_AT_EXECUTE.
    for slot in [
        larp_shader::emit::SLOT_STRIDES,
        larp_shader::emit::SLOT_SHIFTS,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_SRV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        );
    }
    // Title root CBVs stay DATA_VOLATILE (256B-aligned CBVs can bind GPU-owned
    // mutable `shadow.buffer` memory across cached `Sent` bindings).
    for slot in [0u8, 1, 7, 15] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_CBV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }
    // `SLOT_MEMORY` (concurrently mutated shared CPU directory), title root SRVs,
    // and RTAS root SRVs stay DATA_VOLATILE.
    for slot in [
        0u8,
        3,
        larp_shader::emit::SLOT_MEMORY,
        larp_shader::emit::sites::SLOT_RTAS,
        larp_shader::emit::sites::SLOT_RTAS + 1,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_SRV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }
    // All UAVs stay DATA_VOLATILE (never static), even if a UAV ever shared a
    // numeric slot with `SLOT_STRIDES` or `SLOT_SHIFTS`.
    for slot in [
        0u8,
        larp_shader::emit::SLOT_STRIDES,
        larp_shader::emit::SLOT_SHIFTS,
        larp_shader::emit::SLOT_FAULTS,
        larp_shader::emit::sites::SLOT_RT_COUNTS,
        crate::rt::SLOT_POOL,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_UAV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }

    // Verify D3D12SerializeVersionedRootSignature accepts a combined root signature
    // containing static layer SRVs, volatile CBV, volatile title/memory SRV, and volatile UAV,
    // plus `SLOT_TABLES` (`t252`) static-while-set descriptor table and mesh-pipeline flags.
    assert_eq!(
        super::tabled_descriptor_range_flags(false, larp_shader::emit::SLOT_TABLES),
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
    );
    assert_eq!(
        super::tabled_descriptor_range_flags(true, larp_shader::emit::SLOT_TABLES),
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    );
    assert_eq!(
        super::tabled_descriptor_range_flags(true, 0),
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    );

    let vs_flags = super::root_signature_flags(
        true,
        super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL]),
    );
    assert_ne!(
        vs_flags & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    );
    assert_ne!(
        vs_flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS,
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    );

    let mesh_flags = super::root_signature_flags(
        false,
        super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL]),
    );
    assert_eq!(
        mesh_flags & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    );
    assert_ne!(
        mesh_flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS,
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    );
    assert_ne!(
        mesh_flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS,
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    );

    let tables_range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: u32::from(larp_shader::emit::SLOT_TABLES),
        RegisterSpace: 1,
        Flags: super::tabled_descriptor_range_flags(false, larp_shader::emit::SLOT_TABLES),
        OffsetInDescriptorsFromTableStart: 0,
    };
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = [
        (D3D12_ROOT_PARAMETER_TYPE_CBV, 0u8),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_STRIDES),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_SHIFTS),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_MEMORY),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, 1u8),
        (D3D12_ROOT_PARAMETER_TYPE_UAV, larp_shader::emit::SLOT_FAULTS),
    ]
    .into_iter()
    .map(|(kind, slot)| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: u32::from(slot),
                RegisterSpace: 1,
                Flags: super::root_descriptor_flags(kind, slot),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    })
    .collect();
    params.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &tables_range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
    });
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: mesh_flags,
                ..Default::default()
            },
        },
    };
    let mut blob = None;
    let mut err = None;
    // SAFETY: valid versioned root signature description on stack.
    let res = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err)) };
    assert!(res.is_ok(), "root signature serialization failed: {res:?}");
    assert!(blob.is_some());
}

fn stub_host_shader(
    stage: larp_shader::HwStage,
    user_data_dwords: u32,
    root_srvs: &[u8],
    static_samplers: Vec<larp_shader::emit::StaticSampler>,
) -> larp_shader::emit::HostShader {
    let user_data = if user_data_dwords == 0 {
        Vec::new()
    } else {
        vec![larp_shader::emit::UserData {
            index: user_data_dwords - 1,
            slot: 0,
            root: larp_shader::RootType::Constants,
            dword: 0,
        }]
    };
    larp_shader::emit::HostShader {
        stage,
        dxil: Vec::new(),
        user_data,
        samplers: Vec::new(),
        static_samplers,
        root_cbvs: Vec::new(),
        root_srvs: root_srvs.to_vec(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    }
}

#[test]
fn canonical_palette_dword_budgets_flags_and_param_bindings() {
    use larp_shader::emit::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, USER_DATA_SPACE};
    use windows::Win32::Graphics::Direct3D12::*;

    let cases = [
        (super::CanonicalTopology::VsPs, 60u32, 35u32, true),
        (super::CanonicalTopology::MsPs, 54u32, 29u32, false),
        (super::CanonicalTopology::VsOnly, 35u32, 35u32, true),
        (super::CanonicalTopology::MsOnly, 29u32, 29u32, false),
        (super::CanonicalTopology::Cs, 31u32, 31u32, false),
    ];

    for (topology, expected_total, expected_stage, expected_ia) in cases {
        let mut ranges = Vec::new();
        let params = super::canonical_params(topology, &mut ranges);
        let (total, max_stage) = super::root_cost(&params);
        assert_eq!(total, expected_total, "{topology:?} total dwords");
        assert_eq!(max_stage, expected_stage, "{topology:?} max stage dwords");
        assert!(total <= 64, "{topology:?} must stay within D3D12 64-DWORD limit");
        assert_eq!(topology.allow_ia(), expected_ia, "{topology:?} IA flag");

        let flags = super::root_signature_flags(topology.allow_ia(), topology.denied(true));
        if expected_ia {
            assert_ne!(
                flags & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
                D3D12_ROOT_SIGNATURE_FLAG_NONE
            );
        } else {
            assert_eq!(
                flags & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
                D3D12_ROOT_SIGNATURE_FLAG_NONE
            );
        }
        if topology == super::CanonicalTopology::Cs {
            assert_eq!(topology.denied(true), D3D12_ROOT_SIGNATURE_FLAG_NONE);
            for p in &params {
                assert_eq!(p.ShaderVisibility, D3D12_SHADER_VISIBILITY_ALL);
            }
        } else {
            assert_ne!(
                flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS,
                D3D12_ROOT_SIGNATURE_FLAG_NONE
            );
            assert_ne!(
                flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS,
                D3D12_ROOT_SIGNATURE_FLAG_NONE
            );
            assert_ne!(
                flags & D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS,
                D3D12_ROOT_SIGNATURE_FLAG_NONE
            );
        }

        // Verify every mapped parameter index matches the actual descriptor/register/space/flags.
        for &vis in topology.visibilities() {
            let ud_idx = super::canonical_user_data_param(topology, vis).unwrap() as usize;
            let p = &params[ud_idx];
            assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(p.ShaderVisibility, vis);
            // SAFETY: checked ParameterType above.
            let c = unsafe { p.Anonymous.Constants };
            assert_eq!(c.ShaderRegister, 0);
            assert_eq!(c.RegisterSpace, USER_DATA_SPACE);
            assert_eq!(c.Num32BitValues, super::canonical_user_data_limit(topology, vis).unwrap());

            let tbl_idx = super::canonical_srv_param(topology, vis, SLOT_TABLES).unwrap() as usize;
            let p = &params[tbl_idx];
            assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
            assert_eq!(p.ShaderVisibility, vis);
            // SAFETY: range is alive in `ranges`.
            let r = unsafe { *p.Anonymous.DescriptorTable.pDescriptorRanges };
            assert_eq!(r.RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
            assert_eq!(r.BaseShaderRegister, u32::from(SLOT_TABLES));
            assert_eq!(r.RegisterSpace, ROOT_CBV_SPACE);
            assert_eq!(
                r.Flags,
                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
                    | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
            );

            for slot in [SLOT_SHIFTS, SLOT_STRIDES, 3, 2, 0] {
                if let Some(idx) = super::canonical_srv_param(topology, vis, slot) {
                    let p = &params[idx as usize];
                    assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_SRV);
                    // SAFETY: checked ParameterType above.
                    let d = unsafe { p.Anonymous.Descriptor };
                    assert_eq!(d.ShaderRegister, u32::from(slot));
                    assert_eq!(d.RegisterSpace, ROOT_CBV_SPACE);
                    assert_eq!(d.Flags, super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_SRV, slot));
                }
            }
        }
    }
}

#[test]
fn canonical_palette_deduplicates_diverse_layouts_and_rejects_outliers() {
    use larp_shader::HwStage;
    use larp_shader::emit::{SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, sites};
    use windows::Win32::Graphics::Direct3D12::*;

    let title_s = |idx: usize| super::sampler_from_words(&super::CANONICAL_TITLE_SAMPLERS[idx]);

    // Diverse VS+PS shaders with different user_data sizes, different SRV subsets/orders,
    // and prefix-compatible static samplers must all map to ONE serialized root signature.
    let vs_a = stub_host_shader(HwStage::Vs, 12, &[SLOT_TABLES], vec![]);
    let ps_a = stub_host_shader(HwStage::Ps, 12, &[SLOT_TABLES], vec![]);
    let vs_b = stub_host_shader(
        HwStage::Vs,
        24,
        &[3, SLOT_TABLES, SLOT_STRIDES, SLOT_SHIFTS, 2, 0],
        vec![title_s(0), title_s(9), title_s(2), title_s(7)],
    );
    let ps_b = stub_host_shader(
        HwStage::Ps,
        24,
        &[SLOT_SHIFTS, SLOT_TABLES, SLOT_STRIDES],
        vec![title_s(4), title_s(5)],
    );
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_VERTEX,
        &vs_a
    ));
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_PIXEL,
        &ps_a
    ));
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_VERTEX,
        &vs_b
    ));
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_PIXEL,
        &ps_b
    ));

    let blob_vsps_a = super::serialize_canonical_root(
        super::CanonicalTopology::VsPs,
        true,
        &[
            (
                D3D12_SHADER_VISIBILITY_VERTEX,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_VERTEX, &vs_a.static_samplers).into_owned(),
            ),
            (
                D3D12_SHADER_VISIBILITY_PIXEL,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &ps_a.static_samplers).into_owned(),
            ),
        ],
    )
    .expect("serialize canonical VsPs A");
    let blob_vsps_b = super::serialize_canonical_root(
        super::CanonicalTopology::VsPs,
        true,
        &[
            (
                D3D12_SHADER_VISIBILITY_VERTEX,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_VERTEX, &vs_b.static_samplers).into_owned(),
            ),
            (
                D3D12_SHADER_VISIBILITY_PIXEL,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &ps_b.static_samplers).into_owned(),
            ),
        ],
    )
    .expect("serialize canonical VsPs B");
    assert_eq!(blob_vsps_a, blob_vsps_b, "diverse VsPs shaders must share one canonical root blob");

    // Same deduplication check for MS+PS (different user_data 12 vs 20, different SRV subsets,
    // prefix-compatible static samplers).
    let ms_a = stub_host_shader(HwStage::Ms, 12, &[SLOT_TABLES, 3], vec![]);
    let ms_b = stub_host_shader(
        HwStage::Ms,
        20,
        &[SLOT_TABLES, SLOT_STRIDES, SLOT_SHIFTS, 2],
        vec![title_s(0), title_s(9), title_s(2), title_s(7)],
    );
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::MsPs,
        D3D12_SHADER_VISIBILITY_MESH,
        &ms_a
    ));
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::MsPs,
        D3D12_SHADER_VISIBILITY_MESH,
        &ms_b
    ));
    let blob_msps_a = super::serialize_canonical_root(
        super::CanonicalTopology::MsPs,
        true,
        &[
            (
                D3D12_SHADER_VISIBILITY_MESH,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &ms_a.static_samplers).into_owned(),
            ),
            (
                D3D12_SHADER_VISIBILITY_PIXEL,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &ps_a.static_samplers).into_owned(),
            ),
        ],
    )
    .expect("serialize canonical MsPs A");
    let blob_msps_b = super::serialize_canonical_root(
        super::CanonicalTopology::MsPs,
        true,
        &[
            (
                D3D12_SHADER_VISIBILITY_MESH,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &ms_b.static_samplers).into_owned(),
            ),
            (
                D3D12_SHADER_VISIBILITY_PIXEL,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &ps_b.static_samplers).into_owned(),
            ),
        ],
    )
    .expect("serialize canonical MsPs B");
    assert_eq!(blob_msps_a, blob_msps_b, "diverse MsPs shaders must share one canonical root blob");
    assert_ne!(blob_vsps_a, blob_msps_a, "VsPs and MsPs must remain distinct topologies");

    // MS-only and CS deduplication.
    let blob_msonly_a = super::serialize_canonical_root(
        super::CanonicalTopology::MsOnly,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_MESH,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &ms_a.static_samplers).into_owned(),
        )],
    )
    .expect("serialize canonical MsOnly A");
    let blob_msonly_b = super::serialize_canonical_root(
        super::CanonicalTopology::MsOnly,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_MESH,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &ms_b.static_samplers).into_owned(),
        )],
    )
    .expect("serialize canonical MsOnly B");
    assert_eq!(blob_msonly_a, blob_msonly_b);

    let cs_a = stub_host_shader(HwStage::Cs, 8, &[SLOT_TABLES], vec![]);
    let cs_b = stub_host_shader(
        HwStage::Cs,
        24,
        &[SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES, 3],
        vec![title_s(4), title_s(5)],
    );
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::Cs,
        D3D12_SHADER_VISIBILITY_ALL,
        &cs_a
    ));
    assert!(super::canonical_stage_eligible(
        super::CanonicalTopology::Cs,
        D3D12_SHADER_VISIBILITY_ALL,
        &cs_b
    ));
    let blob_cs_a = super::serialize_canonical_root(
        super::CanonicalTopology::Cs,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_ALL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_ALL, &cs_a.static_samplers).into_owned(),
        )],
    )
    .expect("serialize canonical Cs A");
    let blob_cs_b = super::serialize_canonical_root(
        super::CanonicalTopology::Cs,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_ALL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_ALL, &cs_b.static_samplers).into_owned(),
        )],
    )
    .expect("serialize canonical Cs B");
    assert_eq!(blob_cs_a, blob_cs_b);

    // Outlier shaders must be rejected so they cleanly use the bespoke fallback.
    let mut with_cbv = stub_host_shader(HwStage::Vs, 12, &[SLOT_TABLES], vec![]);
    with_cbv.root_cbvs.push(0);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_VERTEX,
        &with_cbv
    ));

    let mut with_uav = stub_host_shader(HwStage::Cs, 8, &[SLOT_TABLES], vec![]);
    with_uav.root_uavs.push(larp_shader::emit::SLOT_FAULTS);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::Cs,
        D3D12_SHADER_VISIBILITY_ALL,
        &with_uav
    ));

    let cs_memory = stub_host_shader(HwStage::Cs, 8, &[SLOT_TABLES, SLOT_MEMORY], vec![]);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::Cs,
        D3D12_SHADER_VISIBILITY_ALL,
        &cs_memory
    ));

    let cs_rtas = stub_host_shader(HwStage::Cs, 8, &[SLOT_TABLES, sites::SLOT_RTAS], vec![]);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::Cs,
        D3D12_SHADER_VISIBILITY_ALL,
        &cs_rtas
    ));

    let huge_ud = stub_host_shader(HwStage::Vs, 28, &[SLOT_TABLES], vec![]);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_VERTEX,
        &huge_ud
    ));

    let ps_title_srv = stub_host_shader(HwStage::Ps, 12, &[SLOT_TABLES, 3], vec![]);
    assert!(!super::canonical_stage_eligible(
        super::CanonicalTopology::VsPs,
        D3D12_SHADER_VISIBILITY_PIXEL,
        &ps_title_srv
    ));
}

#[test]
fn live_d3d12_debug_layer_canonical_rootsigs_and_psos_zero_errors() {
    use std::mem::ManuallyDrop;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::{Interface, s};

    // Prefer Agility SDK's local `.\D3D12\` (if present beside the test exe) so
    // `d3d12SDKLayers.dll` loads even without system Graphics Tools; otherwise
    // enable the system D3D12 Debug Layer when installed.
    // SAFETY: standard D3D12 device & optional debug interface creation.
    let (device, debug_enabled) = unsafe {
        let mut agility_device: Option<(ID3D12Device, bool)> = None;
        if let Ok(exe) = std::env::current_exe()
            && exe.parent().is_some_and(|p| p.join("D3D12").join("D3D12Core.dll").exists())
        {
            let mut sdk_cfg: Option<ID3D12SDKConfiguration1> = None;
            if D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut sdk_cfg).is_ok()
                && let Some(sdk_cfg) = sdk_cfg
                && let Ok(factory) = sdk_cfg.CreateDeviceFactory::<_, ID3D12DeviceFactory>(620, s!(".\\D3D12"))
            {
                let dbg_on = if let Ok(dbg) =
                    factory.GetConfigurationInterface::<ID3D12Debug>(&CLSID_D3D12Debug)
                {
                    dbg.EnableDebugLayer();
                    true
                } else {
                    false
                };
                let mut dev: Option<ID3D12Device> = None;
                if factory.CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).is_ok()
                    && let Some(dev) = dev
                {
                    agility_device = Some((dev, dbg_on));
                }
            }
        }
        if let Some(pair) = agility_device {
            pair
        } else {
            // Never call process-global `D3D12GetDebugInterface()->EnableDebugLayer()`
            // inside the shared `cargo test` process: D3D12 removes every already-created
            // `ID3D12Device` in the process (including `crate::host::host()`), causing
            // `DXGI_ERROR_DEVICE_REMOVED` in sibling GPU tests on runners with Graphics Tools.
            let mut dev: Option<ID3D12Device> = None;
            match D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) {
                Ok(()) => {
                    let dev = dev.expect("D3D12 device");
                    let dbg_on = dev.cast::<ID3D12InfoQueue>().is_ok();
                    (dev, dbg_on)
                }
                Err(e) => {
                    // Allow headless CI runners with no D3D12 adapter to pass cleanly.
                    eprintln!("skipping live D3D12 canonical rootsig test (no adapter): {e}");
                    return;
                }
            }
        }
    };
    let info_queue: Option<ID3D12InfoQueue> = device.cast().ok();
    if let Some(q) = &info_queue {
        // SAFETY: clear any pre-existing messages before testing.
        unsafe { q.ClearStoredMessages() };
    }

    // 1. Create real canonical ID3D12RootSignatures for ALL 5 topologies on live hardware
    //    and verify deduplication returns the exact same COM pointer.
    let title_s = |idx: usize| super::sampler_from_words(&super::CANONICAL_TITLE_SAMPLERS[idx]);
    let vsps_samplers_a = vec![
        (
            D3D12_SHADER_VISIBILITY_VERTEX,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_VERTEX, &[]).into_owned(),
        ),
        (
            D3D12_SHADER_VISIBILITY_PIXEL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &[]).into_owned(),
        ),
    ];
    let vsps_samplers_b = vec![
        (
            D3D12_SHADER_VISIBILITY_VERTEX,
            super::canonical_static_samplers(
                D3D12_SHADER_VISIBILITY_VERTEX,
                &[title_s(0), title_s(9), title_s(2), title_s(7)],
            )
            .into_owned(),
        ),
        (
            D3D12_SHADER_VISIBILITY_PIXEL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &[title_s(4), title_s(5)]).into_owned(),
        ),
    ];
    let (vsps_root_a, vsps_blob_a) =
        super::canonical_root_signature(&device, super::CanonicalTopology::VsPs, true, &vsps_samplers_a)
            .expect("create canonical VsPs root A");
    let (vsps_root_b, vsps_blob_b) =
        super::canonical_root_signature(&device, super::CanonicalTopology::VsPs, true, &vsps_samplers_b)
            .expect("create canonical VsPs root B");
    assert_eq!(vsps_root_a.as_raw(), vsps_root_b.as_raw());
    assert_eq!(vsps_blob_a, vsps_blob_b);

    let (vsonly_root, _) = super::canonical_root_signature(
        &device,
        super::CanonicalTopology::VsOnly,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_VERTEX,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_VERTEX, &[]).into_owned(),
        )],
    )
    .expect("create canonical VsOnly root");
    let (msps_root, _) = super::canonical_root_signature(
        &device,
        super::CanonicalTopology::MsPs,
        true,
        &[
            (
                D3D12_SHADER_VISIBILITY_MESH,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &[]).into_owned(),
            ),
            (
                D3D12_SHADER_VISIBILITY_PIXEL,
                super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_PIXEL, &[]).into_owned(),
            ),
        ],
    )
    .expect("create canonical MsPs root");
    let (msonly_root, _) = super::canonical_root_signature(
        &device,
        super::CanonicalTopology::MsOnly,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_MESH,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_MESH, &[]).into_owned(),
        )],
    )
    .expect("create canonical MsOnly root");
    let (cs_root_a, _) = super::canonical_root_signature(
        &device,
        super::CanonicalTopology::Cs,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_ALL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_ALL, &[]).into_owned(),
        )],
    )
    .expect("create canonical Cs root A");
    let (cs_root_b, _) = super::canonical_root_signature(
        &device,
        super::CanonicalTopology::Cs,
        true,
        &[(
            D3D12_SHADER_VISIBILITY_ALL,
            super::canonical_static_samplers(D3D12_SHADER_VISIBILITY_ALL, &[title_s(4), title_s(5)]).into_owned(),
        )],
    )
    .expect("create canonical Cs root B");
    assert_eq!(cs_root_a.as_raw(), cs_root_b.as_raw());
    let _ = (msps_root, msonly_root);

    // 2. Compile real shaders matching LARP's exact binding spaces (b0 space0, t252/t253/t3 space1, s0 space0)
    //    and create two VsPs PSOs + one VsOnly PSO + two Cs PSOs sharing canonical root signatures.
    let vs_a_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[2]; };
         ByteAddressBuffer tables : register(t252, space1);
         float4 main(uint id : SV_VertexID) : SV_Position {
             uint v = u[0].x + u[1].w + tables.Load(0);
             return float4(float(id), float(v & 1), 0.0, 1.0);
         }",
        s!("main"),
        s!("vs_5_1"),
    )
    .expect("compile vs_a");
    let ps_a_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[1]; };
         ByteAddressBuffer tables : register(t252, space1);
         float4 main(float4 pos : SV_Position) : SV_Target {
             uint v = u[0].x + tables.Load(0);
             return float4(float(v & 1), 0.0, 0.0, 1.0);
         }",
        s!("main"),
        s!("ps_5_1"),
    )
    .expect("compile ps_a");
    let vs_b_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[4]; };
         ByteAddressBuffer tables : register(t252, space1);
         ByteAddressBuffer shifts : register(t253, space1);
         ByteAddressBuffer root3 : register(t3, space1);
         float4 main(uint id : SV_VertexID) : SV_Position {
             uint v = u[0].x + u[3].w + tables.Load(0) + shifts.Load(0) + root3.Load(0);
             return float4(float(id), float(v & 1), 0.0, 1.0);
         }",
        s!("main"),
        s!("vs_5_1"),
    )
    .expect("compile vs_b");
    let ps_b_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[3]; };
         ByteAddressBuffer tables : register(t252, space1);
         ByteAddressBuffer shifts : register(t253, space1);
         float4 main(float4 pos : SV_Position) : SV_Target {
             uint v = u[0].x + u[2].w + tables.Load(0) + shifts.Load(0);
             return float4(float(v & 1), 0.0, 0.0, 1.0);
         }",
        s!("main"),
        s!("ps_5_1"),
    )
    .expect("compile ps_b");
    let cs_a_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[2]; };
         ByteAddressBuffer tables : register(t252, space1);
         [numthreads(1, 1, 1)]
         void main() {
             uint v = u[0].x + u[1].w + tables.Load(0);
             if (v == 0xffffffffu) AllMemoryBarrier();
         }",
        s!("main"),
        s!("cs_5_1"),
    )
    .expect("compile cs_a");
    let cs_b_code = crate::host::compile(
        "cbuffer UserData : register(b0, space0) { uint4 u[4]; };
         ByteAddressBuffer tables : register(t252, space1);
         ByteAddressBuffer shifts : register(t253, space1);
         ByteAddressBuffer root3 : register(t3, space1);
         [numthreads(1, 1, 1)]
         void main() {
             uint v = u[0].x + u[3].w + tables.Load(0) + shifts.Load(0) + root3.Load(0);
             if (v == 0xffffffffu) AllMemoryBarrier();
         }",
        s!("main"),
        s!("cs_5_1"),
    )
    .expect("compile cs_b");

    let make_gfx_pso = |root: &ID3D12RootSignature, vs: &[u8], ps: Option<&[u8]>| -> ID3D12PipelineState {
        let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
        if ps.is_some() {
            rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        }
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr().cast(),
                BytecodeLength: vs.len(),
            },
            PS: ps.map_or(D3D12_SHADER_BYTECODE::default(), |p| D3D12_SHADER_BYTECODE {
                pShaderBytecode: p.as_ptr().cast(),
                BytecodeLength: p.len(),
            }),
            BlendState: super::GraphicsState::default().blend,
            SampleMask: u32::MAX,
            RasterizerState: super::GraphicsState::default().rasterizer,
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC::default(),
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: u32::from(ps.is_some()),
            RTVFormats: rtv_formats,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: root signature and shader bytecodes live through creation.
        let pso = unsafe { device.CreateGraphicsPipelineState(&desc) }.expect("create graphics PSO");
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };
    let make_cs_pso = |root: &ID3D12RootSignature, cs: &[u8]| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: cs.as_ptr().cast(),
                BytecodeLength: cs.len(),
            },
            ..Default::default()
        };
        // SAFETY: root signature and shader bytecode live through creation.
        let pso = unsafe { device.CreateComputePipelineState(&desc) }.expect("create compute PSO");
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };

    let gfx_pso_a = make_gfx_pso(&vsps_root_a, &vs_a_code, Some(&ps_a_code));
    let gfx_pso_b = make_gfx_pso(&vsps_root_b, &vs_b_code, Some(&ps_b_code));
    let vsonly_pso = make_gfx_pso(&vsonly_root, &vs_a_code, None);
    let cs_pso_a = make_cs_pso(&cs_root_a, &cs_a_code);
    let cs_pso_b = make_cs_pso(&cs_root_b, &cs_b_code);

    // 3. Execute real DrawInstanced & Dispatch across PSO switches sharing ONE canonical
    //    root signature (including partial root-constant tail uploads!) under Debug Layer.
    // SAFETY: all created D3D12 objects stay alive until the GPU fence completes.
    unsafe {
        let upload_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &upload_props,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
            .expect("upload buffer");
        let buf = buf.unwrap();
        let buf_gpu = buf.GetGPUVirtualAddress();

        let srv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("srv heap");
        let samp_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("sampler heap");
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 64,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        device.CreateShaderResourceView(&buf, Some(&srv_desc), srv_heap.GetCPUDescriptorHandleForHeapStart());
        let srv_gpu = srv_heap.GetGPUDescriptorHandleForHeapStart();

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &gfx_pso_a)
            .expect("command list");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

        list.SetDescriptorHeaps(&[Some(srv_heap.clone()), Some(samp_heap.clone())]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // Bind canonical VsPs root signature ONCE and draw with PSO A (8dw VS, 4dw PS).
        let words8 = [1u32; 8];
        let words4 = [2u32; 4];
        list.SetGraphicsRootSignature(&vsps_root_a);
        list.SetGraphicsRoot32BitConstants(0, 8, words8.as_ptr().cast(), 0);
        list.SetGraphicsRoot32BitConstants(1, 4, words4.as_ptr().cast(), 0);
        list.SetGraphicsRootDescriptorTable(2, srv_gpu);
        list.SetGraphicsRootDescriptorTable(3, srv_gpu);
        list.DrawInstanced(3, 1, 0, 0);

        // Switch to PSO B WITHOUT rebinding root signature! Upload ONLY tail constants + shared t253 + t3.
        list.SetPipelineState(&gfx_pso_b);
        list.SetGraphicsRoot32BitConstants(0, 8, words8.as_ptr().cast(), 8);
        list.SetGraphicsRoot32BitConstants(1, 8, words8.as_ptr().cast(), 4);
        list.SetGraphicsRootShaderResourceView(4, buf_gpu);
        list.SetGraphicsRootShaderResourceView(6, buf_gpu);
        list.DrawInstanced(3, 1, 0, 0);

        // Switch back to PSO A WITHOUT rebinding root signature; update 1 word at offset 1.
        let one = [42u32];
        list.SetPipelineState(&gfx_pso_a);
        list.SetGraphicsRoot32BitConstants(0, 1, one.as_ptr().cast(), 1);
        list.DrawInstanced(3, 1, 0, 0);

        // Switch to VsOnly topology.
        list.SetGraphicsRootSignature(&vsonly_root);
        list.SetPipelineState(&vsonly_pso);
        list.SetGraphicsRoot32BitConstants(0, 8, words8.as_ptr().cast(), 0);
        list.SetGraphicsRootDescriptorTable(1, srv_gpu);
        list.DrawInstanced(3, 1, 0, 0);

        // Bind canonical Cs root signature ONCE and dispatch CS PSO A -> CS PSO B without rebinding root sig.
        list.SetComputeRootSignature(&cs_root_a);
        list.SetPipelineState(&cs_pso_a);
        list.SetComputeRoot32BitConstants(0, 8, words8.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, srv_gpu);
        list.Dispatch(1, 1, 1);

        list.SetPipelineState(&cs_pso_b);
        list.SetComputeRoot32BitConstants(0, 8, words8.as_ptr().cast(), 8);
        list.SetComputeRootShaderResourceView(2, buf_gpu);
        list.SetComputeRootShaderResourceView(4, buf_gpu);
        list.Dispatch(1, 1, 1);

        list.Close().expect("close command list");
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).expect("signal fence");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("set event");
        let waited = WaitForSingleObject(event, 10_000);
        CloseHandle(event).expect("close event");
        assert_eq!(waited, WAIT_OBJECT_0, "GPU fence timed out");
        device.GetDeviceRemovedReason().expect("device removed");
    }

    // Verify 0 D3D12 Debug Layer errors/corruptions.
    if let Some(q) = &info_queue {
        // SAFETY: reading stored D3D12 InfoQueue messages on live device.
        let (total, warnings, errors) = unsafe {
            let count = q.GetNumStoredMessages();
            let mut warnings = Vec::new();
            let mut errors = Vec::new();
            for i in 0..count {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                    let mut buf = vec![0u8; len];
                    if q.GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len).is_ok() {
                        let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                        let text = if !msg.pDescription.is_null() && msg.DescriptionByteLength > 0 {
                            std::ffi::CStr::from_ptr(msg.pDescription.cast())
                                .to_string_lossy()
                                .into_owned()
                        } else {
                            format!("id={:?}", msg.ID)
                        };
                        if msg.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                            || msg.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                        {
                            errors.push(format!("[{:?} {:?}] {text}", msg.Severity, msg.ID));
                        } else if msg.Severity == D3D12_MESSAGE_SEVERITY_WARNING {
                            warnings.push(format!("[{:?} {:?}] {text}", msg.Severity, msg.ID));
                        }
                    }
                }
            }
            (count, warnings, errors)
        };
        eprintln!(
            "live D3D12 debug layer check: debug_enabled={debug_enabled}, messages={total}, warnings={}, errors={}",
            warnings.len(),
            errors.len()
        );
        for w in &warnings {
            eprintln!("  D3D12 warning: {w}");
        }
        assert!(
            errors.is_empty(),
            "D3D12 Debug Layer reported {} error(s) (debug_enabled={debug_enabled}):\n{}",
            errors.len(),
            errors.join("\n")
        );
    }
}
