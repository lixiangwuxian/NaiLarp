#[path = "../build_support/shader_sources.rs"]
mod shader_sources;

#[test]
fn missing_replacement_sources_are_an_error() {
    let root = std::env::temp_dir().join(format!(
        "larp-build-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after Unix epoch")
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("temporary test directory");
    let missing = root.join("missing-replacement-sources");
    let error = shader_sources::source_files(&missing).unwrap_err();
    let _ = std::fs::remove_dir_all(&root);
    assert!(error.contains("cannot read replacement shader sources"));
    assert!(error.contains(&*missing.to_string_lossy()));
}

#[test]
fn an_error_while_listing_is_an_error() {
    let sources = std::path::Path::new("shaders/replace");
    let entries = vec![
        Ok(sources.join("0123456789abcdef.compute.views")),
        Err(std::io::Error::other("injected read error")),
        Ok(sources.join("fedcba9876543210.pixel.hlsl")),
    ];
    let error = shader_sources::collect_paths(sources, entries.into_iter()).unwrap_err();
    assert!(error.contains("cannot enumerate replacement shader sources"));
    assert!(error.contains("injected read error"));
}

#[test]
fn a_full_listing_keeps_every_path() {
    let sources = std::path::Path::new("shaders/replace");
    let paths = vec![
        sources.join("0123456789abcdef.compute.views"),
        sources.join("fedcba9876543210.pixel.hlsl"),
    ];
    let listed = shader_sources::collect_paths(sources, paths.clone().into_iter().map(Ok)).unwrap();
    assert_eq!(listed, paths);
}

#[test]
fn a_define_is_found_through_quoted_includes_and_nowhere_else() {
    use std::path::{Path, PathBuf};
    let dir = Path::new("shaders/replace");
    let files = [
        (dir.join("counts.hlsli"), "#ifdef LARP_RT_COUNTS\nRWByteAddressBuffer c : register(u252, space1);\n#endif\n"),
        (dir.join("outer.hlsli"), "  #include \"counts.hlsli\"\n"),
        (dir.join("loop.hlsli"), "#include \"loop.hlsli\"\n"),
        (dir.join("plain.hlsli"), "float f;\n"),
    ];
    let reads: std::cell::RefCell<Vec<PathBuf>> = std::cell::RefCell::default();
    let mut read = |path: &Path| {
        reads.borrow_mut().push(path.to_owned());
        files.iter().find(|(p, _)| p == path).map(|(_, text)| (*text).to_owned())
    };
    let needle = "LARP_RT_COUNTS";
    assert!(shader_sources::mentions("#ifdef LARP_RT_COUNTS\n#endif\n", dir, needle, &mut read));
    assert!(shader_sources::mentions("#include \"counts.hlsli\"\nvoid main() {}\n", dir, needle, &mut read));
    // Two levels down.
    assert!(shader_sources::mentions("#include \"outer.hlsli\"\n", dir, needle, &mut read));
    // An include of itself is read once, and a file that does not read holds nothing.
    reads.borrow_mut().clear();
    assert!(!shader_sources::mentions(
        "#include \"loop.hlsli\"\n#include \"missing.hlsli\"\n#include \"plain.hlsli\"\n",
        dir,
        needle,
        &mut read
    ));
    assert_eq!(*reads.borrow(), vec![dir.join("loop.hlsli"), dir.join("missing.hlsli"), dir.join("plain.hlsli")]);
    // A system include (<...>) is not one of ours.
    assert!(!shader_sources::mentions("#include <counts.hlsli>\n", dir, needle, &mut read));
}

/// AMD's Windows driver removes the device (0x887A0020) when it compiles a program with a
/// function call left in its DXIL, and the pipeline workers share that device with the title.
#[test]
fn replacement_sources_do_not_use_noinline() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    let sources: Vec<_> = shader_sources::source_files(&dir)
        .unwrap()
        .into_iter()
        .filter(|path| path.extension().is_some_and(|e| e == "hlsl" || e == "hlsli"))
        .collect();
    assert!(!sources.is_empty());
    for path in sources {
        let source = normalized(&std::fs::read_to_string(&path).unwrap());
        assert!(!source.contains("noinline"), "{}", path.display());
    }
}

const SHADOWS: [(&str, &str, &str); 3] = [
    (
        "1250dc0656b3c091",
        include_str!("../../../shaders/replace/1250dc0656b3c091.compute.hlsl"),
        include_str!("shadow_queries/1250dc0656b3c091.txt"),
    ),
    (
        "fb515ca95d694c18",
        include_str!("../../../shaders/replace/fb515ca95d694c18.compute.hlsl"),
        include_str!("shadow_queries/fb515ca95d694c18.txt"),
    ),
    (
        "ffd9788ba9fec033",
        include_str!("../../../shaders/replace/ffd9788ba9fec033.compute.hlsl"),
        include_str!("shadow_queries/ffd9788ba9fec033.txt"),
    ),
];

fn normalized(source: &str) -> String {
    source
        .lines()
        .flat_map(|line| line.split("//").next().unwrap().split_whitespace())
        .collect::<Vec<_>>()
        .join(" ")
}

// Fixtures track the canonical rt_shadow_commits predicate and inline trace_near/trace_far
// walks, in comp_main order. The first section records walk kind, payload parameter, and
// BLAKE3 of the normalized rt_shadow_commits from its opening parenthesis through its closing
// brace, excluding the function name.
fn check_walk(hash: &str, helpers: &str, row: &str) {
    let [scene, params, digest]: [&str; 3] = row.split('|').collect::<Vec<_>>().try_into().unwrap();
    let body = helpers.split_once("bool rt_shadow_commits").unwrap().1;
    let mut depth = 0usize;
    let mut end = 0usize;
    for (idx, ch) in body.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = idx + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(end > 0, "{hash} rt_shadow_commits did not close");
    let body = &body[..end];
    assert_eq!(
        blake3::hash(body.as_bytes()).to_hex().as_str(),
        digest,
        "{hash} rt_shadow_commits"
    );

    let (flags, trace) = match scene {
        "near" => (
            "",
            "scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xE5u",
        ),
        "far" => ("uint flags, ", "scene1, flags, 0xA0u"),
        _ => panic!("unknown scene {scene}"),
    };
    let expected = format!(
        r#"
bool trace_{scene}(float ox, float oy, float oz, float tmin, float dx, float dy, float dz, float tmax,
    out float t, out float u, out float v, out bool front, out uint count,
    out uint contribution, out uint geometry, out uint primitive,
    {flags}{params})
{{
    float3 rq_origin = float3(ox, oy, oz);
    float3 rq_direction = float3(dx, dy, dz);
    RayDesc rq_ray = {{ rq_origin, tmin, rq_direction, tmax }};
    t = u = v = 0.0f;
    front = false;
    count = contribution = geometry = primitive = 0u;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline({trace}, rq_ray);
    while (rq.Proceed())
    {{
        if (!(65535u > count))
        {{
            rq.Abort();
            break;
        }}
        count = count + 1u;
        if (rt_shadow_commits(rq.CandidateTriangleRayT(),
            rq.CandidateInstanceID(), rq.CandidateInstanceContributionToHitGroupIndex(), rq.CandidateGeometryIndex(), tbl, rq_origin, rq_direction, _68))
        {{
            rq.CommitNonOpaqueTriangleHit();
            break;
        }}
    }}
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {{
        t = rq.CommittedRayT();
        float2 bary = rq.CommittedTriangleBarycentrics();
        u = bary.x;
        v = bary.y;
        front = rq.CommittedTriangleFrontFace();
        contribution = rq.CommittedInstanceContributionToHitGroupIndex();
        geometry = rq.CommittedGeometryIndex();
        primitive = rq.CommittedPrimitiveIndex();
        return true;
    }}
    return false;
}}
"#
    );
    assert!(
        helpers.contains(&normalized(&expected)),
        "{hash} trace_{scene} walk changed"
    );
}

#[test]
fn shadow_queries_preserve_inline_walks_and_site_arguments() {
    for (hash, source, fixture) in SHADOWS {
        let source = normalized(source);
        assert!(
            !source.contains("groupshared"),
            "{hash} has unused groupshared memory"
        );
        let (helpers, main) = source.split_once("void comp_main()").unwrap();
        assert!(
            main.contains("RtShadowTables _rt_tbl = load_rt_shadow_tables("),
            "{hash} missing hoisted RtShadowTables"
        );
        let fixture = fixture.replace("\r\n", "\n");
        let (walks, rows) = fixture.split_once("\n\n").unwrap();
        assert_eq!(helpers.matches("bool trace_").count(), walks.lines().count());
        assert_eq!(
            source.matches(".TraceRayInline(").count(),
            walks.lines().count()
        );
        for walk in walks.lines() {
            check_walk(hash, helpers, walk);
        }

        // Per site: helper, origin, direction, unclamped minimum, payload (far flags first),
        // then the original hit/miss register assignments including the continuation values.
        let sites = main.split("float3 rq_origin = ").skip(1);
        assert_eq!(sites.clone().count(), 36);
        assert_eq!(rows.lines().count(), 36);
        assert_eq!(main.matches("trace_").count(), 36);
        for (i, (site, row)) in sites.zip(rows.lines()).enumerate() {
            let [name, origin, direction, min, args, outputs]: [&str; 6] =
                row.split('|').collect::<Vec<_>>().try_into().unwrap();
            let expected = format!(
                r#"
{origin};
float3 rq_direction = {direction};
float rq_tmin = max({min}, 0.0f);
float rq_tmax = asfloat(1166016512u);
bool rq_hit = false;
float rq_t = 0.0f;
float2 rq_bary = 0.0f.xx;
bool rq_front = false;
uint rq_count = 0u;
if ((rq_tmin < rq_tmax) && !isnan({min}) && !any(isnan(rq_origin)) && !any(isnan(rq_direction)))
{{
    uint contribution, geometry, primitive;
    rq_hit = trace_{name}(rq_origin.x, rq_origin.y, rq_origin.z, rq_tmin,
        rq_direction.x, rq_direction.y, rq_direction.z, rq_tmax,
        rq_t, rq_bary.x, rq_bary.y, rq_front, rq_count, contribution, geometry, primitive,
        {args});
    if (rq_hit)
    {{
        rt_contribution = contribution;
        rt_geometry = geometry;
        rt_primitive = primitive;
    }}
}}
{outputs}
"#
            );
            let expected = normalized(&expected);
            assert_eq!(
                site.get(..expected.len()),
                Some(expected.as_str()),
                "{hash} site {i}"
            );
        }
    }
}

// The loader caches its folder and emitter settings are process-wide. Run in a child
// so overrides and nonstandard Cargo target directories cannot change the inputs.
#[test]
fn shadow_replacements_keep_wave32_on_both_host_profiles() {
    use larp_gpu::shader_replace;
    use larp_shader::emit::{
        self, HostShader, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, UserData,
    };
    use larp_shader::{HwStage, RootType};

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shader-replace");
    if std::env::var_os("LARP_SHADER_REPLACE").as_deref() != Some(dir.as_os_str()) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shadow_replacements_keep_wave32_on_both_host_profiles"])
            .env("LARP_SHADER_REPLACE", &dir)
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    shader_replace::open(include_str!(concat!(
        env!("OUT_DIR"),
        "/shader-replacements.txt"
    )))
    .unwrap();
    // Only the interface consumed by the loader. The .views sidecars add the two structures.
    let interface = HostShader {
        stage: HwStage::Cs,
        dxil: vec![],
        user_data: vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Constants,
            dword: 0,
        }],
        samplers: vec![],
        static_samplers: vec![StaticSampler::from_words([0; 4]); 4],
        root_cbvs: vec![],
        root_srvs: vec![SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES],
        root_uavs: vec![],
        root_indexed_views: vec![],
        half_views: vec![],
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![],
        slot_views: vec![],
    };
    for (lanes, amd) in [(32, false), (64, true)] {
        emit::set_host_amd(amd);
        emit::set_host_nvidia(!amd);
        emit::set_host_max_wave(lanes);
        assert_eq!(emit::host_uses_wave32(), lanes == 32);
        for (limit, folder) in [(999_999, ""), (2_097_151, "heap-2097152")] {
            emit::set_view_heap_limit(limit);
            for (hash, source, _) in SHADOWS {
                assert!(
                    normalized(source).contains("[WaveSize(32)] [numthreads(32, 1, 1)] void main(")
                );
                let mut host = interface.clone();
                let path = shader_replace::apply(hash, "compute", &mut host).unwrap_or_else(|| {
                    panic!("{hash} missing for {lanes} lanes, heap limit {limit}")
                });
                let expected = dir.join(folder).join(format!("{hash}.compute.dxil"));
                assert_eq!(path, expected);
                assert!(
                    host.dxil == std::fs::read(expected).unwrap(),
                    "{hash} profile {lanes}"
                );
            }
        }
    }
}

#[test]
fn collect_shader_inputs_tracks_subdirectories_files_and_includes() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-shader-inputs-{}-{nonce}", std::process::id()));
    let replace = root.join("replace");
    std::fs::create_dir_all(&replace).unwrap();
    let header = root.join("common.hlsli");
    let header_h = root.join("defs.h");
    let hlsl = replace.join("0123456789abcdef.compute.hlsl");
    let views = replace.join("0123456789abcdef.compute.views");
    let iface = replace.join("0123456789abcdef.compute.interface");
    let decoy = replace.join("notes.txt");
    for p in [&header, &header_h, &hlsl, &views, &iface, &decoy] {
        std::fs::write(p, b"test").unwrap();
    }

    let got = shader_sources::collect_shader_inputs(&root).unwrap();
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(got.dirs, vec![root, replace]);
    assert!(got.files.contains(&header));
    assert!(got.files.contains(&header_h));
    assert!(got.files.contains(&hlsl));
    assert!(got.files.contains(&views));
    assert!(got.files.contains(&iface));
    assert!(!got.files.contains(&decoy));
    assert_eq!(got.includes, vec![header, header_h]);
}

#[test]
fn sync_sidecar_updates_changed_bytes_even_when_destination_is_newer() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-sidecar-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = root.join("out.interface");
    std::fs::write(&src, b"new-interface-bytes").unwrap();

    // Copies missing destination and leaves no leftover temp dir or files.
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Matching bytes keep the destination untouched (including its mtime).
    let older = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(older).unwrap();
    assert!(!shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), older);

    // Blind spot: stale destination with a NEWER mtime than source must still update when bytes differ.
    let newer = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_005_000);
    std::fs::write(&dst, b"stale-interface-bytes").unwrap();
    std::fs::OpenOptions::new().write(true).open(&src).unwrap().set_modified(older).unwrap();
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(newer).unwrap();
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Missing source returns an error instead of touching destination or leaving temp files.
    let missing = root.join("missing.views");
    assert!(shader_sources::sync_sidecar(&missing, &dst).is_err());
    assert!(!root.join(".sync-tmp").exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_writers() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-concurrent-{}-{nonce}", std::process::id()));
    let out_dir = root.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = out_dir.join("e4a9f58e3acfcf7b.compute.interface");
    let expected = b"concurrent-interface-payload-v1";
    std::fs::write(&src, expected).unwrap();

    const WORKERS: usize = 8;
    for case in ["missing_dst", "stale_newer_dst"] {
        if case == "stale_newer_dst" {
            std::fs::write(&dst, b"stale").unwrap();
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(future).unwrap();
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<bool, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        shader_sources::sync_sidecar(&src, &dst)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{case}: concurrent sync_sidecar failed: {e}"));
        }
        assert_eq!(std::fs::read(&dst).unwrap(), expected, "{case}");
        let entries: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("e4a9f58e3acfcf7b.compute.interface")], "{case}: stray files left");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_multi_file_batches() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-batch-{}-{nonce}", std::process::id()));
    let src_dir = root.join("src");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    const FILES: usize = 64;
    const WORKERS: usize = 4;
    let sources: Vec<(std::path::PathBuf, std::path::PathBuf, Vec<u8>)> = (0..FILES)
        .map(|i| {
            let name = format!("{i:016x}.compute.views");
            let src = src_dir.join(&name);
            let dst = out_dir.join(&name);
            let payload = format!("sidecar-batch-{i}").into_bytes();
            std::fs::write(&src, &payload).unwrap();
            (src, dst, payload)
        })
        .collect();

    for pass in ["initial_create", "overwrite_stale"] {
        if pass == "overwrite_stale" {
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            for (_, dst, _) in &sources {
                std::fs::write(dst, b"stale").unwrap();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(dst)
                    .unwrap()
                    .set_modified(future)
                    .unwrap();
            }
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        for (src, dst, _) in &sources {
                            shader_sources::sync_sidecar(src, dst)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{pass}: concurrent batch failed: {e}"));
        }
        for (_, dst, expected) in &sources {
            assert_eq!(std::fs::read(dst).unwrap(), *expected, "{pass}");
        }
        let mut names: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected_names: Vec<_> = (0..FILES).map(|i| format!("{i:016x}.compute.views")).collect();
        assert_eq!(names, expected_names, "{pass}: stray entries left in out_dir");
    }

    let _ = std::fs::remove_dir_all(&root);
}
