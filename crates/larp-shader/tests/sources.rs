//! `larp_shader::sources` (part of what identifies the translator, and so
//! of every kept translation's key) holds every source of the crate but the
//! data entries of the rules by hash and the files only tests compile, each
//! exactly once.
//!
//! Here, not in `src/`: `lib.rs` is among the sources, and a test added to
//! it would change the key of every kept translation.

use std::path::{Path, PathBuf};

/// What a file of data entries begins with (`emit/by_hash/`, and
/// `emit/sites/table.rs`): each program's key takes its own entries, not
/// the translator's.
const DATA_ENTRIES: &str = "// The entries of ";

/// Whether `name` (relative to `src`, `/`-separated) is a module its parent
/// declares only for tests with one of the exact guards below.
/// Such a file is never compiled into the translator, so editing it must not
/// change every kept translation's key. Nothing else is exempt: a file the
/// translator compiles, `#[cfg(test)]` blocks inside it included, stays listed.
fn test_only(src: &Path, name: &str) -> bool {
    let path = Path::new(name);
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
    let dir = path.parent().unwrap_or(Path::new(""));
    // The parent module: `dir/mod.rs`, or `dir.rs` beside the folder, or
    // `lib.rs` for a file at the top.
    let parents = if dir.as_os_str().is_empty() {
        vec![src.join("lib.rs")]
    } else {
        vec![src.join(dir).join("mod.rs"), src.join(dir.with_extension("rs"))]
    };
    let decl = format!("mod {stem};");
    parents
        .iter()
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .any(|t| {
            let lines = t.lines().map(str::trim);
            lines.clone().zip(lines.skip(1)).any(|(guard, line)| {
                matches!(guard, "#[cfg(test)]" | "#[cfg(all(test, windows))]") && line == decl
            })
        })
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

const SCOPED: &[&str] = &[
    "emit/alike.rs",
    "emit/bitcode/pairs.rs",
    "emit/counted.rs",
    "emit/intersect.rs",
    "emit/lower/perm.rs",
    "emit/own_bits.rs",
    "emit/rayquery.rs",
    "emit/sites/plan.rs",
];

/// Files `aux_sources` holds that are not modules only tests compile: the
/// host D3D12 test runner, the DXIL validator wrapper, and the synthetic
/// geometry shader `rect_list_gs`. Named here, next to `aux_sources()` in
/// `src/lib.rs`, so the bucket test's `in_aux` branch checks the exemptions
/// against this list, not against `aux_sources` itself: moving a
/// translator file (e.g. `emit/lower.rs`) into `aux_sources` fails there,
/// not just the count.
const AUX_NAMED: &[&str] = &[
    "emit/bary_gs.rs",
    "emit/host.rs",
    "emit/rect.rs",
    "emit/validator.rs",
];

#[test]
fn sources_holds_every_source_but_the_data_entries_once() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let core = larp_shader::sources();
    let scoped = larp_shader::scoped_sources();
    let aux = larp_shader::aux_sources();
    let mut code = 0;
    let mut missing = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let in_core = core.iter().any(|s| *s == text);
        let in_scoped = scoped.iter().any(|s| *s == text);
        let in_aux = aux.iter().any(|s| *s == text);
        if text.starts_with(DATA_ENTRIES) {
            assert!(
                name.starts_with("emit/by_hash/") || name == "emit/sites/table.rs",
                "{name}: data entries outside `emit/by_hash/` and `emit/sites/table.rs`"
            );
            assert!(
                !in_core && !in_scoped && !in_aux,
                "{name}: data entries are not the translator's sources"
            );
        } else {
            // A module only tests compile (`#[cfg(test)] mod x;`) is never in
            // the key, but it is still listed explicitly in `aux_sources`: a
            // heuristic exemption could hide a file the translator compiles
            // too (#3099 review).
            if test_only(&src, &name) {
                assert!(
                    !in_core && !in_scoped,
                    "{name}: only tests compile it; it is not the translator's source"
                );
            }
            code += 1;
            let count = usize::from(in_core) + usize::from(in_scoped) + usize::from(in_aux);
            assert!(
                count <= 1,
                "{name}: listed across multiple source buckets ({in_core}/{in_scoped}/{in_aux})"
            );
            if count == 0 {
                missing.push(name.clone());
            }
            if SCOPED.contains(&name.as_str()) {
                assert!(in_scoped, "{name}: expected in `scoped_sources`");
            } else if in_aux {
                // Exempt only when a module only tests compile, or one of the
                // named non-test exemptions (`AUX_NAMED`). A translator file
                // moved into `aux_sources` fails here, not just the count.
                assert!(
                    test_only(&src, &name) || AUX_NAMED.contains(&name.as_str()),
                    "{name}: in `aux_sources` but not a test-only module or a named exemption"
                );
            } else {
                assert!(in_core, "{name}: expected in core `sources`");
            }
        }
    }
    assert!(
        missing.is_empty(),
        "sources not in `larp_shader::{{sources,scoped_sources,aux_sources}}`: {missing:?}"
    );
    assert_eq!(
        code,
        core.len() + scoped.len() + aux.len(),
        "`larp_shader` source lists hold an entry twice"
    );
}

/// Every named exemption is still held by `aux_sources`: naming a file it no
/// longer holds fails here. The other direction - a non-test file in
/// `aux_sources` that is not named - fails in the bucket test above.
#[test]
fn aux_named_exemptions_match_aux_sources() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let aux = larp_shader::aux_sources();
    let mut unheld = Vec::new();
    for &name in AUX_NAMED {
        let held = files.iter().any(|path| {
            path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/") == name
                && aux.iter().any(|s| *s == std::fs::read_to_string(path).unwrap())
        });
        if !held {
            unheld.push(name.to_owned());
        }
    }
    assert!(
        unheld.is_empty(),
        "named exemptions `aux_sources` does not hold: {unheld:?}"
    );
}

#[test]
fn core_reaches_scoped_only_at_known_sites() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let aux = larp_shader::aux_sources();
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();

    let mut actual_refs: Vec<(String, String)> = Vec::new();
    for path in &files {
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let text = std::fs::read_to_string(path).unwrap();
        if SCOPED.contains(&name.as_str())
            || aux.iter().any(|s| *s == text)
            || name.starts_with("emit/by_hash/")
            || name == "emit/sites/table.rs"
        {
            continue;
        }
        for raw_line in text.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("own_bits::")
                || trimmed.contains("alike::")
                || trimmed.contains("rayquery::")
                || trimmed.contains("self.synthetic(")
                || trimmed.contains("counted::")
                || trimmed.contains(".bvh(")
                || trimmed.contains("self.indexed_read(")
                || trimmed.contains("self.perm_constant(")
                || trimmed.contains("self.perm_dynamic(")
                || trimmed.contains(".pair_lanes(")
                || trimmed.contains("dx_code(")
                || trimmed.contains("mod plan;")
                || trimmed.contains("plan::")
            {
                actual_refs.push((name.clone(), trimmed.to_owned()));
            }
        }
    }

    let expected_refs: Vec<(String, String)> = vec![
        ("emit/lower.rs", "alike: Option<super::alike::Alike>,"),
        ("emit/lower.rs", "own_bits: super::own_bits::OwnBits,"),
        ("emit/lower.rs", "ray_queries: HashMap<u32, rayquery::OpenQuery>,"),
        ("emit/lower.rs", "return super::alike::find(p, st, &res.waterfall.reads)?.branches_around(p, st, needs);"),
        ("emit/lower.rs", "let mut alike: Option<super::alike::Alike> = None;"),
        ("emit/lower.rs", "alike = super::alike::find(p, x.st, &x.res.waterfall.reads);"),
        ("emit/lower.rs", "let own_bits: super::own_bits::OwnBits = match &exchange {"),
        ("emit/lower.rs", "super::own_bits::find(p, x.st)"),
        ("emit/lower.rs", "&& counted.get_or_insert_with(|| super::counted::Counted::new(p, Some(&self.x.st.guards))).passes(b, back).is_none();"),
        ("emit/lower.rs", "self.s.pair_lanes(MEETING_MODE).map_err(|w| unsupported(0, w))?;"),
        ("emit/lower.rs", "self.spanned(inst, live, |l| l.bvh(inst, b, i)).map_err(|why| unsupported(offset, why))?;"),
        ("emit/lower.rs", "return self.synthetic(inst, b, i, s).map_err(|why| unsupported(offset, why));"),
        ("emit/lower.rs", ".bvh(inst, b, i)"),
        ("emit/lower.rs", "self.indexed_read(c, m0, regs)"),
        ("emit/lower.rs", "Ok(x) => self.perm_constant(a, b, x),"),
        ("emit/lower.rs", "Err(sv) => self.perm_dynamic(a, b, sv),"),
        ("emit/shader.rs", "self.m.pair_lanes(counter)?;"),
        ("emit/sites.rs", "mod plan;"),
        ("emit/sites.rs", "pub(crate) use plan::note;"),
        // The precomputed container hash still passes through listed(hash).
        ("emit/sites.rs", "plan::substituted(hash, native, p)"),
    ]
    .into_iter()
    .map(|(f, s)| (f.to_owned(), s.to_owned()))
    .collect();
    assert_eq!(
        actual_refs, expected_refs,
        "core references to scoped subsystems changed; audit cache keys!"
    );

    let extract_exports = |rel: &str| -> Vec<String> {
        let text = std::fs::read_to_string(src.join(rel)).unwrap();
        let mut items = Vec::new();
        let mut prev_cfg_test = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed == "#[cfg(test)]" {
                prev_cfg_test = true;
                continue;
            }
            if trimmed.starts_with("mod tests") {
                break;
            }
            let exported = trimmed
                .strip_prefix("pub(super) ")
                .or_else(|| trimmed.strip_prefix("pub(crate) "))
                .or_else(|| trimmed.strip_prefix("pub "));
            if let Some(rest) = exported {
                let is_item = rest.starts_with("fn ")
                    || rest.starts_with("struct ")
                    || rest.starts_with("enum ")
                    || rest.starts_with("static ")
                    || rest.starts_with("const ")
                    || rest.starts_with("type ");
                if is_item {
                    if prev_cfg_test {
                        prev_cfg_test = false;
                        continue;
                    }
                    let sig = rest
                        .split(['{', '('])
                        .next()
                        .unwrap()
                        .trim()
                        .to_owned();
                    items.push(sig);
                } else {
                    prev_cfg_test = false;
                }
            } else if !trimmed.starts_with("//") && !trimmed.is_empty() {
                prev_cfg_test = false;
            }
        }
        items
    };

    assert_eq!(
        extract_exports("emit/alike.rs"),
        vec!["struct Alike", "fn holds", "fn branches_around", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/own_bits.rs"),
        vec!["struct OwnBits", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/rayquery.rs"),
        vec!["struct OpenQuery", "fn synthetic"]
    );
    assert_eq!(
        extract_exports("emit/sites/plan.rs"),
        vec!["fn substituted", "fn note"]
    );
    assert_eq!(
        extract_exports("emit/bitcode/pairs.rs"),
        vec!["fn dx_code", "fn pair_lanes"]
    );
    assert_eq!(
        extract_exports("emit/intersect.rs"),
        vec!["fn bvh"]
    );
    assert_eq!(
        extract_exports("emit/lower/perm.rs"),
        vec!["fn perm_constant", "fn perm_dynamic", "fn indexed_read"]
    );
    assert_eq!(
        extract_exports("emit/counted.rs"),
        vec!["struct Counted<'a>", "fn new", "fn passes"]
    );
}

/// Only a module its parent declares exclusively for tests is exempt: the
/// buffer tests are; a module the translator compiles is not, even one that
/// holds `#[cfg(test)]` blocks of its own (`emit/lower.rs`).
#[test]
fn only_modules_declared_for_tests_are_left_out() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(test_only(&src, "emit/buffer_tests.rs"));
    assert!(test_only(&src, "emit/tail_tests.rs"));
    for name in ["emit/lower.rs", "emit/mod.rs", "lib.rs", "emit/bitcode/opt.rs"] {
        assert!(!test_only(&src, name), "{name}");
    }
    let sources = larp_shader::sources();
    let tests = std::fs::read_to_string(src.join("emit/buffer_tests.rs")).unwrap();
    assert!(!sources.iter().any(|s| *s == tests), "buffer tests in the translator's key");
}

/// The warm manifest keys a rectangle-drawing pipeline by `emit/rect.rs`
/// (`larp-gpu` `pipeline::manifest::entry_scope`); every other translator
/// input reaches it through `sources` or, per program, `emit::rules_for`.
#[test]
fn rect_source_is_emit_rect_and_auxiliary() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let on_disk = std::fs::read_to_string(src.join("emit/rect.rs")).unwrap();
    let rect = larp_shader::rect_source();
    assert_eq!(rect, on_disk);
    assert!(larp_shader::aux_sources().contains(&rect), "`emit/rect.rs` is auxiliary");
    assert!(!larp_shader::sources().contains(&rect), "`emit/rect.rs` is not a core source");
    assert!(!larp_shader::scoped_sources().contains(&rect), "`emit/rect.rs` is not scoped");
}
