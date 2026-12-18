use std::path::{Path, PathBuf};

/// Lists replacement sources, returning an error instead of silently treating
/// a missing or unreadable source directory as an empty replacement set.
pub(crate) fn source_files(sources: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(sources).map_err(|e| {
        format!(
            "{}: cannot read replacement shader sources: {e}",
            sources.display()
        )
    })?;
    collect_paths(sources, entries.map(|entry| entry.map(|e| e.path())))
}

/// Collects the listed paths, failing on the first entry the directory
/// could not be read past, so a listing cut short is not taken for a
/// smaller replacement set.
pub(crate) fn collect_paths(
    sources: &Path,
    entries: impl Iterator<Item = std::io::Result<PathBuf>>,
) -> Result<Vec<PathBuf>, String> {
    entries.collect::<std::io::Result<Vec<_>>>().map_err(|e| {
        format!(
            "{}: cannot enumerate replacement shader sources: {e}",
            sources.display()
        )
    })
}

pub(crate) struct ShaderInputs {
    pub(crate) dirs: Vec<PathBuf>,
    pub(crate) files: Vec<PathBuf>,
    pub(crate) includes: Vec<PathBuf>,
}

/// Walks `root` recursively and collects directories (`dirs`), tracked shader
/// inputs (`.hlsl`, `.hlsli`, `.h`, `.views`, `.interface` in `files`), and
/// shared headers (`.hlsli`, `.h` in `includes`) in sorted order.
pub(crate) fn collect_shader_inputs(root: &Path) -> Result<ShaderInputs, String> {
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    let mut includes = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        dirs.push(dir.clone());
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: cannot read shader inputs: {e}", dir.display()))?;
        let children = collect_paths(&dir, entries.map(|entry| entry.map(|e| e.path())))?;
        for path in children {
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let Some(kind) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !matches!(kind, "hlsl" | "hlsli" | "h" | "views" | "interface") {
                continue;
            }
            if matches!(kind, "hlsli" | "h") {
                includes.push(path.clone());
            }
            files.push(path);
        }
    }
    dirs.sort();
    files.sort();
    includes.sort();
    Ok(ShaderInputs { dirs, files, includes })
}

/// Copies sidecar `from` to `to` only when `to` is missing or its bytes differ,
/// staging through a uniquely named file under a sibling `.sync-tmp/` directory
/// so concurrent builds on the same volume never collide or pollute `to`'s
/// folder, while matching destinations keep their modification time.
pub(crate) fn sync_sidecar(from: &Path, to: &Path) -> Result<bool, String> {
    use std::io::{ErrorKind, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    let src = std::fs::read(from).map_err(|e| format!("{}: {e}", from.display()))?;
    if let Ok(existing) = std::fs::read(to)
        && existing == src
    {
        return Ok(false);
    }
    let parent = to
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = to
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{}: invalid sidecar filename", to.display()))?;
    let staging_dir = parent.join(".sync-tmp");

    let (tmp_path, mut tmp_file, seq) = {
        let mut attempt = 0u32;
        loop {
            if let Err(e) = std::fs::create_dir_all(&staging_dir) {
                let exists = staging_dir.is_dir();
                let transient = matches!(
                    e.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::AlreadyExists
                ) || matches!(e.raw_os_error(), Some(5 | 183));
                if !exists {
                    if attempt < 32 && transient {
                        attempt += 1;
                        if attempt <= 4 {
                            std::thread::yield_now();
                        } else {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        continue;
                    }
                    return Err(format!("{}: {e}", staging_dir.display()));
                }
            }
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate =
                staging_dir.join(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (candidate, file, seq),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e)
                    if attempt < 32
                        && (matches!(e.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied)
                            || matches!(e.raw_os_error(), Some(3 | 5))) =>
                {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }
                Err(e) => return Err(format!("{}: {e}", candidate.display())),
            }
        }
    };

    if let Err(e) = tmp_file.write_all(&src).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_dir(&staging_dir);
        return Err(format!("{}: {e}", tmp_path.display()));
    }
    drop(tmp_file);

    // The replace is refused while another writer has `to` open or is
    // replacing it itself. Eight tries with fixed pauses (56 ms in all) were
    // over before that ended on a starved machine: eight writers begun
    // together paused for the same times and kept meeting, and one of them
    // failed with "Access denied. (os error 5)" (under Wine). So it is tried
    // until a deadline, with a pause that grows to a small limit and differs
    // from one call to the next (by the call's sequence number, up to nearly
    // twice as long), so that writers begun together drift apart.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut pause = std::time::Duration::from_millis(2);
    loop {
        match std::fs::rename(&tmp_path, to) {
            Ok(()) => {
                let _ = std::fs::remove_dir(&staging_dir);
                return Ok(true);
            }
            Err(e) => {
                if let Ok(existing) = std::fs::read(to)
                    && existing == src
                {
                    let _ = std::fs::remove_file(&tmp_path);
                    let _ = std::fs::remove_dir(&staging_dir);
                    return Ok(false);
                }
                let transient = matches!(
                    e.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::AlreadyExists
                ) || matches!(e.raw_os_error(), Some(5 | 32 | 183));
                if transient && std::time::Instant::now() < deadline {
                    std::thread::sleep(pause * (8 + (seq % 8) as u32) / 8);
                    pause = (pause * 2).min(std::time::Duration::from_millis(50));
                    continue;
                }
                let _ = std::fs::remove_file(&tmp_path);
                let _ = std::fs::remove_dir(&staging_dir);
                return Err(format!("{}: {e}", to.display()));
            }
        }
    }
}

/// Whether `source` (the text of a file in `dir`), or a file it includes by
/// a quoted name (`#include "view_heap_layout.hlsli"`, looked for beside the
/// file that includes it, as dxc does) and the files those include, holds
/// `needle`. `read` gives a file's text; one it cannot read is taken as not
/// holding it (dxc then fails on the include itself). Each file is read once.
pub(crate) fn mentions(
    source: &str,
    dir: &Path,
    needle: &str,
    read: &mut dyn FnMut(&Path) -> Option<String>,
) -> bool {
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut pending: Vec<(String, PathBuf)> = vec![(source.to_owned(), dir.to_owned())];
    while let Some((text, at)) = pending.pop() {
        if text.contains(needle) {
            return true;
        }
        for line in text.lines() {
            let Some(rest) = line.trim_start().strip_prefix("#include") else {
                continue;
            };
            let Some(name) = rest.trim().strip_prefix('"').and_then(|r| r.split('"').next()) else {
                continue;
            };
            let path = at.join(name);
            if seen.contains(&path) {
                continue;
            }
            seen.push(path.clone());
            if let Some(included) = read(&path) {
                let parent = path.parent().map_or_else(|| at.clone(), Path::to_path_buf);
                pending.push((included, parent));
            }
        }
    }
    false
}
