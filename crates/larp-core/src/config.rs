//! Where the user's files live: each from its environment variable, else
//! the default.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title (`LARP_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Preferred root for all derived data (`LARP_CACHE_DIR`). Always outside
    /// the repository when used.
    pub cache_dir: PathBuf,
    /// The per-user cache root to use instead when `cache_dir` is the
    /// game-volume default and cannot be written. Decided at load: `None`
    /// when `LARP_CACHE_DIR` chose the cache, or off Windows.
    pub cache_fallback: Option<PathBuf>,
    /// What titles write and must keep, persistent local storage
    /// (`LARP_DATA_DIR`). Never inside the cache, which may be deleted at
    /// any time.
    pub data_dir: PathBuf,
}

impl Config {
    /// Loads configuration from the environment.
    pub fn load() -> Result<Self> {
        let cfg = Self::from_values(
            env_path("LARP_GAME_DIR"),
            env_path("LARP_CACHE_DIR"),
            env_path("LARP_DATA_DIR"),
        )?;
        tracing::info!(
            cache_dir = %cfg.cache_dir.display(),
            cache_fallback = ?cfg.cache_fallback,
            "cache directory resolved"
        );
        Ok(cfg)
    }

    /// The configuration from the environment's values (`load`), each root
    /// made absolute here, once: a relative value would otherwise be resolved
    /// again by every file call against the working directory of the moment,
    /// which the title can change.
    fn from_values(
        game_dir: Option<PathBuf>,
        cache_dir: Option<PathBuf>,
        data_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let game_dir = game_dir.as_deref().map(absolute_root).transpose()?;
        let (cache_dir, cache_fallback) = resolve_cache_dir(cache_dir, game_dir.as_deref())?;
        let cache_dir = absolute_root(&cache_dir)?;
        let cache_fallback = cache_fallback.as_deref().map(absolute_root).transpose()?;
        let data_dir = absolute_root(&data_dir.map_or_else(default_data_dir, Ok)?)?;
        Ok(Config {
            game_dir,
            cache_dir,
            cache_fallback,
            data_dir,
        })
    }

    /// Returns `<cache>/<sub>`, creating it on first use, after checking that
    /// it is outside the source tree. Uses only what `load` recorded; the
    /// environment is not read again.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir_with_fallback(&self.cache_dir, self.cache_fallback.as_deref(), sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking that it is outside
    /// the source tree.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }

    /// Returns the effective cache root without creating any directory,
    /// falling back when the game-volume root is blocked or unwritable.
    pub fn effective_cache_dir(&self) -> &Path {
        match self.cache_fallback.as_deref() {
            Some(fallback) if can_use_dir(&self.cache_dir).is_err() => fallback,
            _ => &self.cache_dir,
        }
    }

    /// Returns the effective `<cache>/<sub>` folder that [`Self::cache_subdir`]
    /// would open, checking writability without creating any directory.
    pub fn effective_cache_subdir(&self, sub: &str) -> PathBuf {
        let preferred = self.cache_dir.join(sub);
        match self.cache_fallback.as_deref() {
            Some(fallback) if can_use_dir(&preferred).is_err() => fallback.join(sub),
            _ => preferred,
        }
    }
}

fn absolute_root(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// Creates a cache subdirectory, falling back when the preferred root is
/// inside the source tree, cannot be created, or cannot be written to.
fn subdir_with_fallback(root: &Path, fallback: Option<&Path>, sub: &str) -> Result<PathBuf> {
    let Some(fallback) = fallback else {
        return subdir(root, sub);
    };
    let error = match subdir(root, sub).and_then(|dir| probe_writable(&dir).map(|()| dir)) {
        Ok(dir) => return Ok(dir),
        Err(error) => error,
    };
    tracing::warn!(
        cache_dir = %root.display(),
        fallback = %fallback.display(),
        error = %format!("{error:#}"),
        "game-volume cache is unavailable; using the per-user cache"
    );
    subdir(fallback, sub)
}

/// Creates and removes a file in `dir`: `create_dir_all` also succeeds for an
/// existing folder the user cannot write to. The file is a new one of a name
/// of its own (`create_new`), so a file or link already there is never opened,
/// truncated or removed.
fn probe_writable(dir: &Path) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut taken = std::io::Error::from(std::io::ErrorKind::AlreadyExists);
    for _ in 0..8 {
        let name = format!(
            ".larp-write-probe-{}-{stamp:x}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Relaxed)
        );
        let probe = dir.join(name);
        match std::fs::File::create_new(&probe) {
            Ok(file) => {
                drop(file);
                if let Err(error) = std::fs::remove_file(&probe) {
                    tracing::warn!(
                        probe = %probe.display(),
                        %error,
                        "the cache folder's write probe was not removed"
                    );
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => taken = error,
            Err(error) => return Err(error).with_context(|| format!("writing to {}", dir.display())),
        }
    }
    Err(taken).with_context(|| format!("writing to {}: every probe name taken", dir.display()))
}

/// Checks whether `dir` is outside the source tree and usable (already a
/// writable directory, or missing under a writable directory) without creating
/// any directory.
fn can_use_dir(dir: &Path) -> Result<()> {
    ensure_outside_repo(dir)?;
    match std::fs::symlink_metadata(dir) {
        Ok(_) => {
            let meta = std::fs::metadata(dir)
                .with_context(|| format!("inspecting {}", dir.display()))?;
            anyhow::ensure!(meta.is_dir(), "{} is not a directory", dir.display());
            probe_writable(dir)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut cur = dir.parent();
            while let Some(parent) = cur {
                match std::fs::symlink_metadata(parent) {
                    Ok(_) => {
                        let meta = std::fs::metadata(parent)
                            .with_context(|| format!("inspecting {}", parent.display()))?;
                        anyhow::ensure!(meta.is_dir(), "{} is not a directory", parent.display());
                        return probe_writable(parent);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        cur = parent.parent();
                    }
                    Err(e) => {
                        return Err(e).with_context(|| format!("inspecting {}", parent.display()));
                    }
                }
            }
            Err(err).with_context(|| format!("finding parent of {}", dir.display()))
        }
        Err(err) => Err(err).with_context(|| format!("inspecting {}", dir.display())),
    }
}

/// What asked for a pipelines folder other than `<cache>/pipelines`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelinesFrom {
    /// `LARP_PIPELINE_CACHE_DIR`.
    Env,
    /// `pipeline_cache_dir` in the title's settings file.
    Settings,
}

/// The pipelines folder asked for and what asked: the environment's
/// (`LARP_PIPELINE_CACHE_DIR`) before the settings file's
/// (`pipeline_cache_dir`). An empty value, or `default` in the file, asks
/// for none: `<cache>/pipelines` is then the folder.
pub fn pipelines_override(env: Option<&OsStr>, setting: Option<&str>) -> Option<(PathBuf, PipelinesFrom)> {
    // Surrounding spaces and quotes go, as cmd keeps them (`set X="D:\a b"`);
    // a value that is no Unicode is taken as it is.
    let env = env.map(|v| v.to_str().map_or(v, |s| OsStr::new(unquoted(s))));
    if let Some(dir) = env.filter(|v| !v.is_empty()) {
        return Some((PathBuf::from(dir), PipelinesFrom::Env));
    }
    let dir = setting
        .map(unquoted)
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("default"))?;
    Some((PathBuf::from(dir), PipelinesFrom::Settings))
}

fn unquoted(value: &str) -> &str {
    value.trim().trim_matches('"').trim()
}

/// The path variable `name` as [`Config::load`] reads it ([`env_path_value`]):
/// `None` when unset, or empty once its spaces and quotes are gone.
pub fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).and_then(|v| env_path_value(&v))
}

/// An environment value as a path: surrounding spaces and quotes go, as cmd
/// keeps them (`set LARP_CACHE_DIR="D:\my cache"`); a value that is no
/// Unicode is taken as it is. Empty after that, as unset.
pub fn env_path_value(v: &OsStr) -> Option<PathBuf> {
    let v = v.to_str().map_or(v, |s| OsStr::new(unquoted(s)));
    if v.is_empty() { None } else { Some(PathBuf::from(v)) }
}

/// A non-negative decimal integer, saturating at `u128::MAX`: a positive
/// value past the width is still an enormous value (callers cap it to
/// their own bound), not malformed input. Malformed (empty, negative,
/// non-digit) reads as `None`, so the caller falls back to its default.
/// Surrounding whitespace and one leading `+` go, as elsewhere.
pub fn parse_saturating_u128(raw: &str) -> Option<u128> {
    let v = raw.trim();
    let v = v.strip_prefix('+').unwrap_or(v);
    if v.is_empty() {
        return None;
    }
    let mut acc: u128 = 0;
    for b in v.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.saturating_mul(10).saturating_add(u128::from(b - b'0'));
    }
    Some(acc)
}

/// Returns `dir` as an absolute path, creating it, after checking that it is
/// outside the source tree and writable: a cache folder kept elsewhere than
/// under the cache's root.
pub fn cache_dir_at(dir: &Path) -> Result<PathBuf> {
    let dir = absolute_root(dir)?;
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    probe_writable(&dir)?;
    Ok(dir)
}

/// Resolves `dir` as an absolute path and verifies it is outside the source
/// tree and usable without creating any directory.
pub fn cache_dir_usable(dir: &Path) -> Result<PathBuf> {
    let dir = absolute_root(dir)?;
    can_use_dir(&dir)?;
    Ok(dir)
}

/// The cache root and, when it is the game-volume default, the per-user root
/// to fall back to.
fn resolve_cache_dir(explicit: Option<PathBuf>, game_dir: Option<&Path>) -> Result<(PathBuf, Option<PathBuf>)> {
    match explicit {
        Some(path) => Ok((path, None)),
        None => default_cache_dir(game_dir),
    }
}

/// The default derived-data root. On Windows, prefer a sibling of the configured
/// game directory when it is outside the source tree. Directory creation is deferred
/// until the first cache subdirectory is opened; write failures then fall back to
/// the per-user root returned beside it.
fn default_cache_dir(game_dir: Option<&Path>) -> Result<(PathBuf, Option<PathBuf>)> {
    #[cfg(not(windows))]
    let _ = game_dir;

    #[cfg(windows)]
    if let Some(game_dir) = game_dir.filter(|p| p.is_dir())
        && let Some(candidate) = game_cache_dir(game_dir)
    {
        match ensure_outside_repo(&candidate) {
            Ok(()) => return Ok((candidate, Some(default_dir("cache")?))),
            Err(error) => tracing::warn!(
                game_dir = %game_dir.display(),
                cache_dir = %candidate.display(),
                %error,
                "game-volume cache is unavailable; using the per-user cache"
            ),
        }
    }

    Ok((default_dir("cache")?, None))
}

/// A cache sibling named after the game directory, outside the game files.
#[cfg(windows)]
fn game_cache_dir(game_dir: &Path) -> Option<PathBuf> {
    // Resolve junctions/symlinks so the sibling cache follows the volume that actually holds the game.
    let game_dir = std::fs::canonicalize(game_dir).ok()?;
    let name = game_dir.file_name()?.to_string_lossy();
    Some(game_dir.with_file_name(format!("{name}.larp-cache")))
}

/// `%LOCALAPPDATA%/larp/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = default_base(
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
    .context("cannot determine a user directory; set LARP_CACHE_DIR and LARP_DATA_DIR")?;
    Ok(base.join("larp").join(name))
}

/// The folder [`default_dir`] is under: `LOCALAPPDATA`, else
/// `XDG_CACHE_HOME`, else `.cache` in `HOME`. A value that is empty or not
/// absolute is as unset (the XDG base directory rule), so the folders are
/// never made relative to whatever folder larp was started in.
fn default_base(
    local: Option<&OsStr>,
    xdg: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    base_under(local, xdg, home, ".cache")
}

/// [`default_base`] for any XDG folder: `LOCALAPPDATA`, else `xdg` (the
/// variable of that folder), else `home_suffix` in `HOME`. `LOCALAPPDATA`
/// wins on every OS, as it always did for the cache (a Wine or Proton prefix
/// that exports it keeps both folders together under it).
fn base_under(
    local: Option<&OsStr>,
    xdg: Option<&OsStr>,
    home: Option<&OsStr>,
    home_suffix: &str,
) -> Option<PathBuf> {
    let absolute = |v: Option<&OsStr>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    absolute(local)
        .or_else(|| absolute(xdg))
        .or_else(|| absolute(home).map(|h| h.join(home_suffix)))
}

/// `%LOCALAPPDATA%/larp/data`, else the XDG data home (`XDG_DATA_HOME`, or
/// `.local/share` in `HOME`) and `larp/data`: persistent data is not kept in
/// the cache folder, which may be deleted at any time.
fn default_data_dir() -> Result<PathBuf> {
    default_data_dir_from(
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// [`default_data_dir`] over the given values, each read as [`default_base`]
/// reads its own. Data an earlier larp left in the cache folder
/// (`<cache base>/larp/data`) is still used while the new folder does not
/// exist yet, or when no data base can be found at all, so existing saves
/// and settings are kept; once the new folder exists it wins. With
/// `LOCALAPPDATA` both are the same folder.
fn default_data_dir_from(
    local: Option<&OsStr>,
    xdg_data: Option<&OsStr>,
    xdg_cache: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    let under = |base: PathBuf| base.join("larp").join("data");
    let legacy = || default_base(local, xdg_cache, home).map(under).filter(|p| p.exists());
    match base_under(local, xdg_data, home, ".local/share").map(under) {
        Some(preferred) if preferred.exists() => Ok(preferred),
        Some(preferred) => Ok(legacy().unwrap_or(preferred)),
        None => legacy().context("cannot determine a user directory; set LARP_DATA_DIR"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(v: &str) -> Option<&OsStr> {
        Some(OsStr::new(v))
    }

    #[test]
    fn an_explicit_cache_directory_wins_over_the_game_volume_default() {
        let explicit = PathBuf::from(r"D:\LarpCache");
        assert_eq!(resolve_cache_dir(Some(explicit.clone()), None).unwrap(), (explicit, None));
    }

    #[cfg(windows)]
    #[test]
    fn the_default_game_cache_is_a_sibling_without_creating_it() {
        let root = scratch("game-volume");
        let game = root.join("Game");
        std::fs::create_dir_all(&game).expect("the game folder");
        let expected = std::fs::canonicalize(&game)
            .unwrap()
            .with_file_name("Game.larp-cache");
        let (cache, fallback) = default_cache_dir(Some(&game)).expect("the game-volume cache path");
        assert_eq!(cache, expected);
        assert_eq!(fallback, Some(default_dir("cache").unwrap()));
        assert!(
            !cache.exists(),
            "loading configuration must not create the cache"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn a_game_volume_cache_inside_the_source_tree_uses_the_user_default() {
        let root = scratch("game-volume-in-source-tree");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        std::fs::write(root.join(".larp-root"), b"").expect("the repo marker");
        let game = root.join("Game");
        std::fs::create_dir_all(&game).expect("the game folder");
        let blocked = game.with_file_name("Game.larp-cache");
        let (cache, fallback) = default_cache_dir(Some(&game)).expect("the per-user fallback");
        assert_eq!(cache, default_dir("cache").unwrap());
        assert_eq!(fallback, None);
        assert!(!blocked.exists(), "loading configuration must not create the cache");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_unwritable_game_volume_cache_falls_back_when_first_opened() {
        let root = scratch("game-volume-refused");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        let blocked = root.join("Game.larp-cache");
        std::fs::write(&blocked, b"not a directory").expect("the blocking file");
        let fallback = root.join("user-cache");
        let cache = subdir_with_fallback(&blocked, Some(&fallback), "pipelines")
            .expect("the per-user fallback");
        assert_eq!(cache, fallback.join("pipelines"));
        assert!(cache.is_dir());
        let _ = std::fs::remove_dir_all(root);
    }

    /// Makes `dir` refuse new files; false when the platform or user (root,
    /// say) still lets us write there.
    fn refuse_writes(dir: &Path) -> bool {
        #[cfg(windows)]
        let refused = std::process::Command::new("icacls")
            .arg(dir)
            .args(["/deny", "*S-1-1-0:(WD,AD)"])
            .output()
            .is_ok_and(|out| out.status.success());
        #[cfg(unix)]
        let refused = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o555)).is_ok()
        };
        // Checked without `probe_writable`, so a no-op probe cannot skip the test.
        let fixture = dir.join("fixture-write-check");
        match std::fs::File::create_new(&fixture) {
            Ok(_) => {
                let _ = std::fs::remove_file(&fixture);
                false
            }
            Err(error) => refused && error.kind() == std::io::ErrorKind::PermissionDenied,
        }
    }

    fn allow_writes(dir: &Path) {
        #[cfg(windows)]
        let _ = std::process::Command::new("icacls")
            .arg(dir)
            .args(["/remove:d", "*S-1-1-0"])
            .output();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755));
        }
    }

    #[test]
    fn an_existing_read_only_game_volume_cache_falls_back() {
        let root = scratch("game-volume-read-only");
        let blocked = root.join("Game.larp-cache");
        let existing = blocked.join("pipelines");
        std::fs::create_dir_all(&existing).expect("the existing cache folder");
        let fallback = root.join("user-cache");
        if !refuse_writes(&existing) {
            allow_writes(&existing);
            let _ = std::fs::remove_dir_all(root);
            eprintln!("skipped: could not make a folder read-only here");
            return;
        }
        let cfg = Config {
            game_dir: None,
            cache_dir: blocked.clone(),
            cache_fallback: Some(fallback.clone()),
            data_dir: root.join("data"),
        };
        assert_eq!(cfg.effective_cache_subdir("pipelines"), fallback.join("pipelines"));
        assert!(!fallback.exists(), "reporting effective paths must not create directories");
        let cache = subdir_with_fallback(&blocked, Some(&fallback), "pipelines");
        allow_writes(&existing);
        let cache = cache.expect("the per-user fallback");
        assert_eq!(cache, fallback.join("pipelines"));
        assert!(cache.is_dir());
        assert_eq!(std::fs::read_dir(&existing).unwrap().count(), 0, "no probe left behind");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn effective_cache_paths_reflect_fallback_without_creating_directories() {
        let root = scratch("effective-cache");
        let ro_parent = root.join("ro-parent");
        std::fs::create_dir_all(&ro_parent).expect("the parent folder");
        let fallback = root.join("user-cache");

        // Blocked by a regular file: reports fallback without creating it.
        let file_blocked = root.join("File.larp-cache");
        std::fs::write(&file_blocked, b"not a dir").expect("blocking file");
        let cfg = Config {
            game_dir: None,
            cache_dir: file_blocked.clone(),
            cache_fallback: Some(fallback.clone()),
            data_dir: root.join("data"),
        };
        assert_eq!(cfg.effective_cache_dir(), fallback.as_path());
        assert_eq!(cfg.effective_cache_subdir("pipelines"), fallback.join("pipelines"));
        assert!(!fallback.exists());

        // Explicit cache without fallback stays as given even when blocked.
        let explicit_cfg = Config {
            cache_fallback: None,
            ..cfg.clone()
        };
        assert_eq!(explicit_cfg.effective_cache_dir(), file_blocked.as_path());
        assert_eq!(explicit_cfg.effective_cache_subdir("pipelines"), file_blocked.join("pipelines"));

        // Non-existent preferred sibling under writable parent resolves without creating it.
        let writable_preferred = root.join("Writable.larp-cache");
        let writable_cfg = Config {
            cache_dir: writable_preferred.clone(),
            ..cfg
        };
        assert_eq!(writable_cfg.effective_cache_dir(), writable_preferred.as_path());
        assert_eq!(writable_cfg.effective_cache_subdir("pipelines"), writable_preferred.join("pipelines"));
        assert!(!writable_preferred.exists());

        // Read-only existing root or unwritable parent falls back without creating directories.
        if refuse_writes(&ro_parent) {
            let missing_under_ro = ro_parent.join("Missing.larp-cache");
            let ro_cfg = Config {
                game_dir: None,
                cache_dir: missing_under_ro.clone(),
                cache_fallback: Some(fallback.clone()),
                data_dir: root.join("data"),
            };
            assert_eq!(ro_cfg.effective_cache_dir(), fallback.as_path());
            assert_eq!(ro_cfg.effective_cache_subdir("pipelines"), fallback.join("pipelines"));
            assert!(!missing_under_ro.exists());
            assert!(!fallback.exists());
            let dir_only_ro = Config {
                cache_dir: ro_parent.clone(),
                ..ro_cfg
            };
            assert_eq!(dir_only_ro.effective_cache_dir(), fallback.as_path());
        }
        allow_writes(&ro_parent);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cache_dir_usable_validates_without_creating_folders() {
        let root = scratch("usable-check");
        std::fs::create_dir_all(&root).expect("scratch folder");
        let target = root.join("nested").join("pipelines");
        assert_eq!(cache_dir_usable(&target).unwrap(), target);
        assert!(!root.join("nested").exists());

        let file = root.join("blocking");
        std::fs::write(&file, b"").expect("blocking file");
        assert!(cache_dir_usable(&file).is_err());
        assert!(cache_dir_usable(&file.join("pipelines")).is_err());

        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("pipelines-never-made");
        assert!(cache_dir_usable(&inside).is_err());
        assert!(!inside.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_writable_game_volume_cache_is_kept_without_leaving_the_probe() {
        let root = scratch("game-volume-writable");
        let preferred = root.join("Game.larp-cache");
        let fallback = root.join("user-cache");
        let cache = subdir_with_fallback(&preferred, Some(&fallback), "pipelines").expect("the game-volume cache");
        assert_eq!(cache, preferred.join("pipelines"));
        assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0, "no probe left behind");
        assert!(!fallback.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_write_probe_leaves_an_existing_file_or_hardlink_alone() {
        let root = scratch("probe-existing");
        let dir = root.join("pipelines");
        std::fs::create_dir_all(&dir).expect("the cache folder");
        let outside = root.join("elsewhere.bin");
        std::fs::write(&outside, b"kept").expect("a file outside the cache");
        // The name the probe once took, as a hardlink to the file outside,
        // and a plain file beside it.
        let old_name = dir.join(format!(".larp-write-probe-{}", std::process::id()));
        std::fs::hard_link(&outside, &old_name).expect("a hardlink in the cache");
        let plain = dir.join(".larp-write-probe");
        std::fs::write(&plain, b"also kept").expect("a plain file in the cache");
        probe_writable(&dir).expect("a writable folder");
        assert_eq!(std::fs::read(&outside).unwrap(), b"kept");
        assert_eq!(std::fs::read(&old_name).unwrap(), b"kept");
        assert_eq!(std::fs::read(&plain).unwrap(), b"also kept");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "no probe left behind");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_cache_fallback_recorded_at_load_holds_after_the_game_folder_moves() {
        let root = scratch("fallback-recorded");
        let game = root.join("Game");
        std::fs::create_dir_all(&game).expect("the game folder");
        let blocked = root.join("Game.larp-cache");
        std::fs::write(&blocked, b"not a directory").expect("the blocking file");
        let fallback = root.join("user-cache");
        let cfg = Config {
            game_dir: Some(game.clone()),
            cache_dir: blocked,
            cache_fallback: Some(fallback.clone()),
            data_dir: root.join("data"),
        };
        // Nothing about the game folder is looked up again when the cache opens.
        std::fs::remove_dir_all(&game).expect("the game folder removed");
        let cache = cfg.cache_subdir("pipelines").expect("the fallback recorded at load");
        assert_eq!(cache, fallback.join("pipelines"));
        let _ = std::fs::remove_dir_all(root);
    }

    /// Relative roots are made absolute at load, against the working
    /// directory then, so a later change of it does not move them.
    #[test]
    fn relative_roots_are_made_absolute_at_load() {
        let cwd = std::env::current_dir().expect("the working directory");
        let rel_game = Path::new("relative").join("game");
        let rel_cache = Path::new("relative").join("cache");
        let rel_data = Path::new("relative").join("data");
        let cfg = Config::from_values(
            Some(rel_game.clone()),
            Some(rel_cache.clone()),
            Some(rel_data.clone()),
        )
        .expect("the configuration");
        assert_eq!(cfg.game_dir, Some(cwd.join(&rel_game)));
        assert_eq!(cfg.cache_dir, cwd.join(&rel_cache));
        assert_eq!(cfg.cache_fallback, None);
        assert_eq!(cfg.data_dir, cwd.join(&rel_data));
        let defaults = Config::from_values(None, None, None).expect("the defaults");
        assert!(defaults.cache_dir.is_absolute() && defaults.data_dir.is_absolute());
        assert!(defaults.cache_fallback.is_none_or(|p| p.is_absolute()));
    }

    #[test]
    fn a_game_volume_cache_inside_the_source_tree_falls_back() {
        let root = scratch("game-volume-inside-repo");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        std::fs::write(root.join(".larp-root"), b"").expect("the repo marker");
        let game = root.join("Game");
        std::fs::create_dir_all(&game).expect("the game folder");
        let blocked = game.with_file_name("Game.larp-cache");
        let fallback = root.with_file_name(format!(
            "larp-core-config-user-cache-{}",
            std::process::id()
        ));
        let cache = subdir_with_fallback(&blocked, Some(&fallback), "pipelines")
            .expect("the per-user fallback");
        assert_eq!(cache, fallback.join("pipelines"));
        assert!(cache.is_dir());
        assert!(!blocked.exists(), "the source tree must remain untouched");
        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(fallback);
    }

    #[test]
    fn saturating_decimal_parse_saturates_and_rejects_malformed() {
        assert_eq!(parse_saturating_u128("0"), Some(0));
        assert_eq!(parse_saturating_u128("  +42 "), Some(42));
        assert_eq!(parse_saturating_u128("18446744073709551615"), Some(u64::MAX as u128));
        // Past the width is still enormous, never a fallback.
        assert_eq!(parse_saturating_u128("18446744073709551616"), Some(18446744073709551616));
        assert_eq!(
            parse_saturating_u128("340282366920938463463374607431768211455"),
            Some(u128::MAX)
        );
        assert_eq!(
            parse_saturating_u128("340282366920938463463374607431768211456"),
            Some(u128::MAX)
        );
        for bad in ["", " ", "+", "-1", "1.5", "12x", "x12"] {
            assert_eq!(parse_saturating_u128(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn neither_asks_for_no_pipelines_folder() {
        assert_eq!(pipelines_override(None, None), None);
    }

    #[test]
    fn the_environment_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), None),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(None, Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn the_environment_wins_over_the_settings_file() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn an_empty_environment_value_is_as_unset() {
        assert_eq!(pipelines_override(env(""), None), None);
        assert_eq!(
            pipelines_override(env(""), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn default_or_nothing_in_the_settings_file_is_as_unset() {
        for nothing in ["", "   ", "default", "Default", " default ", "\"\""] {
            assert_eq!(pipelines_override(None, Some(nothing)), None, "{nothing:?}");
        }
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some("default")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_value_is_trimmed_and_unquoted() {
        assert_eq!(
            pipelines_override(None, Some("  \"E:\\my cache\\pipelines\" ")),
            Some((PathBuf::from(r"E:\my cache\pipelines"), PipelinesFrom::Settings))
        );
    }

    /// cmd keeps the quotes of `set LARP_PIPELINE_CACHE_DIR="D:\my pso"` and
    /// the space before `&&`; the variable is read as the file's value is.
    #[test]
    fn the_environment_value_is_trimmed_and_unquoted() {
        for value in ["\"D:\\my pso\"", "D:\\my pso ", " \"D:\\my pso\" "] {
            assert_eq!(
                pipelines_override(env(value), None),
                Some((PathBuf::from(r"D:\my pso"), PipelinesFrom::Env)),
                "{value:?}"
            );
        }
        // Quotes alone are as unset.
        assert_eq!(pipelines_override(env("\"\""), None), None);
    }

    /// A plain, unquoted value passes through byte-identical.
    #[test]
    fn a_plain_environment_value_is_taken_as_it_is() {
        assert_eq!(env_path_value(OsStr::new(r"D:\pso")), Some(PathBuf::from(r"D:\pso")));
    }

    /// cmd keeps the quotes of `set LARP_CACHE_DIR="D:\my pso"`; the value is
    /// read as `pipelines_override` reads it, and quotes alone are as unset.
    #[test]
    fn an_environment_path_value_is_trimmed_and_unquoted() {
        assert_eq!(
            env_path_value(OsStr::new("\"D:\\my pso\"")),
            Some(PathBuf::from(r"D:\my pso"))
        );
        assert_eq!(env_path_value(OsStr::new("\"\"")), None);
    }

    /// A folder of this test's own under the system's temporary folder.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-core-config-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_cache_folder_elsewhere_is_created_and_absolute() {
        let root = scratch("made");
        let made = cache_dir_at(&root.join("a").join("pipelines")).expect("a folder under the temporary folder");
        assert!(made.is_absolute());
        assert!(made.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_that_cannot_be_made_is_refused() {
        let root = scratch("refused");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        let file = root.join("a-file");
        std::fs::write(&file, b"").expect("the scratch file");
        assert!(cache_dir_at(&file.join("pipelines")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An empty `XDG_CACHE_HOME` (exported blank by some session scripts)
    /// or `LOCALAPPDATA` is as unset, and a relative one is ignored, as the
    /// XDG base directory rule asks: the folders must not land relative to
    /// the current folder.
    #[cfg(unix)]
    #[test]
    fn an_empty_or_relative_base_folder_is_as_unset() {
        let home = env("/home/u");
        let cache = Some(PathBuf::from("/home/u/.cache"));
        assert_eq!(default_base(None, env(""), home), cache);
        assert_eq!(default_base(env(""), None, home), cache);
        assert_eq!(default_base(env(""), env(""), home), cache);
        assert_eq!(default_base(None, env("cache"), home), cache);
        assert_eq!(default_base(None, None, env("")), None);
        assert_eq!(
            default_base(None, env("/xdg"), home),
            Some(PathBuf::from("/xdg"))
        );
        assert_eq!(
            default_base(env("/local"), env("/xdg"), home),
            Some(PathBuf::from("/local"))
        );
    }

    /// Relative and drive-relative Windows paths are as unset, so defaults
    /// never depend on the current folder.
    #[cfg(windows)]
    #[test]
    fn windows_default_base_ignores_relative_paths_and_uses_priority_order() {
        let home = env(r"C:\Users\u");
        let home_cache = Some(PathBuf::from(r"C:\Users\u\.cache"));
        assert_eq!(default_base(None, env("cache"), home), home_cache);
        assert_eq!(default_base(None, env(r"E:xdg"), home), home_cache);
        assert_eq!(
            default_base(env("cache"), env(r"E:\xdg"), home),
            Some(PathBuf::from(r"E:\xdg"))
        );
        assert_eq!(
            default_base(None, env(r"E:\xdg"), home),
            Some(PathBuf::from(r"E:\xdg"))
        );
        assert_eq!(
            default_base(env(r"D:\local"), env(r"E:\xdg"), home),
            Some(PathBuf::from(r"D:\local"))
        );
    }

    /// The data folder reads each base as the cache does: an empty or
    /// relative `XDG_DATA_HOME`, `LOCALAPPDATA` or `HOME` is as unset.
    #[cfg(unix)]
    #[test]
    fn an_empty_or_relative_data_base_is_as_unset() {
        let home = env("/home/u");
        let share = PathBuf::from("/home/u/.local/share/larp/data");
        let data = |local, xdg, home| default_data_dir_from(local, xdg, None, home).ok();
        assert_eq!(data(None, env(""), home), Some(share.clone()));
        assert_eq!(data(None, env("share"), home), Some(share.clone()));
        assert_eq!(data(env(""), None, home), Some(share.clone()));
        assert_eq!(data(env("local"), None, home), Some(share.clone()));
        assert_eq!(data(env(""), env(""), home), Some(share));
        assert_eq!(data(None, None, env("")), None);
        assert_eq!(data(None, None, env("home")), None);
        assert_eq!(
            data(None, env("/xdg"), env("home")),
            Some(PathBuf::from("/xdg/larp/data"))
        );
    }

    /// `LOCALAPPDATA` (when absolute) wins on every OS for the data folder as
    /// for the cache, so a Wine or Proton prefix that exports it keeps both
    /// under it; XDG values are not consulted then.
    #[cfg(unix)]
    #[test]
    fn an_absolute_local_appdata_wins_for_data_as_for_cache() {
        let local = env("/prefix/AppData/Local");
        assert_eq!(
            default_data_dir_from(local, env("/xdg/share"), env("/xdg/cache"), env("/home/u")).ok(),
            Some(PathBuf::from("/prefix/AppData/Local/larp/data"))
        );
        assert_eq!(
            default_base(local, env("/xdg/cache"), env("/home/u")),
            Some(PathBuf::from("/prefix/AppData/Local"))
        );
    }

    /// Cache and data resolve on their own, so a one-sided override (the
    /// other `LARP_*_DIR` set) needs only its own base.
    #[cfg(unix)]
    #[test]
    fn the_data_default_needs_only_its_own_base() {
        assert_eq!(
            default_data_dir_from(None, env("/xdg/share"), None, None).ok(),
            Some(PathBuf::from("/xdg/share/larp/data"))
        );
        assert_eq!(
            default_base(None, env("/xdg/cache"), None),
            Some(PathBuf::from("/xdg/cache"))
        );
        assert!(default_data_dir_from(None, None, env("/xdg/cache"), None).is_err());
    }

    #[test]
    fn data_an_earlier_larp_left_in_the_cache_folder_is_kept() {
        let root = scratch("legacy-data");
        let home = root.join("home");
        let legacy = home.join(".cache").join("larp").join("data");
        std::fs::create_dir_all(&legacy).expect("create legacy data dir");
        let got = default_data_dir_from(None, None, None, Some(home.as_os_str()));
        assert_eq!(got.ok(), Some(legacy));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// With no data base at all (only `XDG_CACHE_HOME` set), data an earlier
    /// larp left under the cache base is still found; with none there, the
    /// missing base stays an error.
    #[test]
    fn cache_folder_data_is_kept_when_no_data_base_resolves() {
        let root = scratch("legacy-cache-only");
        let cache = root.join("xdg-cache");
        let legacy = cache.join("larp").join("data");
        let data = || default_data_dir_from(None, None, Some(cache.as_os_str()), None);
        assert!(data().is_err(), "no data base and no data in the cache folder");
        std::fs::create_dir_all(&legacy).expect("create legacy data dir");
        assert_eq!(data().ok(), Some(legacy));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_new_data_folder_wins_once_it_exists() {
        let root = scratch("both-data");
        let home = root.join("home");
        let legacy = home.join(".cache").join("larp").join("data");
        let preferred = home.join(".local").join("share").join("larp").join("data");
        std::fs::create_dir_all(&legacy).expect("create legacy data dir");
        std::fs::create_dir_all(&preferred).expect("create preferred data dir");
        let got = default_data_dir_from(None, None, None, Some(home.as_os_str()));
        assert_eq!(got.ok(), Some(preferred));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_inside_the_source_tree_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("pipelines-never-made");
        assert!(cache_dir_at(&inside).is_err());
        assert!(!inside.exists());
    }
}
