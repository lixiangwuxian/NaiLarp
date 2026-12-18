#!/usr/bin/env bash
# linux/run.sh exposes LARP_LINUX_FSR_DIR (and any symlinked FidelityFX DLL
# targets) to Pressure Vessel via PRESSURE_VESSEL_FILESYSTEMS_RW, matching
# linux/setup.sh and LARP_LINUX_DLSS_DIR.
# Run: linux/tests/fsr-pressure-vessel.sh   (exit status 0 when every case passes)
set -euo pipefail

linux_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
tmp="$(mktemp -d)"
fsr_target_dir=""
trap 'rm -rf "$tmp"; [[ -z "$fsr_target_dir" ]] || rm -rf "$fsr_target_dir"' EXIT

mkdir -p "$tmp/package/linux" "$tmp/package/bin" "$tmp/proton" "$tmp/fsr"
cp "$linux_dir/run.sh" "$linux_dir/common.sh" "$tmp/package/linux/"
touch "$tmp/package/bin/larp.exe" "$tmp/game.exe" "$tmp/proton/proton"

# The live-filesystem subcheck needs a symlink target directory that the
# Pressure Vessel path filter keeps (paths under /tmp, /home, /var and the
# other system roots are excluded on purpose) and that the current user can
# create. On CI that is RUNNER_TOOL_CACHE; on a non-root workstation /mnt
# and /opt are root-owned, so the subcheck is skipped instead of failing on
# mkdir. The source is the temporary package copy created above.
# shellcheck source=/dev/null
source "$tmp/package/linux/common.sh"
fsr_target_root=""
for candidate in "${RUNNER_TOOL_CACHE:-}" /mnt /opt; do
  candidate="${candidate%/}"
  [[ -n "$candidate" && -d "$candidate" && -w "$candidate" ]] || continue
  # Ask the real filter instead of copying its exclusion list: a root it
  # drops would make the subcheck's mount assertion fail for the wrong reason.
  [[ ":$(larp_collect_pv_paths "$candidate"):" == *":$candidate:"* ]] || continue
  fsr_target_root="$candidate"
  break
done
if [[ -n "$fsr_target_root" ]]; then
  fsr_target_dir="$fsr_target_root/larp-fsr-symlink-target-${BASHPID}"
fi

fsr_mount="/mnt/larp-fsr-pv-test-$$"
dlss_mount="/mnt/larp-dlss-pv-test-$$"

extract_pv_rw() {
  local output="$1" line
  if ! line="$(grep -m1 '^PRESSURE_VESSEL_FILESYSTEMS_RW=' <<<"$output")"; then
    printf 'Missing PRESSURE_VESSEL_FILESYSTEMS_RW in --print-env output\n' >&2
    exit 1
  fi
  printf '%s\n' "${line#PRESSURE_VESSEL_FILESYSTEMS_RW=}"
}

# 1. External LARP_LINUX_FSR_DIR mount is included in PRESSURE_VESSEL_FILESYSTEMS_RW
#    alongside LARP_LINUX_DLSS_DIR (matching linux/setup.sh).
out="$(
  env -i PATH="$PATH" HOME="$tmp" LARP_LINUX_CONFIG=/dev/null \
    PROTONPATH="$tmp/proton" \
    LARP_LINUX_DLSS_DIR="$dlss_mount" \
    LARP_LINUX_FSR_DIR="$fsr_mount" \
    LARP_PRELOAD_THREADS=1 \
    bash "$tmp/package/linux/run.sh" --print-env --gpu amd "$tmp/game.exe"
)"
mounts=":$(extract_pv_rw "$out"):"
if [[ "$mounts" != *":$dlss_mount:"* ]]; then
  printf 'Control failed: expected %s in PRESSURE_VESSEL_FILESYSTEMS_RW=%s\n' "$dlss_mount" "$mounts" >&2
  exit 1
fi
if [[ "$mounts" != *":$fsr_mount:"* ]]; then
  printf 'Expected %s in PRESSURE_VESSEL_FILESYSTEMS_RW=%s\n' "$fsr_mount" "$mounts" >&2
  exit 1
fi

# 2. Symlinked FidelityFX DLLs inside LARP_LINUX_FSR_DIR also expose their
#    resolved target directory to Pressure Vessel.
mkdir -p "$tmp/helpers" "$tmp/target_dir"
dlls=(
  amd_fidelityfx_loader_dx12.dll
  amd_fidelityfx_upscaler_dx12.dll
  amd_fidelityfx_framegeneration_dx12.dll
)
for dll in "${dlls[@]}"; do
  touch "$tmp/target_dir/$dll"
done

# Exercise file-target -> parent-directory resolution with real files,
# independently of the PV path filter (which intentionally excludes /tmp).
for dll in "${dlls[@]}"; do
  target_file="$tmp/target_dir/$dll"
  target_parent="$(larp_pv_symlink_mount_path "$target_file")"
  if [[ "$target_parent" != "$tmp/target_dir" || "$target_parent" == "$target_file" ]]; then
    printf 'Expected symlink file target to mount its parent directory: %s (file %s)\n' "$target_parent" "$target_file" >&2
    exit 1
  fi
  ln -s "$target_file" "$tmp/fsr/$dll"
done

if [[ -n "$fsr_target_dir" ]]; then
  mkdir -p "$fsr_target_dir"
  touch "$fsr_target_dir/amd_fidelityfx_loader_dx12.dll" \
    "$fsr_target_dir/amd_fidelityfx_upscaler_dx12.dll" \
    "$fsr_target_dir/amd_fidelityfx_framegeneration_dx12.dll"
  real_realpath="$(command -v realpath)"
  cat > "$tmp/helpers/realpath" <<STUB
#!/usr/bin/env bash
if [[ "\${1:-}" == "-e" && "\${2:-}" == "$tmp/fsr/amd_fidelityfx_"*.dll ]]; then
  printf '%s/%s\n' "$fsr_target_dir" "\$(basename "\$2")"
  exit 0
fi
exec "$real_realpath" "\$@"
STUB
  chmod +x "$tmp/helpers/realpath"

  out_sym="$(
    env -i PATH="$tmp/helpers:$PATH" HOME="$tmp" LARP_LINUX_CONFIG=/dev/null \
      PROTONPATH="$tmp/proton" \
      LARP_LINUX_FSR_DIR="$tmp/fsr" \
      LARP_PRELOAD_THREADS=1 \
      bash "$tmp/package/linux/run.sh" --print-env --gpu amd "$tmp/game.exe"
  )"
  mounts_sym=":$(extract_pv_rw "$out_sym"):"
  for dll in "${dlls[@]}"; do
    if [[ "$mounts_sym" != *":$fsr_target_dir:"* || "$mounts_sym" == *":$fsr_target_dir/$dll:"* ]]; then
      printf 'Expected symlink target directory (not its file path) for %s in PRESSURE_VESSEL_FILESYSTEMS_RW=%s\n' "$dll" "$mounts_sym" >&2
      exit 1
    fi
  done
else
  printf 'Skipping the live symlink subcheck: no writable directory kept by the Pressure Vessel filter (checked RUNNER_TOOL_CACHE, /mnt, /opt).\n'
fi

printf 'FSR Pressure Vessel mount checks passed.\n'
