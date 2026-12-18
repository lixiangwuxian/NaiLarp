#!/usr/bin/env bash
# linux/setup.sh --check reports FidelityFX FSR DLL presence on AMD hosts
# (packaged bin/fsr or LARP_LINUX_FSR_DIR), matching NVIDIA's DLSS check.
# Run: linux/tests/setup-fsr-check.sh   (exit status 0 when every case passes)
set -euo pipefail

linux_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

mkdir -p "$tmp/package/linux" "$tmp/package/bin" "$tmp/proton" "$tmp/fsr" "$tmp/dlss"
cp "$linux_dir/setup.sh" "$linux_dir/common.sh" "$tmp/package/linux/"
touch "$tmp/proton/proton"

run_check() {
  local vendor="$1"
  env -i PATH="$PATH" HOME="$tmp" LARP_LINUX_CONFIG=/dev/null \
    LARP_LINUX_GPU="$vendor" \
    PROTONPATH="$tmp/proton" \
    LARP_LINUX_DATA="$tmp/data" \
    LARP_LINUX_CACHE="$tmp/cache" \
    LARP_LINUX_DLSS_DIR="$tmp/dlss" \
    LARP_LINUX_FSR_DIR="$tmp/fsr" \
    WINEPREFIX="$tmp/pfx" \
    bash "$tmp/package/linux/setup.sh" --check
}

assert_line() {
  local output="$1" expected="$2" label="$3"
  if ! grep -Fqx "$expected" <<<"$output"; then
    printf 'FAIL (%s): expected line:\n  %s\nin output:\n%s\n' "$label" "$expected" "$output" >&2
    exit 1
  fi
}

fsr_dlls=(
  amd_fidelityfx_loader_dx12.dll
  amd_fidelityfx_upscaler_dx12.dll
  amd_fidelityfx_framegeneration_dx12.dll
)

# 1. AMD with no FSR DLLs: all three report missing in LARP_LINUX_FSR_DIR.
out_missing="$(run_check amd)"
for dll in "${fsr_dlls[@]}"; do
  assert_line "$out_missing" "  $dll: missing in $tmp/fsr" "amd-missing-$dll"
done

# 2. AMD with DLLs installed in LARP_LINUX_FSR_DIR: all three report present there.
for dll in "${fsr_dlls[@]}"; do
  touch "$tmp/fsr/$dll"
done
out_user="$(run_check amd)"
for dll in "${fsr_dlls[@]}"; do
  assert_line "$out_user" "  $dll: present ($tmp/fsr/$dll)" "amd-user-dir-$dll"
done

# 3. AMD with release-package DLLs only: bin/fsr is used when the user directory is empty.
mkdir -p "$tmp/package/bin/fsr"
for dll in "${fsr_dlls[@]}"; do
  rm -f "$tmp/fsr/$dll"
  touch "$tmp/package/bin/fsr/$dll"
done
out_pkg="$(run_check amd)"
for dll in "${fsr_dlls[@]}"; do
  assert_line "$out_pkg" "  $dll: present ($tmp/package/bin/fsr/$dll)" "amd-package-dir-$dll"
done

# 4. With both locations populated, LARP_LINUX_FSR_DIR wins, matching linux/run.sh.
for dll in "${fsr_dlls[@]}"; do
  touch "$tmp/fsr/$dll"
done
out_mixed="$(run_check amd)"
for dll in "${fsr_dlls[@]}"; do
  assert_line "$out_mixed" "  $dll: present ($tmp/fsr/$dll)" "amd-mixed-user-dir-$dll"
  if grep -Fq "$tmp/package/bin/fsr/$dll" <<<"$out_mixed"; then
    printf 'FAIL (amd-mixed-%s): check reported package path instead of runtime user path\n%s\n' "$dll" "$out_mixed" >&2
    exit 1
  fi
done

# 5. Control path: NVIDIA reports DLSS DLLs and does not print AMD FSR lines.
out_nv="$(run_check nvidia)"
assert_line "$out_nv" "  nvngx_dlss.dll: missing in $tmp/dlss" "nvidia-control"
if grep -Fq "amd_fidelityfx_" <<<"$out_nv"; then
  printf 'FAIL (nvidia-control): unexpected AMD FSR line in NVIDIA --check output:\n%s\n' "$out_nv" >&2
  exit 1
fi

printf 'Setup --check FSR parity tests passed.\n'
