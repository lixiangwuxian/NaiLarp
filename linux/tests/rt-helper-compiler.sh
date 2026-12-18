#!/usr/bin/env bash
# Verifies the Linux launcher identifies Wine's builtin D3DCompiler for RT helper shaders.
set -euo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LINUX_SRC="${LINUX_SRC:-$TESTS_DIR/..}"
WORK="$(cd "$(mktemp -d)" && pwd -P)"
cleanup() {
  [[ -z "${KEEP:-}" ]] || { echo "kept $WORK" >&2; return; }
  rm -rf "$WORK"
}
trap cleanup EXIT

BIN="$WORK/bin"
mkdir -p "$BIN"
for tool in bash dirname basename mkdir mktemp rm sed tr realpath cat nproc tail head cut grep awk uname id ls date find sort seq touch wc stat; do
  path="$(command -v "$tool" 2>/dev/null || true)"
  [[ "$path" == /* ]] && ln -s "$path" "$BIN/$tool"
done

cat > "$BIN/umu-run" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$BIN/xset" <<'EOF'
#!/usr/bin/env bash
echo "xset must not be called by the RT compiler test" >&2
exit 1
EOF
chmod +x "$BIN/umu-run" "$BIN/xset"

REL="$WORK/rel"
mkdir -p "$REL/linux" "$REL/bin" "$WORK/proton" "$WORK/game" "$WORK/home/larp/pfx/pfx"
cp "$LINUX_SRC/run.sh" "$LINUX_SRC/common.sh" "$REL/linux/"
printf 'binary\n' > "$REL/bin/larp.exe"
printf 'proton\n' > "$WORK/proton/proton"
chmod +x "$WORK/proton/proton"
printf 'exe\n' > "$WORK/game/game_scarlett_master.exe"
printf 'reg\n' > "$WORK/home/larp/pfx/pfx/system.reg"

LOG="$WORK/log"
mkdir -p "$LOG"
env -i PATH="$BIN:/usr/bin" HOME="$WORK/home" LARP_HOME="$WORK/home/larp" \
  LARP_LINUX_CONFIG=/dev/null LARP_NO_NIX_AUTO=1 LARP_LINUX_GPU=amd \
  LARP_LINUX_INHIBIT_IDLE=0 PROTONPATH="$WORK/proton" LOG="$LOG" \
  bash "$REL/linux/run.sh" --no-tail "$WORK/game/game_scarlett_master.exe" \
  > "$LOG/out" 2> "$LOG/err"

grep -Fq 'using Wine builtin compiler for RT helper shaders' "$LOG/err" || {
  cat "$LOG/err" >&2
  echo "FAIL: launcher did not identify the Wine builtin RT helper compiler" >&2
  exit 1
}
grep -Fq 'requires a D3D12 tier 1.1 device' "$LOG/err" || {
  cat "$LOG/err" >&2
  echo "FAIL: launcher did not report the D3D12 tier prerequisite" >&2
  exit 1
}
if grep -Fq 'host ray tracing will stay disabled' "$LOG/err"; then
  cat "$LOG/err" >&2
  echo "FAIL: launcher incorrectly disabled host ray tracing" >&2
  exit 1
fi

echo "ok: Wine builtin compiler notice and D3D12 tier prerequisite"
