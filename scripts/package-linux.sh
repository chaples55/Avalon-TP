#!/usr/bin/env bash
# Build and package a Linux RDNA2+3+4 HIP release of Valinor:
#   - dist/valinor-linux-x64-hip.tar.gz       (self-updater payload + .sha256)
#   - dist/Valinor-Installer-linux-x64.run    (single-file self-extracting installer + .sha256)
#   - dist/install.sh                         (curl|bash online installer)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROCM_PATH="${ROCM_PATH:-/opt/rocm-10.2}"
GPU_TARGETS="${GPU_TARGETS:-gfx10-3-generic;gfx11-generic;gfx12-generic}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-release-linux}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"
JOBS="${JOBS:-$(nproc)}"
SKIP_BUILD=0

while [ $# -gt 0 ]; do
    case "$1" in
        --rocm)       ROCM_PATH="$2"; shift 2 ;;
        --targets)    GPU_TARGETS="$2"; shift 2 ;;
        --build-dir)  BUILD_DIR="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

COMMIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
SHORT_SHA="${COMMIT_SHA:0:9}"

echo "=== Packaging Valinor Linux Release ($SHORT_SHA) ==="
echo "  ROCm:    $ROCM_PATH"
echo "  Targets: $GPU_TARGETS"
echo "  Build:   $BUILD_DIR"

if [ "$SKIP_BUILD" -eq 0 ]; then
    cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DGGML_CPU_MULTI_VARIANT=ON \
        -DGGML_HIP=ON \
        -DGGML_HIP_OFFLOAD_COMPRESS=ON \
        -DAMDGPU_TARGETS="$GPU_TARGETS" \
        -DGPU_TARGETS="$GPU_TARGETS" \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DVALINOR_GIT_SHA_OVERRIDE="$COMMIT_SHA" \
        -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
        -DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" \
        -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
        -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
        -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include" \
        -DCMAKE_INSTALL_RPATH='$ORIGIN' \
        -DCMAKE_BUILD_RPATH='$ORIGIN'

    cmake --build "$BUILD_DIR" -j"$JOBS" --target llama-server valinor-launcher valinor-memd
fi

STAGE_DIR="$OUT_DIR/stage-linux"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR" "$OUT_DIR"

BIN_DIR="$BUILD_DIR/bin"
cp -a "$BIN_DIR/valinor-launcher" "$STAGE_DIR/"
cp -a "$BIN_DIR/llama-server" "$STAGE_DIR/"
[ -f "$BIN_DIR/valinor-memd" ] && cp -a "$BIN_DIR/valinor-memd" "$STAGE_DIR/"

# Copy all built Valinor/GGML/llama shared libraries (preserving SONAME symlinks)
for lib in "$BIN_DIR"/libggml*.so* "$BIN_DIR"/libllama*.so* "$BIN_DIR"/libmtmd*.so*; do
    [ -e "$lib" ] && cp -a "$lib" "$STAGE_DIR/"
done

# Ensure all 6 CPU ISA variant plugins were built and staged
for v in sse42 haswell alderlake icelake zen4 sapphirerapids; do
    if [ ! -f "$STAGE_DIR/libggml-cpu-$v.so" ]; then
        echo "ERROR: missing CPU multi-variant plugin libggml-cpu-$v.so in $STAGE_DIR" >&2
        exit 1
    fi
done

# Verify per-tier x86-64 CPU multi-variant ISA boundaries (Issue #13)
OBJDUMP_BIN=""
if [ -x "$ROCM_PATH/lib/llvm/bin/llvm-objdump" ]; then
    OBJDUMP_BIN="$ROCM_PATH/lib/llvm/bin/llvm-objdump"
elif command -v llvm-objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="$(command -v llvm-objdump)"
elif command -v objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="$(command -v objdump)"
fi
if [ -n "$OBJDUMP_BIN" ]; then
    echo "==> Verifying per-tier x86-64 CPU multi-variant ISA boundaries..."
    PAT_AVX='\bymm[0-9]+\b|\bzmm[0-9]+\b|\b[xy]mm(1[6-9]|2[0-9]|3[01])\b|\{k[1-7]\}|\bk(mov|and|or|xor|not|test|add|shift)[bwdq]\b|\bvfmadd|\bvpdp(busd|busds|wssd|wssds)\b|\bvdpbf16ps\b|\btile(loadd|loaddt1|stored|zero|release)\b|\btdp(bssd|bsud|busd|buud|bf16ps)\b'
    PAT_AVX512='\bzmm[0-9]+\b|\b[xy]mm(1[6-9]|2[0-9]|3[01])\b|\{k[1-7]\}|\bk(mov|and|or|xor|not|test|add|shift)[bwdq]\b'
    PAT_VNNI='\bvpdp(busd|busds|wssd|wssds)\b'
    PAT_BF16='\bvdpbf16ps\b'
    PAT_AMX='\btile(loadd|loaddt1|stored|zero|release)\b|\btdp(bssd|bsud|busd|buud|bf16ps)\b'
    PAT_NO_V3PLUS="$PAT_AVX512|$PAT_VNNI|$PAT_BF16|$PAT_AMX"
    PAT_NO_AVX512="$PAT_AVX512|$PAT_BF16|$PAT_AMX"
    PAT_NO_BF16_AMX="$PAT_BF16|$PAT_AMX"

    TMP_DIS="$(mktemp)"
    trap 'rm -f "$TMP_DIS"' EXIT
    for bin in "$STAGE_DIR/llama-server" "$STAGE_DIR/valinor-launcher" "$STAGE_DIR/valinor-memd" "$STAGE_DIR"/libggml*.so* "$STAGE_DIR"/libllama*.so* "$STAGE_DIR"/libmtmd*.so*; do
        [ -f "$bin" ] && [ ! -L "$bin" ] || continue
        bname="$(basename "$bin")"
        BAN_RE="$PAT_NO_V3PLUS"
        REQ_RE=""
        TIER="portable x86-64-v3"
        case "$bname" in
            libggml-cpu.so*)             BAN_RE="$PAT_AVX";         TIER="baseline x86-64 dispatcher" ;;
            libggml-cpu-sse42.so)        BAN_RE="$PAT_AVX";         TIER="SSE4.2 variant" ;;
            libggml-cpu-haswell.so)      BAN_RE="$PAT_NO_V3PLUS";   REQ_RE='\bymm([0-9]|1[0-5])\b'; TIER="Haswell/Zen1-3 AVX2 variant" ;;
            libggml-cpu-alderlake.so)    BAN_RE="$PAT_NO_AVX512";   REQ_RE="$PAT_VNNI";             TIER="AlderLake AVX2+VNNI variant" ;;
            libggml-cpu-icelake.so)      BAN_RE="$PAT_NO_BF16_AMX"; REQ_RE='\bzmm[0-9]+\b';         TIER="IceLake AVX-512+VBMI+VNNI variant" ;;
            libggml-cpu-zen4.so)         BAN_RE="$PAT_AMX";         REQ_RE='\bzmm[0-9]+\b';         TIER="Zen4/5 AVX-512+VBMI+VNNI+BF16 variant" ;;
            libggml-cpu-sapphirerapids.so) BAN_RE="";               REQ_RE='\btile|\btdp|\bzmm[0-9]+\b'; TIER="SapphireRapids AVX-512+AMX variant" ;;
        esac
        "$OBJDUMP_BIN" -d --no-show-raw-insn "$bin" > "$TMP_DIS" 2>/dev/null
        if [ -n "$BAN_RE" ]; then
            HITS="$(grep -E -m 3 "$BAN_RE" "$TMP_DIS" || true)"
            if [ -n "$HITS" ]; then
                echo "ERROR: staged binary $bname violated $TIER ISA boundary:" >&2
                echo "$HITS" >&2
                exit 1
            fi
        fi
        if [ -n "$REQ_RE" ]; then
            if ! grep -Eq "$REQ_RE" "$TMP_DIS"; then
                echo "ERROR: staged binary $bname ($TIER) is missing expected ISA instructions ($REQ_RE)!" >&2
                exit 1
            fi
        fi
    done
    rm -f "$TMP_DIS"
    trap - EXIT
    echo "  OK: all staged binaries & CPU variants passed strict per-tier ISA verification."
fi

# Bundle icon & draft-vocab
cp "$REPO_ROOT/tools/valinor-launcher/web/favicon.svg" "$STAGE_DIR/valinor.svg"
if [ -d "$REPO_ROOT/data/draft-vocab" ]; then
    mkdir -p "$STAGE_DIR/data/draft-vocab"
    cp -a "$REPO_ROOT/data/draft-vocab"/. "$STAGE_DIR/data/draft-vocab/"
fi
echo "$SHORT_SHA" > "$STAGE_DIR/VERSION.txt"

# 1. Create updater payload tarball
TAR_PATH="$OUT_DIR/valinor-linux-x64-hip.tar.gz"
tar -czf "$TAR_PATH" -C "$STAGE_DIR" .
TAR_SHA="$(sha256sum "$TAR_PATH" | awk '{print $1}')"
echo "$TAR_SHA  valinor-linux-x64-hip.tar.gz" > "$TAR_PATH.sha256"
echo "  TAR.GZ: $(du -h "$TAR_PATH" | cut -f1)  SHA256=$TAR_SHA"

# 2. Copy standalone online install.sh
cp "$REPO_ROOT/packaging/linux/install.sh" "$OUT_DIR/install.sh"
chmod +x "$OUT_DIR/install.sh"

# 3. Build single-file self-extracting Valinor-Installer-linux-x64.run
RUN_PATH="$OUT_DIR/Valinor-Installer-linux-x64.run"
cat > "$RUN_PATH" << 'STUB_EOF'
#!/usr/bin/env bash
# Valinor Linux Self-Extracting Installer (RDNA2 + RDNA3 + RDNA4)
set -euo pipefail
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
ARCHIVE_LINE="$(awk '/^__VALINOR_PAYLOAD_BELOW__$/ {print NR + 1; exit 0;}' "$0")"
tail -n +"$ARCHIVE_LINE" "$0" | tar -xz -C "$TMPDIR"
exec bash "$TMPDIR/_install.sh" --from-dir "$TMPDIR" "$@"
exit 0
__VALINOR_PAYLOAD_BELOW__
STUB_EOF

cp "$REPO_ROOT/packaging/linux/install.sh" "$STAGE_DIR/_install.sh"
chmod +x "$STAGE_DIR/_install.sh"
tar -cz -C "$STAGE_DIR" . >> "$RUN_PATH"
rm -f "$STAGE_DIR/_install.sh"
chmod +x "$RUN_PATH"

RUN_SHA="$(sha256sum "$RUN_PATH" | awk '{print $1}')"
echo "$RUN_SHA  Valinor-Installer-linux-x64.run" > "$RUN_PATH.sha256"
echo "  RUN:    $(du -h "$RUN_PATH" | cut -f1)  SHA256=$RUN_SHA"
echo "=== Done! Artifacts in $OUT_DIR ==="
