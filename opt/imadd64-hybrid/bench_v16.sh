#!/usr/bin/env bash
set -euo pipefail

ICD="${MESA_PATCHED_ICD:-}"
if [ -f "$ICD" ]; then
    export VK_DRIVER_FILES="$ICD"
    echo "Using patched Mesa ICD: $ICD"
else
    echo "Patched ICD not found; using system Vulkan driver"
fi

echo "=== 1. Build & correctness verification (test + ####) ==="
make clean >/dev/null
make BATCH_N=511 INV_CHUNK=16 >/dev/null

MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaders,shaderdb ./vk-onion-miner test 8192 1 > agx_v16_dump.txt 2>&1
latest=$(ls -td test*.onion 2>/dev/null | head -n 1 || true)
if [ -n "$latest" ]; then
    python3 verify_key.py "$latest"
    rm -rf "$latest"
else
    echo "ERROR: test prefix not found!"
    cat agx_v16_dump.txt | tail -n 20
    exit 1
fi

echo ""
echo "=== 2. AGX v16 Shader Stats & Instruction Mix ==="
grep -E "spills:fills" agx_v16_dump.txt || true
grep -E '^[[:space:]]*[0-9a-f]+:[[:space:]]+[0-9a-f]{4,}' agx_v16_dump.txt \
  | awk '{for(i=2;i<=NF;i++) if($i !~ /^[0-9a-f]{4,}$/) {print $i; break}}' \
  | sort | uniq -c | sort -rn | head -n 12

echo ""
echo "=== 3. Benchmark (Patched Mesa vs Stock Mesa) ==="
echo "--- [A] Patched Mesa (imadd64): B=511 IC=16 T=32768 ---"
timeout -s INT 6 ./vk-onion-miner -p aaaaaaaa 32768 1 || true
echo ""
echo "--- [B] Patched Mesa (imadd64): B=511 IC=16 T=65536 ---"
timeout -s INT 6 ./vk-onion-miner -p aaaaaaaa 65536 1 || true
echo ""
echo "--- [C] Patched Mesa (imadd64): B=511 IC=16 T=65536 (imma####) ---"
timeout -s INT 6 ./vk-onion-miner -p 'imma####' 65536 1 || true
echo ""
echo "--- [D] Stock System Mesa (for A/B comparison): B=511 IC=16 T=65536 ---"
VK_DRIVER_FILES="" timeout -s INT 6 ./vk-onion-miner -p aaaaaaaa 65536 1 || true
echo ""
