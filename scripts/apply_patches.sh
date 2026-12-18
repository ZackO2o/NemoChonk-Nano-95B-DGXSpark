#!/usr/bin/env bash
# Apply all 32 DGX Spark (GB10 sm_121a) Hyper-Blackwell v7 patches to chonkengine-dual-sparks,
# compile with CUDA 13.0+ for sm_121a, and run the full CTest unit test suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${1:-$HOME/chonkengine-dual-sparks}"
BASE_COMMIT="0db391e"
JOBS="${BUILD_JOBS:-12}"

if [[ ! -d "$TARGET_DIR/.git" ]]; then
  echo "[clone] Cloning upstream chonkengine-dual-sparks into $TARGET_DIR..."
  git clone https://github.com/totally-tim/chonkengine-dual-sparks.git "$TARGET_DIR"
fi

cd "$TARGET_DIR"
echo "[git] Checking out base commit ${BASE_COMMIT}..."
git fetch origin || true
git checkout -B dgx-spark-opt "$BASE_COMMIT"

echo "[patch] Copying new Blackwell CUDA kernels & native Anthropic HTTP endpoint..."
cp "$REPO_ROOT/patches/q2_head_kernels.cu"         src/kernels/linear/q2_head_kernels.cu
cp "$REPO_ROOT/patches/mxfp4_kernels.cu"           src/kernels/linear/mxfp4_kernels.cu
cp "$REPO_ROOT/patches/int4_kernels.cu"            src/kernels/linear/int4_kernels.cu
cp "$REPO_ROOT/patches/anthropic_messages_http.cpp" src/serve/anthropic_messages_http.cpp
mkdir -p scripts
cp "$REPO_ROOT/scripts/start_nemochonk_v7.sh"      scripts/start_nemochonk_v7.sh
chmod +x scripts/start_nemochonk_v7.sh

echo "[patch] Applying unified 32-patch diff (chonkengine_dgx_spark_opt.patch)..."
git apply --whitespace=nowarn "$REPO_ROOT/patches/chonkengine_dgx_spark_opt.patch"

echo "[cmake] Configuring Release build for Blackwell sm_121a..."
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="121a"

echo "[build] Building with -j${JOBS}..."
cmake --build build -j"${JOBS}"

echo "[test] Running ctest verification..."
ctest --test-dir build --output-on-failure

echo "[done] chonkengine-dual-sparks v7 (Patches 1-32) built and verified at $TARGET_DIR/build/apps/chonkengine-serve"
