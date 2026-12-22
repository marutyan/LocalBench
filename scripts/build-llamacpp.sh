#!/usr/bin/env bash
# llama.cpp の最新 master を取得・ビルドし、conf/engine/llamacpp_<tag>.yaml を自動生成する。
# 使い方（emma で実行）: bash scripts/build-llamacpp.sh [tag] [cuda_archs]
# 例: bash scripts/build-llamacpp.sh 20261219 "75;120a-real"
set -euo pipefail

TAG="${1:-$(date +%Y%m%d)}"
ARCHS="${2:-75;120a-real}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="/home/emma/PrivateDev/llamacpp-${TAG}"
CUDA_ROOT="/home/emma/PrivateDev/cuda-13.0"

if [ ! -d "${TARGET}/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${TARGET}"
else
  git -C "${TARGET}" fetch --depth 1 origin master
  git -C "${TARGET}" reset --hard origin/master
fi

export PATH="${CUDA_ROOT}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_ROOT}/lib64:${LD_LIBRARY_PATH:-}"

configure_build() {
  local arch="$1"
  cmake -S "${TARGET}" -B "${TARGET}/build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${arch}"
}

if ! configure_build "${ARCHS}"; then
  if [ "${ARCHS}" = "75;120a-real" ]; then
    echo "75;120a-real が失敗したため 75;120-real へフォールバックします" >&2
    rm -rf "${TARGET}/build"
    ARCHS="75;120-real"
    configure_build "${ARCHS}"
  else
    exit 1
  fi
fi

cmake --build "${TARGET}/build" --target llama-server llama-bench -j 12
COMMIT="$(git -C "${TARGET}" rev-parse --short HEAD)"

ENGINE_YAML="${REPO_ROOT}/conf/engine/llamacpp_${TAG}.yaml"
cat > "${ENGINE_YAML}" <<EOF
# ${TAG} ビルドの llama.cpp（commit ${COMMIT}, CUDA_ARCH=${ARCHS}）。scripts/build-llamacpp.sh で生成。
id: llamacpp-${TAG}
kind: llamacpp
binary: ${TARGET}/build/bin/llama-server
source_dir: ${TARGET}
env:
  LD_LIBRARY_PATH: ${CUDA_ROOT}/lib64
host: 127.0.0.1
port: 0
startup_timeout_s: 600
EOF

echo "ビルドとエンジン設定の作成が完了: ${ENGINE_YAML} (commit=${COMMIT}, archs=${ARCHS})"
