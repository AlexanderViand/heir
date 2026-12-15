#!/usr/bin/env bash
# Builds and runs the max pool end-to-end tests (see README.md): for each model,
# the CPU client and the GPU server exchange keys, inputs and outputs as files.
#
# Usage: run_max_pool_e2e.sh CYCLOPS_SOURCE_DIR HEIR_BIN_DIR BUILD_DIR
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CYCLOPS_SOURCE_DIR HEIR_BIN_DIR BUILD_DIR" >&2
  exit 2
fi
cyclops=$(realpath "$1")
heir_bin=$(realpath "$2")
build=$(realpath -m "$3")
source_dir=$(dirname "$(realpath "$0")")
cc=${CC:-clang}
cxx=${CXX:-clang++}
# "native" also targets every other GPU in the host, which can be one that a
# Cyclops dependency does not support; set CUDA_ARCHITECTURES, for example to
# 120, to build for one architecture.
cuda_architectures=${CUDA_ARCHITECTURES:-native}

# heir-opt loads Cyclops' CPU planner library to plan the levels and the keys.
cmake -S "$cyclops/planner" -B "$build/planner" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
  -DBUILD_PLANNER_TEST=OFF
cmake --build "$build/planner" --target cyclops_planner

models=(${MAX_POOL_MODELS:-max_pool aligned_max_pool max_pool_2d max_pool_2d_padded})

configure_and_build() {
  local side=$1
  shift
  cmake -S "$source_dir" -B "$build/$side" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
    -DCYCLOPS_SOURCE_DIR="$cyclops" -DHEIR_BIN_DIR="$heir_bin" \
    -DCYCLOPS_PLANNER_DIR="$build/planner" "$@"
  cmake --build "$build/$side" --target "${models[@]/%/_$side}"
}

configure_and_build client -DMAX_POOL_SERVER=OFF
configure_and_build server -DMAX_POOL_SERVER=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_architectures" \
  -DCMAKE_CUDA_HOST_COMPILER="$cxx"

# The evaluation keys are several gigabytes, so the exchange directory is in
# BUILD_DIR, not in /tmp.
exchange_root="$build/exchange"
rm -rf "$exchange_root"
trap 'rm -rf "$exchange_root"' EXIT

# Runs the client and the server of one model; fails if either fails.
run_model() {
  local model=$1
  local exchange="$exchange_root/$model"
  mkdir -p "$exchange"
  echo "== $model"
  # The client needs no GPU.
  CUDA_VISIBLE_DEVICES="" "$build/client/${model}_client" "$exchange" &
  local client=$!
  local status=0
  if ! "$build/server/${model}_server" "$exchange"; then
    kill "$client" 2>/dev/null || true
    wait "$client" || true
    status=1
  elif ! wait "$client"; then
    status=1
  fi
  rm -rf "$exchange"
  return "$status"
}

failed=()
for model in "${models[@]}"; do
  run_model "$model" || failed+=("$model")
done
if [[ ${#failed[@]} -ne 0 ]]; then
  echo "failed: ${failed[*]}" >&2
  exit 1
fi
