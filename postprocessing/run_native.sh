#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="${POSTPROCESS_BUILD_DIR:-$here/build}"
vectors="${POSTPROCESS_VECTORS_DIR:-$build/vectors}"
mkdir -p "$build"

if [[ ! -f "$vectors/manifest.tsv" ]]; then
    "${PYTHON:-python3}" "$here/generate_vectors.py" "$vectors"
fi
"${CXX:-c++}" -std=c++14 -O3 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas \
    "$here/testbench.cpp" "$here/mask_proto_gemm.cpp" "$here/mask_upsample_bin.cpp" \
    -o "$build/testbench"
"$build/testbench" "$vectors" | tee "$build/validation.csv"
