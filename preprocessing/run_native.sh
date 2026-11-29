#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
size="${YOLO_INPUT_SIZE:-320}"
run="$(mktemp -d "${TMPDIR:-/tmp}/yolo-preprocess.XXXXXX")"
printf 'Test output directory: %s\n' "$run"
"${PYTHON:-python3}" "$here/generate_vectors.py" "$run/vectors" --size "$size"
"${CXX:-c++}" -std=c++14 -O2 -Wall -Wextra -DYOLO_INPUT_SIZE="$size" \
  "$here/letterbox_resize.cpp" "$here/norm_quant_stream.cpp" "$here/testbench.cpp" -o "$run/testbench"
"$run/testbench" "$run/vectors" "$run" | tee "$run/correctness.csv"
"${CXX:-c++}" -std=c++14 -O2 -DYOLO_INPUT_SIZE="$size" \
  -DYOLO_WIDE_EXPERIMENT -DTEST_LETTERBOX_WIDE \
  "$here/letterbox_resize.cpp" "$here/testbench.cpp" -o "$run/testbench_wide"
"$run/testbench_wide" "$run/vectors" | tee "$run/wide_correctness.csv"
"${PYTHON:-python3}" "$here/check_model.py" "$run" --size "$size" | tee "$run/model_check.json"
