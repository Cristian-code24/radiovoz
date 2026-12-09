#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
OUTPUT_DIR="$ROOT_DIR/build/native"

if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "No se encontró $CXX. Instala g++ o ejecuta la aplicación con el RMS Python." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
"$CXX" -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror \
    "$ROOT_DIR/native/rms.cpp" \
    -o "$OUTPUT_DIR/libradio_rms.so"
echo "Módulo RMS compilado: $OUTPUT_DIR/libradio_rms.so"
