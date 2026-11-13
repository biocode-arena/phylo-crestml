#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

g++ -O3 -march=native -fopenmp -funroll-loops -fno-math-errno -std=c++20 \
    src/main.cpp -o crestml
