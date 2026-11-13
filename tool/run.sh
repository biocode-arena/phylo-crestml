#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <msa.fasta> <out.nwk> <threads>" >&2
    exit 1
fi

MSA="$1"
OUT="$2"
THREADS="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$SCRIPT_DIR/crestml" ]; then
    "$SCRIPT_DIR/build.sh" >&2
fi

export OMP_NUM_THREADS="$THREADS"

exec "$SCRIPT_DIR/crestml" "$MSA" "$OUT" "$THREADS"
