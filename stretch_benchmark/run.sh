#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ ${1:-} == panel ]]; then
    shift
    exec "$SIM_PYTHON" -m harness_sim.panel "$@"
fi
exec "$SIM_PYTHON" -m stretch_benchmark "$@"
