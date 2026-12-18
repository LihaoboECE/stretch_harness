#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../stretch_benchmark/env.sh"
# Load simulation libraries in the same order as a real episode.
exec "$SIM_PYTHON" -c 'import stretch_benchmark.episode, unittest; unittest.main(module=None)' discover -s tests "$@"
