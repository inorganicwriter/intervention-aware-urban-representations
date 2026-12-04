#!/usr/bin/env bash
# Recompute only the GSC labels in an existing full run, then redo gates and the release.
#
# Run from the project root that holds the run (after updating the code):
#   bash scripts/causal/rerun_gsc_server.sh [run_dir] [workers]
# Defaults: run_dir=outputs/causal/labels_full, workers=6.
# Matching and MC rows are kept as they are; each city's GSC rows are replaced in place.
# Resumable: finished cities leave <run_dir>/replaced/<city>.gsc.done; rerun after a failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:-outputs/causal/labels_full}
WORKERS=${2:-6}
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8 RUN PYTHON
mkdir -p "$RUN/logs"
rm -f "$RUN/failed_gsc.txt"
"$PYTHON" scripts/causal/run_causal.py spec > "$RUN/spec.json"

"$PYTHON" -c "from urban_intervention.config.project import ACTIVE_CITIES; print('\n'.join(ACTIVE_CITIES))" |
  xargs -P "$WORKERS" -I{} sh -c '
    "$PYTHON" -u scripts/causal/run_causal.py labels --poi-counts-dir data/staging/poi \
      --run-dir "$RUN" --cities {} --estimators gsc --replace \
      > "$RUN/logs/{}_gsc.log" 2>&1 || echo {} >> "$RUN/failed_gsc.txt"'

if [ -s "$RUN/failed_gsc.txt" ]; then
  echo "Failed cities (see $RUN/logs/*_gsc.log):"; cat "$RUN/failed_gsc.txt"; exit 1
fi
"$PYTHON" scripts/causal/run_causal.py gates --run-dir "$RUN" > "$RUN/gates.txt"
rm -rf "$RUN/release"
"$PYTHON" scripts/causal/run_causal.py release --run-dir "$RUN" --release-dir "$RUN/release"
echo "done: $RUN/release"
