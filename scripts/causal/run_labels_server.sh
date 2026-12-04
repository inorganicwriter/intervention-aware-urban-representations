#!/usr/bin/env bash
# Full 44-city causal labels: per-city labels in parallel, then gates and the release.
#
# Run from the unpacked bundle (see scripts/causal/package_label_inputs.py):
#   bash scripts/causal/run_labels_server.sh [run_dir] [workers]
# Defaults: run_dir=outputs/causal/labels_full, workers=6 (cities share one GPU).
# Resumable: a city whose labels file exists is skipped; rerun after a failure.
# Progress: ls <run_dir>/labels_*.parquet | wc -l  (44 when done); logs in <run_dir>/logs.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:-outputs/causal/labels_full}
WORKERS=${2:-6}
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8 RUN PYTHON
mkdir -p "$RUN/logs"
rm -f "$RUN/failed.txt"
"$PYTHON" scripts/causal/run_causal.py spec > "$RUN/spec.json"

"$PYTHON" -c "from urban_intervention.config.project import ACTIVE_CITIES; print('\n'.join(ACTIVE_CITIES))" |
  xargs -P "$WORKERS" -I{} sh -c '
    "$PYTHON" -u scripts/causal/run_causal.py labels --poi-counts-dir data/staging/poi \
      --run-dir "$RUN" --cities {} --estimators match gsc mc --anticipation all \
      > "$RUN/logs/{}.log" 2>&1 || echo {} >> "$RUN/failed.txt"'

if [ -s "$RUN/failed.txt" ]; then
  echo "Failed cities (see $RUN/logs):"; cat "$RUN/failed.txt"; exit 1
fi
"$PYTHON" scripts/causal/run_causal.py gates --run-dir "$RUN" > "$RUN/gates.txt"
"$PYTHON" scripts/causal/run_causal.py release --run-dir "$RUN" --release-dir "$RUN/release"
echo "done: $RUN/release"
