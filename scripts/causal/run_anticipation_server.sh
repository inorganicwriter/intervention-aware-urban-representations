#!/usr/bin/env bash
# Robustness labels for anticipation A=0 and A=2 (main specification: A=1).
#
# Run from the project root on the server:
#   bash scripts/causal/run_anticipation_server.sh [workers] [estimators...]
# Defaults: workers=6, estimators=match. Add "gsc mc" to also run the synthetic estimators.
#
# Each A gets its own run directory, gates and release:
#   outputs/causal/labels_a0/{labels_*,features_*,gates.csv,release/}
#   outputs/causal/labels_a2/...
# Windows (relative to the opening year; year 0 is never labelled):
#   A=0: placebo -3, matching -2,-1, post 1..5           (no anticipation year)
#   A=1: placebo -4, matching -3,-2, anticipation -1      (main)
#   A=2: placebo -5, matching -4,-3, anticipation -2,-1   (openings need data from year-4,
#        so 2015 openings drop out)
# Pseudo-treated units are drawn with the same per-city seed as the main run.
# Resumable: finished cities are skipped; rerun after a failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
WORKERS=${1:-6}
shift || true
ESTIMATORS=${*:-match}
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8 PYTHON ESTIMATORS

for A in 0 2; do
  RUN=outputs/causal/labels_a$A
  mkdir -p "$RUN/logs"
  rm -f "$RUN/failed.txt"
  "$PYTHON" scripts/causal/run_causal.py spec > "$RUN/spec.json"
  export RUN A
  "$PYTHON" -c "from urban_intervention.config.project import ACTIVE_CITIES; print('\n'.join(ACTIVE_CITIES))" |
    xargs -P "$WORKERS" -I{} sh -c '
      "$PYTHON" -u scripts/causal/run_causal.py labels --poi-counts-dir data/staging/poi \
        --run-dir "$RUN" --cities {} --estimators $ESTIMATORS --anticipation "$A" \
        > "$RUN/logs/{}.log" 2>&1 || echo {} >> "$RUN/failed.txt"'
  if [ -s "$RUN/failed.txt" ]; then
    echo "A=$A failed cities (see $RUN/logs/):"; cat "$RUN/failed.txt"; exit 1
  fi
  "$PYTHON" scripts/causal/run_causal.py gates --run-dir "$RUN" > "$RUN/gates.txt"
  rm -rf "$RUN/release"
  "$PYTHON" scripts/causal/run_causal.py release --run-dir "$RUN" --release-dir "$RUN/release"
  echo "A=$A done: $RUN/release"
done
