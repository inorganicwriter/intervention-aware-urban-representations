#!/usr/bin/env bash
# Spatial StationModel benchmark:
#   - MLP cell encoder (256->256->64) + gated 1-layer 3x3 cross-cell Spatial Transformer
#   - same 6-outcome y:* targets, MLP-matched regularization, ensemble=5
#   - compares spatial_base (Huber only) vs. spatial_metric (+ cross-station response alignment loss)
#
# Run from project root on the GPU server:
#   bash scripts/representation/run_station_spatial_server.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
CELLS=data/active/cell_inputs
M=outputs/representation/station_spatial
C=outputs/representation/cell_model

train() {  # name, extra args
  local name=$1; shift
  [ -f "$M/$name/oof.parquet" ] && return 0
  rm -rf "$M/$name"
  "$PYTHON" -u scripts/representation/train_station_model.py --cells "$CELLS" \
    --spatial --target-mode mean3 --ensemble 5 --inputs alphaearth streetview \
    --out "$M/$name" "$@"
}

train spatial_base   --metric-weight 0.0
train spatial_metric --metric-weight 0.2

EXTERNAL=() EMBEDDING=()
for v in spatial_base spatial_metric; do
  EXTERNAL+=("station[$v]=$M/$v/oof.parquet")
  EMBEDDING+=("z_station[$v]=$M/$v/embeddings.parquet")
done
for v in state_ae state_ae_sv; do
  for d in "$C/${v}_e"*; do
    if [ -f "$d/oof.parquet" ]; then
      EXTERNAL+=("mlp[$v]=$d/oof.parquet")
      EMBEDDING+=("z_mlp[$v]=$d/embeddings.parquet")
      break
    fi
  done
done

"$PYTHON" -u scripts/representation/run_cell_eval.py --cells "$CELLS" \
  --baselines train_mean "lightgbm[state+treatment+alphaearth]" "lightgbm[state+treatment+alphaearth+streetview]" \
  --external "${EXTERNAL[@]}" --embedding "${EMBEDDING[@]}" \
  --out outputs/representation/cell_eval/station_spatial
echo "done: outputs/representation/cell_eval/station_spatial/summary.csv"
