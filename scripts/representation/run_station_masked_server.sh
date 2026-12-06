#!/usr/bin/env bash
# Compact StationModel benchmark (same 6-outcome y:* targets, MLP-matched regularization,
# and equal fine-tuning lr across pretrained vs. non-pretrained):
#   - compact_nopre  : post-train only (direct test of compact StationModel vs. MLP)
#   - compact_masked : urban masked spatial-structure pre-train + post-train
#
# Run from project root on the GPU server:
#   bash scripts/representation/run_station_masked_server.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
CELLS=data/active/cell_inputs
PRE=data/active/pretrain_inputs
M=outputs/representation/station_compact
C=outputs/representation/cell_model

train() {  # name, extra args
  local name=$1; shift
  [ -f "$M/$name/oof.parquet" ] && return 0
  rm -rf "$M/$name"
  "$PYTHON" -u scripts/representation/train_station_model.py --cells "$CELLS" \
    --compact --target-mode mean3 --ensemble 5 --inputs alphaearth streetview \
    --out "$M/$name" "$@"
}

train compact_nopre
train compact_masked --pretrain "$PRE" --pretrain-mode masked --pretrain-urban-only

EXTERNAL=() EMBEDDING=()
for v in compact_nopre compact_masked; do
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
  --out outputs/representation/cell_eval/station_compact
echo "done: outputs/representation/cell_eval/station_compact/summary.csv"
