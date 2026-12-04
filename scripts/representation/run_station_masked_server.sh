#!/usr/bin/env bash
# Fair apples-to-apples StationModel masked-pretraining benchmark:
#   - match-only targets + ensemble=5 (same supervision and ensemble size as mlp[state_ae_sv])
#   - compares no pretraining vs. in-distribution urban masked spatial-structure pretraining
#     (activity_log@-2 > 0 controls + training-fold t-2 states, NO future natural-change target)
#
# Run from project root on the GPU server:
#   bash scripts/representation/run_station_masked_server.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
CELLS=data/active/cell_inputs
PRE=data/active/pretrain_inputs
M=outputs/representation/station_masked
C=outputs/representation/cell_model

train() {  # name, extra args
  local name=$1; shift
  [ -f "$M/$name/oof.parquet" ] && return 0
  rm -rf "$M/$name"
  "$PYTHON" -u scripts/representation/train_station_model.py --cells "$CELLS" \
    --estimators match --ensemble 5 --inputs alphaearth streetview --out "$M/$name" "$@"
}

train match_nopre_e5         --fake-weight 0
train match_masked_e5        --fake-weight 0   --pretrain "$PRE" --pretrain-mode masked --pretrain-urban-only
train match_masked_debias_e5 --fake-weight 1.0 --pretrain "$PRE" --pretrain-mode masked --pretrain-urban-only

EXTERNAL=() EMBEDDING=()
for v in match_nopre_e5 match_masked_e5 match_masked_debias_e5; do
  EXTERNAL+=("station[$v]=$M/$v/oof.parquet" "station_tau[$v]=$M/$v/oof_tau.parquet")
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
  --out outputs/representation/cell_eval/station_masked
echo "done: outputs/representation/cell_eval/station_masked/summary.csv"
