#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
PYTHON="${PYTHON:-python}"
dataset="${1:-ETTh1}"
if [ "$#" -gt 0 ]; then shift; fi
data=custom; file="${dataset}.csv"; channels=7; freq=h; horizons="96 192 336 720"
case "$dataset" in
  ETTh1|ETTh2) data="$dataset" ;;
  ETTm1|ETTm2) data="$dataset"; freq=t ;;
  ECL|electricity) file=electricity.csv; channels=321 ;;
  Traffic|traffic) file=traffic.csv; channels=862 ;;
  Weather|weather) file=weather.csv; channels=21; freq=t ;;
  Exchange|exchange_rate) file=exchange_rate.csv; channels=8; freq=d ;;
  PEMS03) data=PEMS; file=PEMS03.npz; channels=358; horizons="12 24 48" ;;
  PEMS04) data=PEMS; file=PEMS04.npz; channels=307; horizons="12 24 48" ;;
  PEMS07) data=PEMS; file=PEMS07.npz; channels=883; horizons="12 24 48" ;;
  PEMS08) data=PEMS; file=PEMS08.npz; channels=170; horizons="12 24 48" ;;
  Solar) data=Solar; file=solar_AL.txt; channels=137 ;;
  custom) ;;
  *) printf 'Unknown dataset %s. Use custom with DATA_FILE and ENC_IN.\n' "$dataset" >&2; exit 2 ;;
esac
channels="${ENC_IN:-$channels}"
if [ "${FEATURES:-M}" = S ]; then channels=1; fi
loss=MSE
if [ "$data" = m4 ]; then loss=SMAPE; fi
for horizon in ${PRED_LENS:-$horizons}; do
  "$PYTHON" run.py \
    --model SCPaT --model_id "SCPaT_${dataset}" \
    --data "$data" --root_path "${DATASET_ROOT:-./dataset/$dataset}" --data_path "${DATA_FILE:-$file}" \
    --features "${FEATURES:-M}" --target "${TARGET:-OT}" --freq "$freq" \
    --seq_len "${SEQ_LEN:-96}" --label_len "${LABEL_LEN:-48}" --pred_len "$horizon" \
    --enc_in "$channels" --dec_in "$channels" --c_out "$channels" \
    --d_model "${D_MODEL:-256}" --d_ff "${D_FF:-256}" --n_heads "${N_HEADS:-4}" --e_layers "${E_LAYERS:-2}" \
    --patch_len "${PATCH_LEN:-8}" --dropout "${DROPOUT:-0.1}" \
    --learning_rate "${LEARNING_RATE:-0.0001}" --batch_size "${BATCH_SIZE:-32}" \
    --train_epochs "${TRAIN_EPOCHS:-10}" --patience "${PATIENCE:-3}" --itr "${ITR:-1}" --seed "${SEED:-2021}" \
    --use_gpu "${USE_GPU:-true}" --num_workers "${NUM_WORKERS:-0}" --loss "${LOSS:-$loss}" \
    "$@"
done
