#!/bin/bash
set -u

# Cycle-Residual Reliability Gate probes.
# Every command keeps --model PACR, --seq_len 96, and --patience 5.
# Calibration is intentionally disabled; the gate is trained end-to-end.

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_PATH="${RESULT_PATH:-result.txt}"
LOG_DIR="${LOG_DIR:-logs/reliability_gate}"
mkdir -p "$LOG_DIR"

CASES=(
    "weather_192"
    "weather_336"
    "etth2_96"
    "etth2_192"
    "ecl_96"
    "traffic_192"
    "traffic_336"
    "traffic_720"
)

if [ -n "${CASES_ONLY:-}" ]; then
    FILTERED=()
    for case_name in "${CASES[@]}"; do
        for wanted in $CASES_ONLY; do
            if [ "$case_name" = "$wanted" ]; then
                FILTERED+=("$case_name")
                break
            fi
        done
    done
    CASES=("${FILTERED[@]}")
fi

run_cmd() {
    local case_name="$1"
    shift
    local log_path="${LOG_DIR}/${case_name}.log"
    echo "[$(date '+%F %T')] ${case_name}" | tee "$log_path"
    printf '%q ' "$@" | tee -a "$log_path"
    echo | tee -a "$log_path"
    set +e
    "$@" 2>&1 | tee -a "$log_path"
    local status=${PIPESTATUS[0]}
    set -u
    if [ "$status" -ne 0 ]; then
        {
            echo
            echo "${case_name}"
            echo "pred_len:unknown"
            echo "command:$(printf '%q ' "$@")"
            echo "status:failed"
            echo "log:$log_path"
        } >> "$RESULT_PATH"
    fi
}

for case_name in "${CASES[@]}"; do
    case "$case_name" in
        weather_192)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_weather_192_b4 --model PACR --data custom --root_path ./datasets/weather/ --data_path weather.csv --features M --seq_len 96 --pred_len 192 --enc_in 21 --d_model 256 --n_layers 4 --cycle 144 --period_len 4 --period_bank 4,12,24 --dropout 0.2 --train_epochs 60 --batch_size 128 --test_batch_size 512 --learning_rate 0.001 --patience 5 --lradj type3 --loss Huber --eval_loss MSE --weight_decay 0.001 --gradient_clip 1.0 --num_workers 0 --use_amp --use_sam 0 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --cycle_reliability_gate 1 --cycle_reliability_hidden 48 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2026 --test_drop_last 1 --result_path "$RESULT_PATH"
            ;;
        weather_336)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_weather_336_b4 --model PACR --data custom --root_path ./datasets/weather/ --data_path weather.csv --features M --seq_len 96 --pred_len 336 --enc_in 21 --d_model 256 --n_layers 4 --cycle 144 --period_len 4 --period_bank 4,12,24 --dropout 0.2 --train_epochs 60 --batch_size 128 --test_batch_size 512 --learning_rate 0.001 --patience 5 --lradj type3 --loss Huber --eval_loss MSE --weight_decay 0.001 --gradient_clip 1.0 --num_workers 0 --use_amp --use_sam 0 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --cycle_reliability_gate 1 --cycle_reliability_hidden 48 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2026 --test_drop_last 1 --result_path "$RESULT_PATH"
            ;;
        etth2_96)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_etth2_96_b4 --model PACR --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv --features M --freq h --seq_len 96 --pred_len 96 --enc_in 7 --d_model 128 --n_layers 5 --cycle 24 --period_len 12 --period_bank 12,24 --dropout 0.3 --train_epochs 50 --batch_size 64 --test_batch_size 256 --learning_rate 0.001 --patience 5 --lradj type3 --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_sam 0 --use_revin 1 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --cycle_reliability_gate 1 --cycle_reliability_hidden 32 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2024 --test_drop_last 1 --result_path "$RESULT_PATH"
            ;;
        etth2_192)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_etth2_192_b4 --model PACR --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv --features M --freq h --seq_len 96 --pred_len 192 --enc_in 7 --d_model 128 --n_layers 5 --cycle 24 --period_len 12 --period_bank 12,24 --dropout 0.3 --train_epochs 50 --batch_size 64 --test_batch_size 256 --learning_rate 0.001 --patience 5 --lradj type3 --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_sam 0 --use_revin 1 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --cycle_reliability_gate 1 --cycle_reliability_hidden 32 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2024 --test_drop_last 1 --result_path "$RESULT_PATH"
            ;;
        ecl_96)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_ecl_96_b4 --model PACR --data custom --root_path ./datasets/electricity/ --data_path electricity.csv --features M --freq h --seq_len 96 --pred_len 96 --enc_in 321 --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 --dropout 0.15 --train_epochs 30 --batch_size 8 --test_batch_size 32 --learning_rate 0.0008 --patience 5 --lradj type3 --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --channel_mixer_rank 64 --channel_mixer_layers 1 --channel_prototype_layers 1 --channel_prototypes 32 --channel_prototype_hidden 128 --channel_prototype_gate 0.2 --channel_attn_heads 4 --attn_dropout 0.3 --loss MAE --eval_loss MAE --cycle_reliability_gate 1 --cycle_reliability_hidden 48 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 42 --test_drop_last 1 --result_path "$RESULT_PATH"
            ;;
        traffic_192)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_traffic_192_b4 --model PACR --data custom --root_path ./datasets/traffic/ --data_path traffic.csv --features M --freq h --seq_len 96 --pred_len 192 --enc_in 862 --d_model 512 --n_layers 3 --cycle 168 --period_len 12 --dropout 0.0 --train_epochs 45 --batch_size 8 --test_batch_size 32 --learning_rate 0.001 --patience 5 --lradj type3 --weight_decay 0.0001 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 --use_revin 1 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --channel_attn_heads 8 --loss MSE_MAE --eval_loss MSE --cycle_reliability_gate 1 --cycle_reliability_hidden 64 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2024 --result_path "$RESULT_PATH"
            ;;
        traffic_336)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_traffic_336_b4 --model PACR --data custom --root_path ./datasets/traffic/ --data_path traffic.csv --features M --freq h --seq_len 96 --pred_len 336 --enc_in 862 --d_model 512 --n_layers 3 --cycle 168 --period_len 12 --dropout 0.0 --train_epochs 45 --batch_size 8 --test_batch_size 32 --learning_rate 0.001 --patience 5 --lradj type3 --weight_decay 0.0001 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 --use_revin 1 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --channel_attn_heads 8 --loss MSE_MAE --eval_loss MSE --cycle_reliability_gate 1 --cycle_reliability_hidden 64 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2024 --result_path "$RESULT_PATH"
            ;;
        traffic_720)
            run_cmd "$case_name" python -u run.py --is_training 1 --model_id gate_traffic_720_b4 --model PACR --data custom --root_path ./datasets/traffic/ --data_path traffic.csv --features M --freq h --seq_len 96 --label_len 48 --pred_len 720 --enc_in 862 --d_model 512 --n_layers 3 --cycle 168 --period_len 12 --period_bank 12,24 --dropout 0.1 --train_epochs 45 --batch_size 16 --test_batch_size 64 --learning_rate 0.0008 --patience 5 --lradj type3 --weight_decay 0.0001 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 --use_revin 1 --core_only 1 --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 --loss MSE_MAE --mse_mae_mse_weight 0.5 --eval_loss MSE --channel_prototype_layers 1 --channel_prototypes 64 --channel_prototype_hidden 192 --channel_prototype_gate 0.3 --temporal_residual_projector 1 --temporal_residual_hidden 512 --temporal_residual_depth 2 --temporal_residual_gate 0.3 --cycle_reliability_gate 1 --cycle_reliability_hidden 64 --cycle_reliability_buckets 4 --cycle_reliability_core_bias 4.0 --cycle_reliability_blend 0.0 --seed 2026 --result_path "$RESULT_PATH"
            ;;
    esac
done
