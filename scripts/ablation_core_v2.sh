#!/bin/bash
# PACR core-v2 ablation.
# Focuses on publishable contributions: phase-adaptive cycle, adaptive complex
# spectral filter, and multi-period sparse routing.
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_PATH="${RESULT_PATH:-result.txt}"

run_etth1() {
    local variant="$1"
    local pred_len="$2"
    local extra="$3"
    python -u run.py --is_training 1 \
        --model_id "abv2_etth1_${variant}_${pred_len}" \
        --model PACR --data ETTh1 \
        --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
        --features M --freq h --seq_len 96 --pred_len "${pred_len}" --enc_in 7 \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 24 --period_bank 12,24 \
        --dropout 0.3 --train_epochs 30 --batch_size 32 --test_batch_size 64 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 --num_workers 0 \
        --use_sam 0 --core_only 1 --pred_shortcut 1 \
        --result_path "$RESULT_PATH" ${extra}
}

run_weather() {
    local variant="$1"
    local pred_len="$2"
    local extra="$3"
    python -u run.py --is_training 1 \
        --model_id "abv2_weather_${variant}_${pred_len}" \
        --model PACR --data custom \
        --root_path ./datasets/weather/ --data_path weather.csv \
        --features M --seq_len 96 --pred_len "${pred_len}" --enc_in 21 \
        --d_model 128 --n_layers 4 --cycle 144 --period_len 4 --period_bank 4,12,24 \
        --dropout 0.2 --train_epochs 30 --batch_size 128 --test_batch_size 512 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 --num_workers 0 --use_amp \
        --use_sam 0 --core_only 1 --pred_shortcut 1 --global_shortcut 2 \
        --alpha 0.2 --loss Huber --eval_loss MSE \
        --result_path "$RESULT_PATH" ${extra}
}

for pred_len in 96 720; do
    run_etth1 full "${pred_len}" ""
    run_etth1 no_phase "${pred_len}" "--adaptive_cycle 0"
    run_etth1 no_adaptive_spectral "${pred_len}" "--adaptive_spectral 0"
    run_etth1 soft_router "${pred_len}" "--period_router softmax"
    run_etth1 single_period "${pred_len}" "--period_bank 24"
done

for pred_len in 96 720; do
    run_weather full "${pred_len}" ""
    run_weather no_phase "${pred_len}" "--adaptive_cycle 0"
    run_weather no_adaptive_spectral "${pred_len}" "--adaptive_spectral 0"
    run_weather soft_router "${pred_len}" "--period_router softmax"
    run_weather single_period "${pred_len}" "--period_bank 4"
done
