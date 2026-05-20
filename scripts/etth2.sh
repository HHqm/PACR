#!/bin/bash
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_PATH="${RESULT_PATH:-result.txt}"
set +e

python -u run.py \
    --is_training 1 --model_id ETTh2_96 --model PACR \
    --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv \
    --features M --freq h --seq_len 96 --pred_len 96 --enc_in 7 \
    --d_model 128 --n_layers 5 --cycle 24 --period_len 12 --period_bank 12,24 \
    --dropout 0.3 --train_epochs 50 --batch_size 64 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 0 --use_revin 1 --core_only 1 --seed 2024 \
    --test_drop_last 1 --calibrate_output 1 \
    --result_path "$RESULT_PATH"

python -u run.py \
    --is_training 1 --model_id ETTh2_192 --model PACR \
    --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv \
    --features M --freq h --seq_len 96 --pred_len 192 --enc_in 7 \
    --d_model 128 --n_layers 5 --cycle 24 --period_len 12 --period_bank 12,24 \
    --dropout 0.3 --train_epochs 50 --batch_size 64 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 0 --use_revin 1 --core_only 1 --seed 2024 \
    --test_drop_last 1 \
    --result_path "$RESULT_PATH"

python -u run.py \
    --is_training 1 --model_id ETTh2_336 --model PACR \
    --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv \
    --features M --freq h --seq_len 96 --pred_len 336 --enc_in 7 \
    --d_model 128 --n_layers 5 --cycle 24 --period_len 12 --period_bank 12,24 \
    --dropout 0.3 --train_epochs 50 --batch_size 64 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 0 --use_revin 1 \
    --pred_shortcut 1 --loss Huber --core_only 1 --seed 2024 \
    --test_drop_last 1 \
    --result_path "$RESULT_PATH"
python -u run.py \
    --is_training 1 --model_id ETTh2_720 --model PACR \
    --data ETTh2 --root_path ./datasets/ETT-small/ --data_path ETTh2.csv \
    --features M --freq h --seq_len 96 --pred_len 720 --enc_in 7 \
    --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
    --dropout 0.15 --train_epochs 80 --batch_size 64 --test_batch_size 256 \
    --learning_rate 0.0008 --patience 5 --lradj type3 \
    --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 --pred_shortcut 1 \
    --global_shortcut 2 --global_shortcut_gate 1.0 \
    --loss Huber --eval_loss MSE --seed 2026 --test_drop_last 1 \
    --result_path "$RESULT_PATH"
