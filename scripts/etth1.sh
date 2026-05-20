#!/bin/bash
# ETTh1
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_PATH="${RESULT_PATH:-result.txt}"

python -u run.py \
    --is_training 1 --model_id ETTh1_96 --model PACR \
    --data ETTh1 --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
    --features M --freq h --seq_len 96 --pred_len 96 --enc_in 7 \
    --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
    --dropout 0.3 --train_epochs 80 --batch_size 32 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.001 --gradient_clip 1.0 \
    --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 1 --sam_rho 0.5 --seed 1 --test_drop_last 1 \
    --result_path "$RESULT_PATH"

python -u run.py \
    --is_training 1 --model_id ETTh1_192 --model PACR \
    --data ETTh1 --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
    --features M --freq h --seq_len 96 --pred_len 192 --enc_in 7 \
    --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
    --dropout 0.3 --train_epochs 80 --batch_size 32 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.001 --gradient_clip 1.0 \
    --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 1 --sam_rho 0.5 \
    --head_hidden 256 --seed 2024 --test_drop_last 1 \
    --result_path "$RESULT_PATH"

python -u run.py \
    --is_training 1 --model_id ETTh1_336 --model PACR \
    --data ETTh1 --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
    --features M --freq h --seq_len 96 --pred_len 336 --enc_in 7 \
    --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
    --dropout 0.3 --train_epochs 80 --batch_size 32 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.001 --gradient_clip 1.0 \
    --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 1 --sam_rho 0.5 --seed 1 --test_drop_last 1 \
    --result_path "$RESULT_PATH"

python -u run.py \
    --is_training 1 --model_id ETTh1_720 --model PACR \
    --data ETTh1 --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
    --features M --freq h --seq_len 96 --pred_len 720 --enc_in 7 \
    --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
    --dropout 0.3 --train_epochs 80 --batch_size 64 --test_batch_size 256 \
    --learning_rate 0.001 --patience 5 --lradj type3 \
    --weight_decay 0.001 --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 --pin_memory 0 \
    --use_sam 1 --sam_rho 0.5 --loss MSE_MAE --mse_mae_mse_weight 0.75 \
    --eval_loss MSE --seed 2026 --test_drop_last 1 \
    --result_path "$RESULT_PATH"
