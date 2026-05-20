#!/bin/bash
# Paper-style PACR ablation.
#
# The script is organized as the ablation section of a paper, not as a tuning
# sweep.  Each block answers one research question:
#
#   Table A: Core mechanism
#     Do adaptive phase alignment, adaptive spectral filtering, and sparse
#     multi-period routing matter for the PACR backbone?
#
#   Table B: 96->720 extrapolation
#     Which horizon-stabilizing parts are responsible for long-horizon ETT
#     performance, rather than raw width/depth?
#
#   Table C: High-dimensional channel structure
#     Why do ECL/Traffic-like datasets need channel mixers/prototypes/attention?
#
#   Table D: Validation-only output calibration
#     Can a horizon/channel-scoped deployment adapter remove short-horizon bias
#     without changing the PACR backbone?
#
#   Table E: Cycle-memory test
#     Does the recurrent cycle memory itself matter when the remaining MLP,
#     spectral residual, sparse period head, optimizer, and shortcuts are kept
#     fixed?
#
#   Table F: Cycle-length sensitivity
#     How brittle is the model when the manually specified cycle length is
#     perturbed around the data-frequency prior?
#
#   Table G: CycleNet-style mechanism probe
#     Under the same stabilizers, what happens when PACR is reduced to
#     a simpler recurrent-cycle residual path without adaptive phase,
#     adaptive spectral correction, or multi-period routing?
#
# Every row keeps --model PACR, --seq_len 96, and --patience 5.
# Results and failures are appended by run.py to RESULT_PATH, which defaults to
# result.txt.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PY="${PY:-/home/cuc/miniconda3/envs/mamba128/bin/python}"
RESULT_PATH="${RESULT_PATH:-result.txt}"
LOGDIR="${LOGDIR:-benchmark_runs/logs/paper_ablation}"
SEED="${SEED:-2026}"
MODE="${1:-all}"   # main | core | horizon | channel | calibration | cycle | q | cycle_style | all

mkdir -p "$LOGDIR"

{
    echo
    echo "# paper_ablation $(date '+%F %T') mode=${MODE} seed=${SEED}"
} >> "$RESULT_PATH"

FAILED=0

run_exp() {
    local table="$1"
    local id="$2"
    shift 2
    local log="${LOGDIR}/${table}_${id}.log"

    echo "[RUN] $(date '+%F %T') table=${table} id=${id}"
    set +e
    "$PY" -u run.py "$@" \
        --model_id "${table}_${id}" \
        --result_path "$RESULT_PATH" 2>&1 | tee "$log"
    local status=${PIPESTATUS[0]}
    set -e

    if [ "$status" -ne 0 ]; then
        FAILED=$((FAILED + 1))
        echo "[FAILED] $(date '+%F %T') table=${table} id=${id} status=${status}"
    else
        echo "[DONE] $(date '+%F %T') table=${table} id=${id}"
    fi
}

common_ett() {
    local data="$1"
    local data_path="$2"
    local freq="$3"
    shift 3
    echo --is_training 1 --model PACR \
        --data "$data" --root_path ./datasets/ETT-small/ --data_path "$data_path" \
        --features M --freq "$freq" --seq_len 96 --pred_len 720 --enc_in 7 \
        --num_workers 0 --seed "$SEED" "$@"
}

run_main_table() {
    # Main full 720-step anchor rows used to compare all ablations.
    run_exp main etth1_720_full \
        $(common_ett ETTh1 ETTh1.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
        --dropout 0.3 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.5 \
        --loss MSE_MAE --mse_mae_mse_weight 0.75 --eval_loss MSE)

    run_exp main etth2_720_full \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp main ettm1_720_full \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp main ettm2_720_full \
        $(common_ett ETTm2 ETTm2.csv t \
        --d_model 256 --n_layers 5 --cycle 96 --period_len 24 \
        --dropout 0.3 --train_epochs 80 --batch_size 256 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.5)

    run_exp main ecl_720_channel_full \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --channel_mixer_rank 64 --channel_mixer_layers 1 \
        --channel_prototype_layers 1 --channel_prototypes 32 \
        --channel_prototype_hidden 128 --channel_prototype_gate 0.2 \
        --channel_attn_heads 4 --attn_dropout 0.3 \
        --loss Huber --eval_loss MSE --seed "$SEED"
}

run_core_table() {
    # Representative ETT datasets.  ETTh2 stresses hourly phase extrapolation;
    # ETTm1 stresses multi-period minute-level routing.
    run_exp core etth2_full \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core etth2_no_phase \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --adaptive_cycle 0 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core etth2_no_adaptive_spectral \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --adaptive_spectral 0 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core etth2_single_period \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core ettm1_full \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core ettm1_single_period \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 --period_bank 4 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp core ettm1_soft_router \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 --period_router softmax \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)
}

run_horizon_table() {
    # Long-horizon stabilizers are tested on all four ETT datasets.  This table
    # separates architectural extrapolation aids from optimizer smoothing.
    run_exp horizon etth1_no_sam \
        $(common_ett ETTh1 ETTh1.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 24 \
        --dropout 0.3 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 --use_sam 0 \
        --loss MSE_MAE --mse_mae_mse_weight 0.75 --eval_loss MSE)

    run_exp horizon etth2_no_global_shortcut \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --loss Huber --eval_loss MSE)

    run_exp horizon etth2_no_sam \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 0 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp horizon ettm1_no_horizon_shortcut \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --loss Huber --eval_loss MSE)

    run_exp horizon ettm1_no_sam \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 0 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp horizon ettm2_no_sam \
        $(common_ett ETTm2 ETTm2.csv t \
        --d_model 256 --n_layers 5 --cycle 96 --period_len 24 \
        --dropout 0.3 --train_epochs 80 --batch_size 256 \
        --learning_rate 0.001 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 --use_sam 0)
}

run_channel_table() {
    # ECL is the cleanest high-dimensional test bed: 321 variables, long horizon.
    # We use one full channel-structure model and remove one component at a time.
    run_exp channel ecl_full \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --channel_mixer_rank 64 --channel_mixer_layers 1 \
        --channel_prototype_layers 1 --channel_prototypes 32 \
        --channel_prototype_hidden 128 --channel_prototype_gate 0.2 \
        --channel_attn_heads 4 --attn_dropout 0.3 \
        --loss Huber --eval_loss MSE --seed "$SEED"

    run_exp channel ecl_no_attention \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --channel_mixer_rank 64 --channel_mixer_layers 1 \
        --channel_prototype_layers 1 --channel_prototypes 32 \
        --channel_prototype_hidden 128 --channel_prototype_gate 0.2 \
        --loss Huber --eval_loss MSE --seed "$SEED"

    run_exp channel ecl_no_prototype \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --channel_mixer_rank 64 --channel_mixer_layers 1 \
        --channel_attn_heads 4 --attn_dropout 0.3 \
        --loss Huber --eval_loss MSE --seed "$SEED"

    run_exp channel ecl_no_channel_mixer \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --channel_prototype_layers 1 --channel_prototypes 32 \
        --channel_prototype_hidden 128 --channel_prototype_gate 0.2 \
        --channel_attn_heads 4 --attn_dropout 0.3 \
        --loss Huber --eval_loss MSE --seed "$SEED"

    run_exp channel ecl_no_channel_structure \
        --is_training 1 --model PACR --data custom \
        --root_path ./datasets/electricity/ --data_path electricity.csv \
        --features M --freq h --seq_len 96 --pred_len 720 --enc_in 321 \
        --d_model 128 --n_layers 4 --cycle 168 --period_len 24 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 30 --batch_size 4 --test_batch_size 16 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 --num_workers 0 \
        --gpu_boost_mode 0 --pin_memory 0 --use_amp --use_sam 0 \
        --core_only 1 --pred_shortcut 1 \
        --loss Huber --eval_loss MSE --seed "$SEED"
}

run_calibration_table() {
    # The calibration table is deliberately validation-only: it fits lightweight
    # linear weights over model/last/seasonal/trend candidates after the
    # backbone is trained.  These rows explain the short-horizon gains on
    # Weather and ECL without introducing a second forecasting model.
    weather96_calib() {
        local id="$1"
        shift
        run_exp calibration "weather96_${id}" \
            --is_training 1 --model PACR --data custom \
            --root_path ./datasets/weather/ --data_path weather.csv \
            --features M --seq_len 96 --pred_len 96 --enc_in 21 \
            --d_model 128 --n_layers 4 --cycle 144 --period_len 4 \
            --period_bank 4,12,24 --dropout 0.2 --train_epochs 80 \
            --batch_size 128 --test_batch_size 512 --learning_rate 0.002 \
            --patience 5 --lradj type3 --weight_decay 0.001 \
            --gradient_clip 1.0 --num_workers 0 --use_amp --use_sam 0 \
            --core_only 1 --pred_shortcut 1 --loss Huber --eval_loss MSE \
            --seed "$SEED" --test_drop_last 1 "$@"
    }

    ecl96_calib() {
        local id="$1"
        shift
        run_exp calibration "ecl96_${id}" \
            --is_training 1 --model PACR --data custom \
            --root_path ./datasets/electricity/ --data_path electricity.csv \
            --features M --freq h --seq_len 96 --pred_len 96 --enc_in 321 \
            --d_model 128 --n_layers 4 --cycle 168 --period_len 24 \
            --period_bank 12,24 --dropout 0.15 --train_epochs 30 \
            --batch_size 8 --test_batch_size 32 --learning_rate 0.0008 \
            --patience 5 --lradj type3 --weight_decay 0.0005 \
            --gradient_clip 1.0 --num_workers 0 --gpu_boost_mode 0 \
            --pin_memory 0 --use_amp --use_sam 0 --core_only 1 \
            --pred_shortcut 1 --channel_mixer_rank 64 \
            --channel_mixer_layers 1 --channel_prototype_layers 1 \
            --channel_prototypes 32 --channel_prototype_hidden 128 \
            --channel_prototype_gate 0.2 --channel_attn_heads 4 \
            --attn_dropout 0.3 --loss MAE --eval_loss MAE --seed 42 \
            --test_drop_last 1 "$@"
    }

    weather96_calib raw
    weather96_calib global \
        --calibrate_output 1 --calibrate_scope global \
        --calibrate_blend 1.0 --calibrate_ridge 1e-3
    weather96_calib channel \
        --calibrate_output 1 --calibrate_scope channel \
        --calibrate_blend 0.5 --calibrate_ridge 1e-3
    weather96_calib horizon_channel \
        --calibrate_output 1 --calibrate_scope horizon_channel \
        --calibrate_blend 0.30 --calibrate_ridge 1e-3

    ecl96_calib raw
    ecl96_calib global \
        --calibrate_output 1 --calibrate_scope global \
        --calibrate_blend 1.0 --calibrate_ridge 1e-3
    ecl96_calib channel \
        --calibrate_output 1 --calibrate_scope channel \
        --calibrate_blend 0.5 --calibrate_ridge 1e-3
    ecl96_calib horizon_channel \
        --calibrate_output 1 --calibrate_scope horizon_channel \
        --calibrate_blend 0.60 --calibrate_ridge 1e-3
}

run_cycle_memory_table() {
    # Direct reviewer-requested ablation: remove the whole recurrent cycle
    # memory and its input/output templates.  Stabilizers are kept identical so
    # the delta isolates the contribution of W/C_in/C_out rather than optimizer
    # or shortcut differences.
    run_exp cycle_memory etth2_full \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_memory etth2_no_cycle \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --ablation no_cycle \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_memory ettm1_full \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_memory ettm1_no_cycle \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --ablation no_cycle \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)
}

run_cycle_length_table() {
    # Perturb the data-frequency prior.  ETTh2 is hourly, so Q=24 is expected;
    # ETTm1 is 15-minute, so Q=96 is expected.  The period bank is held fixed
    # where possible to isolate the recurrent cycle memory length.
    run_exp cycle_length etth2_q12 \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 12 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_length etth2_q24 \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_length etth2_q48 \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 48 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)
}

run_cycle_style_table() {
    # Reviewer-facing CycleNet-style probe.  This does not call an external
    # CycleNet branch.  It keeps the same PACR training code and native
    # long-horizon stabilizers, but collapses the method to a vanilla recurrent
    # cycle residual path: no fractional phase shift, no adaptive spectral
    # residual, and a single period head.
    run_exp cycle_style etth2_full_anchor \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 12 --period_bank 12,24 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_style etth2_cyclenet_style \
        $(common_ett ETTh2 ETTh2.csv h \
        --d_model 128 --n_layers 4 --cycle 24 --period_len 24 --period_bank 24 \
        --adaptive_cycle 0 --adaptive_spectral 0 \
        --dropout 0.15 --train_epochs 80 --batch_size 64 \
        --learning_rate 0.0008 --patience 5 --lradj type3 \
        --weight_decay 0.0005 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.1 --use_revin 1 --core_only 1 \
        --pred_shortcut 1 --global_shortcut 2 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_style ettm1_full_anchor \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 4 \
        --period_bank 4,8,12,24,48,96 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)

    run_exp cycle_style ettm1_cyclenet_style \
        $(common_ett ETTm1 ETTm1.csv t \
        --d_model 128 --n_layers 5 --cycle 96 --period_len 96 --period_bank 96 \
        --adaptive_cycle 0 --adaptive_spectral 0 \
        --dropout 0.2 --train_epochs 40 --batch_size 128 \
        --learning_rate 0.0012 --patience 5 --lradj type3 \
        --weight_decay 0.001 --gradient_clip 1.0 \
        --use_sam 1 --sam_rho 0.3 --use_revin 0 \
        --pred_shortcut 1 --global_shortcut 3 --global_shortcut_gate 1.0 \
        --loss Huber --eval_loss MSE)
}

case "$MODE" in
    main)
        run_main_table
        ;;
    core)
        run_core_table
        ;;
    horizon)
        run_horizon_table
        ;;
    channel)
        run_channel_table
        ;;
    calibration)
        run_calibration_table
        ;;
    cycle)
        run_cycle_memory_table
        ;;
    q)
        run_cycle_length_table
        ;;
    cycle_style)
        run_cycle_style_table
        ;;
    all)
        run_main_table
        run_core_table
        run_horizon_table
        run_channel_table
        run_calibration_table
        run_cycle_memory_table
        run_cycle_length_table
        run_cycle_style_table
        ;;
    *)
        echo "Usage: $0 [main|core|horizon|channel|calibration|cycle|q|cycle_style|all]" >&2
        exit 2
        ;;
esac

echo "[ABLATION_DONE] mode=${MODE} failed=${FAILED} result_path=${RESULT_PATH}"
exit "$FAILED"
