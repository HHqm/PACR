#!/usr/bin/env python
import argparse
import os
import shlex
import sys
from types import SimpleNamespace

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider
from models import PACR
from utils.tools import append_result_record


def _base_args(test_drop_last=0, test_batch_size=256):
    return dict(
        data='ETTm1',
        root_path='./datasets/ETT-small/',
        data_path='ETTm1.csv',
        features='M',
        target='OT',
        freq='t',
        seq_len=96,
        label_len=0,
        pred_len=720,
        enc_in=7,
        cycle=96,
        embed='timeF',
        batch_size=256,
        test_batch_size=test_batch_size,
        num_workers=0,
        pin_memory=0,
        persistent_workers=0,
        prefetch_factor=2,
        test_drop_last=test_drop_last,
        use_gpu=torch.cuda.is_available(),
        gpu=0,
        use_multi_gpu=False,
        devices='0',
        model='PACR',
        ablation='none',
        use_amp=False,
        alpha=0.3,
        n_scales=2,
        use_channel_attn=1,
        cut_freq=0,
        patch_len=16,
        stride=8,
        padding_patch='end',
        ma_type='ema',
        beta=0.3,
        n_heads=4,
        d_state=64,
        headdim=32,
        d_token=32,
        alt_period_len=0,
        period_router='sparsemax',
        period_router_temp=2.0,
        period_router_top_k=0,
        context_len=0,
        long_patch_branch=0,
        long_patch_hidden=0,
        long_patch_gate=0.1,
        long_period_bank='',
        bandwidth=3,
        d_mark=5,
        head_hidden=0,
        channel_mixer_rank=0,
        channel_mixer_layers=0,
        channel_prototype_layers=0,
        channel_prototypes=32,
        channel_prototype_hidden=128,
        channel_prototype_gate=0.1,
        output_channel_mixer_rank=0,
        output_channel_mixer_layers=0,
        output_channel_mixer_gate=0.1,
        revin_affine=0,
        channel_attn_heads=0,
        n_spectral_layers=1,
        adaptive_cycle=1,
        phase_shift_hidden=32,
        max_phase_shift=-1.0,
        dynamic_cycle_basis=0,
        dynamic_cycle_rank=8,
        dynamic_cycle_hidden=16,
        dynamic_cycle_gate=0.1,
        cycle_replay_branch=0,
        cycle_replay_gate=0.1,
        cycle_template_mod=0,
        cycle_template_hidden=16,
        cycle_template_scale_gate=0.1,
        cycle_template_bias_gate=0.05,
        temporal_phase_adapter=0,
        temporal_phase_rank=16,
        temporal_phase_hidden=128,
        temporal_phase_gate=0.1,
        temporal_phase_direct=1,
        temporal_residual_projector=0,
        temporal_residual_hidden=0,
        temporal_residual_depth=2,
        temporal_residual_gate=0.1,
        cycle_init_train=0,
        adaptive_spectral=1,
        cycle_spectral_rank=8,
        use_future_time_features=0,
        time_hidden=0,
        future_time_gate=0.1,
        tq_branch=0,
        xpatch_branch=0,
        core_only=0,
        attn_dropout=0.5,
        seasonal_drift_shortcut=0,
        seasonal_drift_period=0,
        seasonal_drift_gate=0.1,
    )


def _args(**kwargs):
    base = _base_args(kwargs.pop('test_drop_last', 0), kwargs.pop('test_batch_size', 256))
    base.update(kwargs)
    return SimpleNamespace(**base)


def _default_cfg(**kwargs):
    cfg = dict(
        d_model=128,
        n_layers=5,
        dropout=0.2,
        period_len=4,
        period_bank='4,8,12,24,48,96',
        use_revin=0,
        pred_shortcut=1,
        global_shortcut=3,
        global_shortcut_gate=1.0,
    )
    cfg.update(kwargs)
    return _args(**cfg)


MODEL_SPECS = {
    'norevin42': (
        'innov96_ettm1_norevin_gs3_huber_s42_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(),
    ),
    'main2026': (
        'main_ettm1_720_full_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(),
    ),
    'huber0': (
        'probe96_ettm1_720_huber_s0_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(),
    ),
    'd256_11': (
        'probe96_ettm1_720_d256_huber_s11_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(d_model=256),
    ),
    'wmae13': (
        'probe96_ettm1_720_wmae_s13_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(),
    ),
    'revin_dp20': (
        'innov96_ettm1_gs3_bank96_dp20_s42_ETTm1_ftM_sl96_pl720_cycle96',
        _default_cfg(use_revin=1),
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_path', default='result.txt')
    parser.add_argument('--test_drop_last', type=int, default=0)
    parser.add_argument('--test_batch_size', type=int, default=256)
    parser.add_argument('--checkpoints', default='./checkpoints/')
    args = parser.parse_args()

    if not os.path.isabs(args.result_path):
        args.result_path = os.path.join(PROJECT_ROOT, args.result_path)

    eval_args = _default_cfg(
        test_drop_last=args.test_drop_last,
        test_batch_size=args.test_batch_size,
    )
    _, loader = data_provider(eval_args, 'test')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    models = {}
    for name, (setting, model_args) in MODEL_SPECS.items():
        path = os.path.join(PROJECT_ROOT, args.checkpoints, setting, 'checkpoint.pth')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        model = PACR.Model(model_args).float().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models[name] = model

    sq_err_sum = 0.0
    abs_err_sum = 0.0
    total_count = 0
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            batch_cycle = batch_cycle.int().to(device)

            preds = [
                model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)[:, -720:, :]
                for model in models.values()
            ]
            pred = torch.stack(preds, dim=0).mean(dim=0)
            true = batch_y[:, -720:, :]
            diff = pred - true
            sq_err_sum += diff.square().sum().item()
            abs_err_sum += diff.abs().sum().item()
            total_count += diff.numel()

    mse = sq_err_sum / max(total_count, 1)
    mae = abs_err_sum / max(total_count, 1)
    metrics_line = f'mse:{mse:.3f}, mae:{mae:.3f}'
    print(metrics_line)

    cmd = 'python -u ' + ' '.join(shlex.quote(x) for x in ['scripts/eval_ettm1_720_ensemble.py'] + os.sys.argv[1:])
    append_result_record(
        setting='ensemble_ettm1_720_seq96_PACR_ETTm1_ftM_sl96_pl720_cycle96',
        pred_len=720,
        command=cmd,
        metrics_line=metrics_line,
        result_path=args.result_path,
    )


if __name__ == '__main__':
    main()
