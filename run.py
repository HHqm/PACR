import argparse
import os
import shlex
import sys
import torch
from exp.exp_main import Exp_Main
from utils.tools import append_result_record


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(PROJECT_ROOT, 'result.txt')
default_cpu_threads = max(1, min(2, os.cpu_count() or 2))
default_cpu_safe_mode = 1 if os.name == 'nt' else 0
default_gpu_boost_mode = 1

parser = argparse.ArgumentParser(description='PACR / AdaCycle for Long-term Time Series Forecasting')

# basic config
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, default='PACR', help='model name')
parser.add_argument('--result_path', type=str, default=RESULT_PATH, help='path of result log file')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./datasets/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='M:multivariate, S:univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature')
parser.add_argument('--freq', type=str, default='h', help='freq for time features encoding')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input lookback length')
parser.add_argument('--label_len', type=int, default=0, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')

# PACR cycle and residual-path options
parser.add_argument('--cycle', type=int, default=24, help='cycle length')
parser.add_argument('--alpha', type=float, default=0.3,
                    help='EMA smoothing factor / initial strength for shortcut modes')
parser.add_argument('--n_scales', type=int, default=2, help='number of frequency scales')
parser.add_argument('--use_channel_attn', type=int, default=1, help='use channel attention')
parser.add_argument('--cut_freq', type=int, default=0, help='frequency cutoff (0=auto)')

# patching
parser.add_argument('--patch_len', type=int, default=16, help='patch length')
parser.add_argument('--stride', type=int, default=8, help='patch stride')
parser.add_argument('--padding_patch', type=str, default='end', help='patch padding mode for xPatch branch')
parser.add_argument('--ma_type', type=str, default='ema', choices=['ema', 'reg'], help='decomposition type for xPatch branch')
parser.add_argument('--beta', type=float, default=0.3, help='secondary smoothing factor for compatible branches')

# model
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size (num channels)')
parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=4, help='num of attention heads')
parser.add_argument('--n_layers', type=int, default=3, help='num of processing layers')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout')
parser.add_argument('--d_state', type=int, default=64, help='SSM state dimension')
parser.add_argument('--headdim', type=int, default=32, help='Mamba2 head dimension')
parser.add_argument('--d_token', type=int, default=32, help='Mamba2 token dimension for refine block')
parser.add_argument('--period_len', type=int, default=0, help='primary period length for sparse heads (0=auto)')
parser.add_argument('--alt_period_len', type=int, default=0,
                    help='optional secondary period length for a second sparse head (0=disabled)')
parser.add_argument('--period_bank', type=str, default='',
                    help='comma-separated period lengths for multi-period sparse head, e.g. 4,12,24')
parser.add_argument('--period_router', type=str, default='sparsemax',
                    choices=['sparsemax', 'softmax'],
                    help='routing activation for multi-period heads')
parser.add_argument('--period_router_temp', type=float, default=2.0,
                    help='logit scale for period router; larger values make sparsemax more selective')
parser.add_argument('--period_router_top_k', type=int, default=0,
                    help='optional hard top-k mask after period routing (0=disabled)')
parser.add_argument('--context_len', type=int, default=0,
                    help='compress long lookback to this PACR core length (0=use full seq_len)')
parser.add_argument('--long_patch_branch', type=int, default=0,
                    help='add PACR-native long-history period-patch residual head (0/1)')
parser.add_argument('--long_patch_hidden', type=int, default=0,
                    help='hidden width for long-history period-patch head (0=head_hidden/d_model)')
parser.add_argument('--long_patch_gate', type=float, default=0.1,
                    help='initial tanh gate value for long-history period-patch residual head')
parser.add_argument('--long_period_bank', type=str, default='',
                    help='period bank for long-history head; defaults to period_bank')
parser.add_argument('--bandwidth', type=int, default=3, help='circular phase transport bandwidth')
parser.add_argument('--d_mark', type=int, default=4, help='dimension of time mark features (4 for freq=h, 5 for freq=t)')
parser.add_argument('--head_hidden', type=int, default=0,
                    help='hidden width of PACR prediction head (0=d_model)')
parser.add_argument('--channel_mixer_rank', type=int, default=0,
                    help='low-rank cross-channel bottleneck for PACR (0=off)')
parser.add_argument('--channel_mixer_layers', type=int, default=0,
                    help='number of low-rank cross-channel mixer layers for PACR')
parser.add_argument('--channel_prototype_layers', type=int, default=0,
                    help='number of sample-adaptive channel prototype mixer layers')
parser.add_argument('--channel_prototypes', type=int, default=32,
                    help='number of latent channel prototypes per sample')
parser.add_argument('--channel_prototype_hidden', type=int, default=128,
                    help='hidden width for channel prototype mixer refinement')
parser.add_argument('--channel_prototype_gate', type=float, default=0.1,
                    help='initial tanh gate value for channel prototype mixer')
parser.add_argument('--output_channel_mixer_rank', type=int, default=0,
                    help='low-rank cross-channel mixer on forecast outputs (0=off)')
parser.add_argument('--output_channel_mixer_layers', type=int, default=0,
                    help='number of output cross-channel mixer layers')
parser.add_argument('--output_channel_mixer_gate', type=float, default=0.1,
                    help='initial tanh gate value for output channel mixer')
parser.add_argument('--ablation', type=str, default='none',
                    choices=['none', 'no_cycle'],
                    help='PACR-native ablation; no_cycle removes the recurrent cycle memory/templates')
parser.add_argument('--use_revin', type=int, default=1, help='1: use RevIN normalization, 0: disable RevIN')
parser.add_argument('--revin_affine', type=int, default=0,
                    help='use learnable affine parameters inside RevIN normalization (0/1)')
parser.add_argument('--channel_attn_heads', type=int, default=0,
                    help='number of heads for cycle-aware cross-channel attention (0=disabled)')
parser.add_argument('--n_spectral_layers', type=int, default=1,
                    help='number of stacked spectral filter layers (1=original, 2+=enhanced with GELU)')
parser.add_argument('--adaptive_cycle', type=int, default=1,
                    help='use input-conditioned fractional phase shift for recurrent cycle (0/1)')
parser.add_argument('--phase_shift_hidden', type=int, default=32,
                    help='hidden width for adaptive cycle phase estimator')
parser.add_argument('--max_phase_shift', type=float, default=-1.0,
                    help='maximum absolute fractional phase shift; <=0 uses auto range based on cycle/seq_len')
parser.add_argument('--dynamic_cycle_basis', type=int, default=0,
                    help='add original input-conditioned dynamic cycle basis residual (0/1)')
parser.add_argument('--dynamic_cycle_rank', type=int, default=8,
                    help='rank of the dynamic cycle basis residual')
parser.add_argument('--dynamic_cycle_hidden', type=int, default=16,
                    help='hidden width for dynamic cycle state encoder')
parser.add_argument('--dynamic_cycle_gate', type=float, default=0.1,
                    help='initial tanh gate value for dynamic cycle residual')
parser.add_argument('--cycle_replay_branch', type=int, default=0,
                    help='add same-phase residual replay from the 96-step input (0/1)')
parser.add_argument('--cycle_replay_gate', type=float, default=0.1,
                    help='initial tanh gate value for same-phase residual replay')
parser.add_argument('--cycle_template_mod', type=int, default=0,
                    help='modulate learned future cycle template amplitude/bias from input state (0/1)')
parser.add_argument('--cycle_template_hidden', type=int, default=16,
                    help='hidden width for cycle template modulator')
parser.add_argument('--cycle_template_scale_gate', type=float, default=0.1,
                    help='initial tanh gate value for cycle-template amplitude correction')
parser.add_argument('--cycle_template_bias_gate', type=float, default=0.05,
                    help='initial tanh gate value for cycle-template bias correction')
parser.add_argument('--temporal_phase_adapter', type=int, default=0,
                    help='add PACR-native low-rank temporal/phase residual adapter (0/1)')
parser.add_argument('--temporal_phase_rank', type=int, default=16,
                    help='rank of the temporal/phase residual adapter')
parser.add_argument('--temporal_phase_hidden', type=int, default=128,
                    help='hidden width for the temporal/phase residual adapter')
parser.add_argument('--temporal_phase_gate', type=float, default=0.1,
                    help='initial tanh gate value for temporal/phase residual adapter')
parser.add_argument('--temporal_phase_direct', type=int, default=1,
                    help='include a small direct seq_len-to-pred_len residual in temporal/phase adapter (0/1)')
parser.add_argument('--temporal_residual_projector', type=int, default=0,
                    help='add PACR-native nonlinear residual seq-to-horizon projector (0/1)')
parser.add_argument('--temporal_residual_hidden', type=int, default=0,
                    help='hidden width for residual seq-to-horizon projector (0=d_model)')
parser.add_argument('--temporal_residual_depth', type=int, default=2,
                    help='number of gated residual MLP blocks in residual projector')
parser.add_argument('--temporal_residual_gate', type=float, default=0.1,
                    help='initial tanh gate value for residual seq-to-horizon projector')
parser.add_argument('--cycle_init_train', type=int, default=0,
                    help='initialize PACR cycle memory from train-set phase means (0/1)')
parser.add_argument('--adaptive_spectral', type=int, default=1,
                    help='use input-adaptive complex spectral filter instead of scalar real filter (0/1)')
parser.add_argument('--spectral_source', type=str, default='residual',
                    choices=['residual', 'raw'],
                    help='input representation for the spectral correction branch')
parser.add_argument('--cycle_spectral_rank', type=int, default=8,
                    help='low-rank hidden width for PACR adaptive spectral gate')
parser.add_argument('--use_future_time_features', type=int, default=0,
                    help='use future y_mark covariates to bias predictions (0/1)')
parser.add_argument('--time_hidden', type=int, default=0,
                    help='hidden width for future time-feature MLP (0=d_model)')
parser.add_argument('--future_time_gate', type=float, default=0.1,
                    help='initial tanh gate value for future time-feature residual')
parser.add_argument('--tq_branch', type=int, default=0,
                    help='add TQ-style dense residual forecasting branch inside PACR (0/1)')
parser.add_argument('--xpatch_branch', type=int, default=0,
                    help='deprecated compatibility branch; keep 0 for publishable PACR runs')
parser.add_argument('--core_only', type=int, default=0,
                    help='force publishable PACR core by disabling legacy xPatch/TQ branches (0/1)')

# AdaCycle specific
parser.add_argument('--n_periods', type=int, default=8, help='number of period candidates for AdaCycle')
parser.add_argument('--spectral_rank', type=int, default=8, help='rank for cross-frequency spectral mixer')
parser.add_argument('--max_period', type=int, default=336, help='max candidate period for AdaCycle (supports > seq_len)')
parser.add_argument('--ada_ablation', type=str, default='none',
                    choices=['none', 'single_period', 'no_spectral', 'no_channel', 'no_phase', 'uniform_routing'],
                    help='AdaCycle ablation: none=full, single_period/no_spectral/no_channel/no_phase/uniform_routing')

# optimization
parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
parser.add_argument('--cpu_threads', type=int, default=default_cpu_threads,
                    help='max intra-op CPU threads used by PyTorch')
parser.add_argument('--interop_threads', type=int, default=1,
                    help='max inter-op CPU threads used by PyTorch')
parser.add_argument('--cpu_safe_mode', type=int, default=default_cpu_safe_mode,
                    help='reduce desktop CPU load by capping workers/threads (1=on, 0=off)')
parser.add_argument('--gpu_boost_mode', type=int, default=default_gpu_boost_mode,
                    help='favor higher GPU utilization with modestly higher loader parallelism (1=on, 0=off)')
parser.add_argument('--pin_memory', type=int, default=1,
                    help='use pinned host memory for DataLoader transfers (1=on, 0=off)')
parser.add_argument('--persistent_workers', type=int, default=1,
                    help='keep DataLoader workers alive between epochs when num_workers>0')
parser.add_argument('--prefetch_factor', type=int, default=4,
                    help='number of prefetched batches per worker when num_workers>0')
parser.add_argument('--test_drop_last', type=int, default=0,
                    help='drop incomplete final test batch for compatibility with xPatch-style evaluation (0/1)')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=80, help='train epochs')
parser.add_argument('--batch_size', type=int, default=64, help='batch size')
parser.add_argument('--test_batch_size', type=int, default=0,
                    help='optional test/evaluation batch size (0=use batch_size)')
parser.add_argument('--patience', type=int, default=15, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision', default=False)
parser.add_argument('--use_sam', type=int, default=0, help='use SAM optimizer (0/1)')
parser.add_argument('--sam_rho', type=float, default=0.05, help='SAM rho parameter')
parser.add_argument('--weight_decay', type=float, default=0.001, help='optimizer weight decay')
parser.add_argument('--gradient_clip', type=float, default=1.0, help='gradient clipping max norm (0=off)')
parser.add_argument('--noise_std', type=float, default=0.0, help='training noise augmentation std (0=off)')
parser.add_argument('--pred_shortcut', type=int, default=0, help='add residual linear shortcut in pred head (0/1)')
parser.add_argument('--global_shortcut', type=int, default=0,
                    help='full-history shortcut mode: 0=off, 1=linear, 2=NLinear, 3=NLinear+seasonal+trend')
parser.add_argument('--global_shortcut_gate', type=float, default=1.0,
                    help='initial scalar weight for global_shortcut modes 2/3')
parser.add_argument('--seasonal_drift_shortcut', type=int, default=0,
                    help='add damped same-phase drift shortcut estimated from the 96-step residual history (0/1)')
parser.add_argument('--seasonal_drift_period', type=int, default=0,
                    help='period used by seasonal_drift_shortcut (0=cycle_len when possible, else period_len)')
parser.add_argument('--seasonal_drift_gate', type=float, default=0.1,
                    help='initial tanh gate value for seasonal_drift_shortcut')
parser.add_argument('--cycle_reliability_gate', type=int, default=0,
                    help='end-to-end Cycle-Residual Reliability Gate over core/shortcut candidates (0/1)')
parser.add_argument('--cycle_reliability_hidden', type=int, default=32,
                    help='hidden width for cycle reliability gate MLP')
parser.add_argument('--cycle_reliability_buckets', type=int, default=1,
                    help='number of horizon buckets for reliability gate weights')
parser.add_argument('--cycle_reliability_core_bias', type=float, default=2.0,
                    help='initial logit bias for the core PACR candidate in reliability gate')
parser.add_argument('--cycle_reliability_blend', type=float, default=0.1,
                    help='initial tanh blend from core prediction toward reliability-gated candidate fusion')
parser.add_argument('--loss', type=str, default='MSE', choices=['MSE', 'MAE', 'Huber', 'MSE_MAE', 'WMAE'],
                    help='loss function: MSE, MAE, Huber, MSE_MAE, or WMAE weighted MAE')
parser.add_argument('--mse_mae_mse_weight', type=float, default=0.5,
                    help='MSE weight when --loss MSE_MAE; MAE weight is 1-this value')
parser.add_argument('--eval_loss', type=str, default='MSE', choices=['MSE', 'MAE', 'Huber', 'WMAE'],
                    help='validation / early-stopping loss used for model selection')
parser.add_argument('--seed', type=int, default=2024, help='random seed (-1=no seed)')
parser.add_argument('--deterministic', type=int, default=1,
                    help='use deterministic cudnn kernels when a seed is set (1=on, 0=off)')
parser.add_argument('--attn_dropout', type=float, default=0.5, help='attention dropout rate for CycleChannelAttn')
parser.add_argument('--save_plots', type=int, default=0, help='save prediction pdfs during test (0/1)')
parser.add_argument('--plot_interval', type=int, default=0,
                    help='save one plot every N test batches; 0 disables plotting')
parser.add_argument('--save_cycle_diagnostics', type=int, default=0,
                    help='save phase-shift and sparse-router diagnostics during test (0/1)')
parser.add_argument('--diagnostic_dir', type=str, default='diagnostics',
                    help='directory for PACR diagnostic npz files')
parser.add_argument('--save_error_analysis', type=int, default=0,
                    help='save sample-level error distributions and top/bottom forecast cases during test (0/1)')
parser.add_argument('--error_analysis_dir', type=str, default='diagnostics',
                    help='directory for sample-level error analysis npz files')
parser.add_argument('--error_top_k', type=int, default=8,
                    help='number of highest- and lowest-error cases to keep for qualitative error analysis')
parser.add_argument('--calibrate_output', type=int, default=0,
                    help='fit validation-only linear output calibration for model/last/seasonal/trend candidates (0/1)')
parser.add_argument('--calibrate_scope', type=str, default='global',
                    choices=['global', 'channel', 'horizon', 'horizon_channel'],
                    help='scope for output calibration coefficients')
parser.add_argument('--calibrate_blend', type=float, default=1.0,
                    help='blend calibrated output with raw model output, where 1.0 uses full calibration')
parser.add_argument('--calibrate_bias', type=int, default=0,
                    help='include a constant bias term in output calibration (0/1)')
parser.add_argument('--calibrate_recent_mean', type=int, default=0,
                    help='include recent history mean as an output calibration candidate (0/1)')
parser.add_argument('--calibrate_recent_window', type=int, default=24,
                    help='history window for recent-mean calibration candidate')
parser.add_argument('--calibrate_ridge', type=float, default=1e-6,
                    help='ridge strength for validation output calibration')
parser.add_argument('--allow_tf32', type=int, default=1,
                    help='allow TF32 matmul/cudnn kernels on supported GPUs (1=on, 0=off)')

# compatibility args (not used but kept for data_loader)
parser.add_argument('--embed', type=str, default='timeF', help='time features encoding')

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1', help='device ids')

args = parser.parse_args()
d_mark_was_set = any(
    arg == '--d_mark' or arg.startswith('--d_mark=')
    for arg in sys.argv[1:]
)
num_workers_was_set = any(
    arg == '--num_workers' or arg.startswith('--num_workers=')
    for arg in sys.argv[1:]
)
args.command = 'python -u {} {}'.format(
    shlex.quote(sys.argv[0]),
    ' '.join(shlex.quote(arg) for arg in sys.argv[1:])
).strip()
if not os.path.isabs(args.result_path):
    args.result_path = os.path.join(PROJECT_ROOT, args.result_path)

args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

if not d_mark_was_set:
    freq_key = str(args.freq).lower()
    if freq_key in ('t', 'min') or freq_key.endswith('min'):
        args.d_mark = 5
    elif freq_key in ('s', 'sec') or freq_key.endswith('s'):
        args.d_mark = 6
    elif freq_key in ('h', 'hour') or freq_key.endswith('h'):
        args.d_mark = 4
    elif freq_key in ('d', 'b') or freq_key.endswith('d'):
        args.d_mark = 3
    elif freq_key in ('w', 'week') or freq_key.endswith('w'):
        args.d_mark = 2
    elif freq_key in ('m', 'month') or freq_key.endswith('m'):
        args.d_mark = 1

if args.cpu_safe_mode:
    if args.use_gpu and args.gpu_boost_mode:
        safe_thread_cap = max(1, min(4, os.cpu_count() or 4))
        safe_worker_cap = 2 if os.name == 'nt' else 4
    else:
        safe_thread_cap = 2 if args.use_gpu else max(1, min(4, os.cpu_count() or 4))
        safe_worker_cap = 0 if os.name == 'nt' else args.num_workers
    if args.cpu_threads > safe_thread_cap:
        print(f'CPU safe mode enabled: reducing cpu_threads from {args.cpu_threads} to {safe_thread_cap}')
        args.cpu_threads = safe_thread_cap
    if os.name == 'nt' and args.num_workers > safe_worker_cap:
        print(f'CPU safe mode enabled on Windows: reducing num_workers from {args.num_workers} to {safe_worker_cap}')
        args.num_workers = safe_worker_cap

if args.use_gpu and args.gpu_boost_mode:
    boosted_workers = 2 if os.name == 'nt' else 4
    if args.num_workers == 0 and not num_workers_was_set:
        args.num_workers = boosted_workers
    args.cpu_threads = max(args.cpu_threads, min(4, os.cpu_count() or 4))

if args.use_gpu and args.allow_tf32:
    if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')

if args.cpu_threads > 0:
    torch.set_num_threads(args.cpu_threads)
if args.interop_threads > 0 and hasattr(torch, 'set_num_interop_threads'):
    try:
        torch.set_num_interop_threads(args.interop_threads)
    except RuntimeError:
        # Ignore repeated configuration when run.py is invoked via runpy.
        pass

if args.seed >= 0:
    import random, numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

if args.use_gpu:
    deterministic = bool(args.deterministic and args.seed >= 0)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = bool(args.gpu_boost_mode and not deterministic)

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]

print('Args in experiment:')
print(args)

Exp = Exp_Main


def build_setting(args):
    return '{}_{}_ft{}_sl{}_pl{}_cycle{}'.format(
        args.model_id,
        args.data,
        args.features,
        args.seq_len,
        args.pred_len,
        args.cycle)


def record_failed_experiment(setting, error):
    error_text = '{}: {}'.format(error.__class__.__name__, error)
    append_result_record(
        setting=setting,
        pred_len=args.pred_len,
        command=getattr(args, 'command', ''),
        status='failed',
        error=error_text,
        result_path=args.result_path,
    )


try:
    if args.is_training:
        for ii in range(args.itr):
            setting = build_setting(args)

            exp = Exp(args)
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

            torch.cuda.empty_cache()
    else:
        setting = build_setting(args)

        exp = Exp(args)
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
except BaseException as exc:
    record_failed_experiment(locals().get('setting', build_setting(args)), exc)
    raise
