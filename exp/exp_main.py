from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import PACR
from utils.tools import EarlyStopping, adjust_learning_rate, append_result_record, visual
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

import os
import time
import warnings
import math

warnings.filterwarnings('ignore')


class NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class SAM(object):
    """Sharpness-Aware Minimization optimizer wrapper."""
    def __init__(self, optimizer, rho=0.05):
        self.optimizer = optimizer
        self.rho = rho
        self.state = {}

    def first_step(self):
        grad_norm = self._grad_norm()
        scale = self.rho / (grad_norm + 1e-12)
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.data.add_(e_w)
                self.state[p] = e_w

    def second_step(self):
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p in self.state:
                    p.data.sub_(self.state[p])
        self.optimizer.step()
        self.state = {}

    def _grad_norm(self):
        shared_device = None
        norms = []
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    if shared_device is None:
                        shared_device = p.grad.device
                    norms.append(p.grad.norm(p=2).to(shared_device))
        if len(norms) == 0:
            return torch.tensor(0.0)
        return torch.norm(torch.stack(norms), p=2)


class ArctanWeightedMAE(nn.Module):
    def __init__(self, pred_len):
        super().__init__()
        ratio = np.array([-math.atan(i + 1) + math.pi / 4 + 1 for i in range(pred_len)], dtype=np.float32)
        self.register_buffer('ratio', torch.tensor(ratio).view(1, pred_len, 1))

    def forward(self, pred, true):
        ratio = self.ratio.to(device=pred.device, dtype=pred.dtype)
        return torch.mean(torch.abs(pred * ratio - true * ratio))


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        if self.args.model == 'AdaCycle':
            try:
                from models import AdaCycle
            except ImportError as exc:
                raise ImportError("Model 'AdaCycle' was requested, but models/AdaCycle.py is missing.") from exc
            selected_model = AdaCycle
        else:
            selected_model = PACR

        model = selected_model.Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate,
                                  weight_decay=getattr(self.args, 'weight_decay', 1e-4))
        return model_optim

    def _select_criterion(self):
        loss_type = getattr(self.args, 'loss', 'MSE')
        if loss_type == 'MAE':
            return nn.L1Loss()
        if loss_type == 'Huber':
            return nn.HuberLoss(delta=1.0)
        if loss_type == 'WMAE':
            return ArctanWeightedMAE(self.args.pred_len)
        # For MSE_MAE: validation/test still uses MSE; combined loss only in training loop.
        return nn.MSELoss()

    def _select_eval_criterion(self):
        eval_loss = getattr(self.args, 'eval_loss', 'MSE')
        if eval_loss == 'MAE':
            return nn.L1Loss()
        if eval_loss == 'Huber':
            return nn.HuberLoss(delta=1.0)
        if eval_loss == 'WMAE':
            return ArctanWeightedMAE(self.args.pred_len)
        return nn.MSELoss()

    def _maybe_init_cycle_from_train(self, train_data):
        mode = int(getattr(self.args, 'cycle_init_train', 0) or 0)
        if mode <= 0:
            return
        if bool(getattr(self.args, 'use_revin', 1)) and mode == 1:
            print('Train phase-mean cycle init skipped because RevIN is enabled.')
            return

        model = self.model.module if hasattr(self.model, 'module') else self.model
        cycle = getattr(model, 'cycle', None)
        if cycle is None or not hasattr(cycle, 'w'):
            print('Train phase-mean cycle init skipped: model has no writable cycle memory.')
            return
        data = getattr(train_data, 'data_x', None)
        cycle_index = getattr(train_data, 'cycle_index', None)
        if data is None or cycle_index is None:
            print('Train phase-mean cycle init skipped: dataset has no cycle_index/data_x.')
            return

        with torch.no_grad():
            data_t = torch.as_tensor(data, dtype=torch.float32)
            idx = torch.as_tensor(cycle_index, dtype=torch.long) % cycle.w.shape[0]
            if data_t.ndim != 2 or data_t.shape[1] != cycle.w.shape[1]:
                print('Train phase-mean cycle init skipped: dataset shape does not match cycle memory.')
                return
            sums = torch.zeros(cycle.w.shape[0], cycle.w.shape[1], dtype=torch.float32)
            counts = torch.zeros(cycle.w.shape[0], 1, dtype=torch.float32)
            sums.scatter_add_(0, idx.view(-1, 1).expand(-1, data_t.shape[1]), data_t)
            counts.scatter_add_(0, idx.view(-1, 1), torch.ones(data_t.shape[0], 1, dtype=torch.float32))
            means = sums / counts.clamp_min(1.0)
            cycle.w.copy_(means.to(device=cycle.w.device, dtype=cycle.w.dtype))
        print('Initialized cycle memory from train-set phase means.')

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        amp_ctx = torch.cuda.amp.autocast if self.args.use_amp else NullContext
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device, non_blocking=True)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device, non_blocking=True)
                batch_y_mark = batch_y_mark.float().to(self.device, non_blocking=True)
                batch_cycle = batch_cycle.int().to(self.device, non_blocking=True)

                with amp_ctx():
                    outputs = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device, non_blocking=True)

                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def _calibration_candidates(self, batch_x, pred_len):
        x_hist = batch_x[:, :, -1:] if self.args.features == 'MS' else batch_x
        last = x_hist[:, -1:, :].expand(-1, pred_len, -1)

        period = max(1, min(int(getattr(self.args, 'cycle', 1)), x_hist.shape[1]))
        offsets = torch.arange(pred_len, device=batch_x.device) % period
        seasonal_idx = x_hist.shape[1] - period + offsets
        seasonal = x_hist[:, seasonal_idx, :]

        if x_hist.shape[1] > 1:
            slope = (x_hist[:, -1:, :] - x_hist[:, :1, :]) / float(x_hist.shape[1] - 1)
        else:
            slope = torch.zeros_like(last[:, :1, :])
        steps = torch.arange(1, pred_len + 1, device=batch_x.device, dtype=batch_x.dtype).view(1, -1, 1)
        trend = last[:, :1, :] + steps * slope

        return last, seasonal, trend

    def _output_calibration_terms(self, pred, batch_x):
        last, seasonal, trend = self._calibration_candidates(batch_x, self.args.pred_len)
        terms = [pred, last, seasonal, trend]
        names = ['model', 'last', 'seasonal', 'trend']
        if int(getattr(self.args, 'calibrate_recent_mean', 0) or 0):
            x_hist = batch_x[:, :, -1:] if self.args.features == 'MS' else batch_x
            window = int(getattr(self.args, 'calibrate_recent_window', 24) or 24)
            window = max(1, min(window, x_hist.shape[1]))
            recent_mean = x_hist[:, -window:, :].mean(dim=1, keepdim=True).expand(-1, self.args.pred_len, -1)
            terms.append(recent_mean)
            names.append(f'mean{window}')
        if int(getattr(self.args, 'calibrate_bias', 0) or 0):
            terms.append(torch.ones_like(pred))
            names.append('bias')
        return terms, names

    def _fit_output_calibration(self):
        _, vali_loader = self._get_data(flag='val')
        scope = getattr(self.args, 'calibrate_scope', 'global')
        k = None
        term_names = None
        xtx = None
        xty = None
        amp_ctx = torch.cuda.amp.autocast if self.args.use_amp else NullContext

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle in vali_loader:
                batch_x = batch_x.float().to(self.device, non_blocking=True)
                batch_y = batch_y.float().to(self.device, non_blocking=True)
                batch_x_mark = batch_x_mark.float().to(self.device, non_blocking=True)
                batch_y_mark = batch_y_mark.float().to(self.device, non_blocking=True)
                batch_cycle = batch_cycle.int().to(self.device, non_blocking=True)

                with amp_ctx():
                    outputs = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                pred = outputs[:, -self.args.pred_len:, f_dim:]
                true = batch_y[:, -self.args.pred_len:, f_dim:]
                terms, names = self._output_calibration_terms(pred, batch_x)
                if term_names is None:
                    term_names = names
                    k = len(terms)
                candidates = torch.stack(terms, dim=-1).double()
                true_d = true.double()

                if scope == 'global':
                    batch_xtx = torch.einsum('bpci,bpcj->ij', candidates, candidates)
                    batch_xty = torch.einsum('bpci,bpc->i', candidates, true_d)
                elif scope == 'channel':
                    batch_xtx = torch.einsum('bpci,bpcj->cij', candidates, candidates)
                    batch_xty = torch.einsum('bpci,bpc->ci', candidates, true_d)
                elif scope == 'horizon':
                    batch_xtx = torch.einsum('bpci,bpcj->pij', candidates, candidates)
                    batch_xty = torch.einsum('bpci,bpc->pi', candidates, true_d)
                elif scope == 'horizon_channel':
                    batch_xtx = torch.einsum('bpci,bpcj->pcij', candidates, candidates)
                    batch_xty = torch.einsum('bpci,bpc->pci', candidates, true_d)
                else:
                    raise ValueError(f'Unknown calibrate_scope: {scope}')

                if xtx is None:
                    xtx = torch.zeros_like(batch_xtx)
                    xty = torch.zeros_like(batch_xty)
                xtx += batch_xtx
                xty += batch_xty

        ridge = float(getattr(self.args, 'calibrate_ridge', 1e-6))
        eye = torch.eye(k, dtype=torch.float64, device=self.device)
        xtx = xtx + ridge * eye.view((1,) * (xtx.ndim - 2) + (k, k))
        coeffs = torch.linalg.solve(xtx, xty.unsqueeze(-1)).squeeze(-1).float()
        if was_training:
            self.model.train()
        if scope == 'global':
            coeff_text = ', '.join(f'{v:.6f}' for v in coeffs.detach().cpu().tolist())
        else:
            coeff_mean = coeffs.detach().mean(dim=tuple(range(coeffs.ndim - 1))).cpu().tolist()
            coeff_std = coeffs.detach().std(dim=tuple(range(coeffs.ndim - 1)), unbiased=False).cpu().tolist()
            coeff_text = 'mean [{}], std [{}]'.format(
                ', '.join(f'{v:.6f}' for v in coeff_mean),
                ', '.join(f'{v:.6f}' for v in coeff_std))
        print('Output calibration scope={} coeffs {}: {}'.format(scope, '/'.join(term_names), coeff_text))
        return coeffs

    def _apply_output_calibration(self, outputs, batch_x, calibration_coeffs):
        terms, _ = self._output_calibration_terms(outputs, batch_x)
        candidates = torch.stack(terms, dim=-1)
        scope = getattr(self.args, 'calibrate_scope', 'global')
        if scope == 'global':
            weights = calibration_coeffs.view(1, 1, 1, -1)
        elif scope == 'channel':
            weights = calibration_coeffs.view(1, 1, calibration_coeffs.shape[0], -1)
        elif scope == 'horizon':
            weights = calibration_coeffs.view(1, calibration_coeffs.shape[0], 1, -1)
        elif scope == 'horizon_channel':
            weights = calibration_coeffs.view(1, calibration_coeffs.shape[0], calibration_coeffs.shape[1], -1)
        else:
            raise ValueError(f'Unknown calibrate_scope: {scope}')
        calibrated = (candidates * weights.to(device=outputs.device, dtype=outputs.dtype)).sum(dim=-1)
        blend = min(max(float(getattr(self.args, 'calibrate_blend', 1.0)), 0.0), 1.0)
        if blend < 1.0:
            calibrated = outputs + blend * (calibrated - outputs)
        return calibrated

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        eval_criterion = self._select_eval_criterion()
        grad_clip = getattr(self.args, 'gradient_clip', 1.0)

        self._maybe_init_cycle_from_train(train_data)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f'Total parameters: {total_params:,}')

        use_sam = getattr(self.args, 'use_sam', False)
        sam_rho = getattr(self.args, 'sam_rho', 0.05)
        if use_sam:
            sam = SAM(model_optim, rho=sam_rho)

        use_amp_train = bool(self.args.use_amp and not use_sam)
        if self.args.use_amp and use_sam:
            print('AMP disabled during training because SAM is enabled; validation/test still use AMP.')
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp_train)
        amp_ctx = torch.cuda.amp.autocast if use_amp_train else NullContext

        noise_std = getattr(self.args, 'noise_std', 0.0)
        loss_type = getattr(self.args, 'loss', 'MSE')
        mse_mae_mse_weight = min(max(float(getattr(self.args, 'mse_mae_mse_weight', 0.5)), 0.0), 1.0)
        mse_fn = nn.MSELoss()
        mae_fn = nn.L1Loss()

        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate
        )

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad(set_to_none=True)

                batch_x = batch_x.float().to(self.device, non_blocking=True)
                batch_y = batch_y.float().to(self.device, non_blocking=True)
                batch_x_mark = batch_x_mark.float().to(self.device, non_blocking=True)
                batch_y_mark = batch_y_mark.float().to(self.device, non_blocking=True)
                batch_cycle = batch_cycle.int().to(self.device, non_blocking=True)

                # Training noise augmentation
                if noise_std > 0:
                    batch_x = batch_x + noise_std * torch.randn_like(batch_x)

                with amp_ctx():
                    outputs = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    if loss_type == 'MSE_MAE':
                        loss = mse_mae_mse_weight * mse_fn(outputs, batch_y) + (1.0 - mse_mae_mse_weight) * mae_fn(outputs, batch_y)
                    else:
                        loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if use_sam:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                    sam.first_step()
                    model_optim.zero_grad(set_to_none=True)
                    # Second forward-backward pass
                    outputs2 = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)
                    outputs2 = outputs2[:, -self.args.pred_len:, f_dim:]
                    if loss_type == 'MSE_MAE':
                        loss2 = mse_mae_mse_weight * mse_fn(outputs2, batch_y) + (1.0 - mse_mae_mse_weight) * mae_fn(outputs2, batch_y)
                    else:
                        loss2 = criterion(outputs2, batch_y)
                    loss2.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                    sam.second_step()
                else:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                    scaler.step(model_optim)
                    scaler.update()

                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, eval_criterion)
            # Skip test_loss during training if dataset is large to avoid OOM
            total_test_samples = len(test_data) if test_data is not None else 0
            test_channels = getattr(self.args, 'enc_in', 1)
            test_pred = getattr(self.args, 'pred_len', 96)
            if total_test_samples * test_channels * test_pred > 500_000_000:
                test_loss = -1.0
            else:
                test_loss = self.vali(test_data, test_loader, eval_criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(
                os.path.join('./checkpoints/' + setting, 'checkpoint.pth'),
                map_location=self.device))

        calibration_coeffs = None
        if getattr(self.args, 'calibrate_output', 0):
            calibration_coeffs = self._fit_output_calibration()

        total_test_elems = len(test_data) * self.args.pred_len * self.args.enc_in
        # Large multivariate datasets (for example Traffic / Electricity) can
        # exhaust host RAM if we keep every prediction until the end.
        stream_metrics = total_test_elems >= 50_000_000
        preds = [] if not stream_metrics else None
        trues = [] if not stream_metrics else None
        abs_err_sum = 0.0
        sq_err_sum = 0.0
        ape_sum = 0.0
        spe_sum = 0.0
        true_sum = 0.0
        true_sq_sum = 0.0
        total_count = 0

        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        save_plots = bool(getattr(self.args, 'save_plots', 0))
        plot_interval = max(int(getattr(self.args, 'plot_interval', 0)), 0)
        save_cycle_diagnostics = bool(getattr(self.args, 'save_cycle_diagnostics', 0))
        save_error_analysis = bool(getattr(self.args, 'save_error_analysis', 0))
        error_top_k = max(int(getattr(self.args, 'error_top_k', 8)), 1)
        diag_phase = []
        diag_route_batches = []
        diag_route_counts = []
        sample_mse_values = []
        sample_mae_values = []
        high_error_cases = []
        low_error_cases = []
        error_cycle = max(int(getattr(self.args, 'cycle', self.args.pred_len) or self.args.pred_len), 1)
        channel_sq_sum = None
        channel_count = None
        horizon_sq_sum = None
        horizon_count = None
        phase_channel_sq_sum = None
        phase_channel_count = None

        def remember_error_cases(bucket, entries, reverse):
            if not save_error_analysis:
                return
            bucket.extend(entries)
            bucket.sort(key=lambda item: item[0], reverse=reverse)
            del bucket[error_top_k:]

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device, non_blocking=True)
                batch_y = batch_y.float().to(self.device, non_blocking=True)
                batch_x_mark = batch_x_mark.float().to(self.device, non_blocking=True)
                batch_y_mark = batch_y_mark.float().to(self.device, non_blocking=True)
                batch_cycle = batch_cycle.int().to(self.device, non_blocking=True)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_cycle, batch_x_mark, batch_y_mark)

                if save_cycle_diagnostics:
                    core_model = self.model.module if hasattr(self.model, 'module') else self.model
                    phase_shift = getattr(core_model, 'last_phase_shift', None)
                    if phase_shift is not None:
                        diag_phase.append(phase_shift.detach().float().cpu().numpy())
                    head = getattr(core_model, 'period_head', None)
                    route_weights = getattr(head, 'last_route_weights', None) if head is not None else None
                    if route_weights is not None:
                        weights_np = route_weights.detach().float().cpu().numpy()
                        if weights_np.ndim == 1:
                            weights_np = weights_np.reshape(1, -1)
                        diag_route_batches.append(weights_np.mean(axis=0))
                        diag_route_counts.append(weights_np.shape[0])

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                if calibration_coeffs is not None:
                    outputs = self._apply_output_calibration(outputs, batch_x, calibration_coeffs)

                if save_error_analysis:
                    diff_for_case = outputs - batch_y
                    sq_for_case = diff_for_case.square().detach().float().cpu().numpy()
                    sample_mse = diff_for_case.square().mean(dim=(1, 2)).detach().float().cpu().numpy()
                    sample_mae = diff_for_case.abs().mean(dim=(1, 2)).detach().float().cpu().numpy()
                    sample_mse_values.append(sample_mse)
                    sample_mae_values.append(sample_mae)
                    if channel_sq_sum is None:
                        pred_steps = sq_for_case.shape[1]
                        channels = sq_for_case.shape[2]
                        channel_sq_sum = np.zeros(channels, dtype=np.float64)
                        channel_count = np.zeros(channels, dtype=np.float64)
                        horizon_sq_sum = np.zeros(pred_steps, dtype=np.float64)
                        horizon_count = np.zeros(pred_steps, dtype=np.float64)
                        phase_channel_sq_sum = np.zeros((error_cycle, channels), dtype=np.float64)
                        phase_channel_count = np.zeros((error_cycle, channels), dtype=np.float64)
                    batch_size, pred_steps, channels = sq_for_case.shape
                    channel_sq_sum += sq_for_case.sum(axis=(0, 1))
                    channel_count += batch_size * pred_steps
                    horizon_sq_sum += sq_for_case.sum(axis=(0, 2))
                    horizon_count += batch_size * channels
                    phase_index = np.arange(pred_steps) % error_cycle
                    phase_sums = sq_for_case.sum(axis=0)
                    phase_counts = np.full((pred_steps, channels), batch_size, dtype=np.float64)
                    np.add.at(phase_channel_sq_sum, phase_index, phase_sums)
                    np.add.at(phase_channel_count, phase_index, phase_counts)
                    inp_last = batch_x[:, :, -1].detach().float().cpu().numpy()
                    pred_last = outputs[:, :, -1].detach().float().cpu().numpy()
                    true_last = batch_y[:, :, -1].detach().float().cpu().numpy()
                    case_entries = [
                        (
                            float(sample_mse[j]),
                            int(i),
                            int(j),
                            inp_last[j].copy(),
                            pred_last[j].copy(),
                            true_last[j].copy(),
                        )
                        for j in range(len(sample_mse))
                    ]
                    remember_error_cases(high_error_cases, case_entries, True)
                    remember_error_cases(low_error_cases, case_entries, False)

                if stream_metrics:
                    diff = outputs - batch_y
                    abs_err_sum += diff.abs().sum().item()
                    sq_err_sum += diff.square().sum().item()
                    safe_true = torch.where(batch_y.abs() < 1e-5, torch.full_like(batch_y, 1e-5), batch_y)
                    ape_sum += (diff / safe_true).abs().sum().item()
                    spe_sum += (diff / safe_true).square().sum().item()
                    true_sum += batch_y.sum().item()
                    true_sq_sum += batch_y.square().sum().item()
                    total_count += diff.numel()
                else:
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                    preds.append(outputs)
                    trues.append(batch_y)

                if save_plots and plot_interval > 0 and i % plot_interval == 0:
                    inp = batch_x.detach().cpu().numpy()
                    if stream_metrics:
                        outputs_plot = outputs.detach().cpu().numpy()
                        batch_y_plot = batch_y.detach().cpu().numpy()
                    else:
                        outputs_plot = outputs
                        batch_y_plot = batch_y
                    gt = np.concatenate((inp[0, :, -1], batch_y_plot[0, :, -1]), axis=0)
                    pd_val = np.concatenate((inp[0, :, -1], outputs_plot[0, :, -1]), axis=0)
                    visual(gt, pd_val, os.path.join(folder_path, str(i) + '.pdf'))

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if stream_metrics:
            mae = abs_err_sum / max(total_count, 1)
            mse = sq_err_sum / max(total_count, 1)
            rmse = np.sqrt(mse)
            mape = ape_sum / max(total_count, 1)
            mspe = spe_sum / max(total_count, 1)
            true_var = true_sq_sum - (true_sum ** 2) / max(total_count, 1)
            rse = np.sqrt(sq_err_sum / max(true_var, 1e-12))
            corr = float('nan')
            print('Streaming evaluation enabled to reduce RAM usage.')
        else:
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
            trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
            mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        metrics_line = f'mse:{mse:.3f}, mae:{mae:.3f}'
        print(metrics_line)

        append_result_record(
            setting=setting,
            pred_len=self.args.pred_len,
            command=getattr(self.args, 'command', ''),
            metrics_line=metrics_line,
            result_path=getattr(self.args, 'result_path', 'result.txt'),
        )

        if save_cycle_diagnostics:
            core_model = self.model.module if hasattr(self.model, 'module') else self.model
            diag_dir = getattr(self.args, 'diagnostic_dir', 'diagnostics')
            if not os.path.isabs(diag_dir):
                diag_dir = os.path.join(os.getcwd(), diag_dir)
            os.makedirs(diag_dir, exist_ok=True)
            phase_arr = np.concatenate(diag_phase, axis=0) if diag_phase else np.empty((0,), dtype=np.float32)
            if diag_route_batches:
                route_batches = np.stack(diag_route_batches, axis=0)
                route_counts = np.asarray(diag_route_counts, dtype=np.float64)
                route_mean = (route_batches * route_counts[:, None]).sum(axis=0) / route_counts.sum()
            else:
                route_batches = np.empty((0, 0), dtype=np.float32)
                route_counts = np.empty((0,), dtype=np.float64)
                route_mean = np.empty((0,), dtype=np.float32)
            periods = np.asarray(getattr(core_model, 'period_bank', []), dtype=np.int64)
            diag_path = os.path.join(diag_dir, setting + '_diagnostics.npz')
            np.savez(
                diag_path,
                setting=setting,
                pred_len=self.args.pred_len,
                phase_shift=phase_arr,
                route_batches=route_batches,
                route_counts=route_counts,
                route_mean=route_mean,
                periods=periods,
            )
            print(f'Saved PACR diagnostics to {diag_path}')

        if save_error_analysis:
            err_dir = getattr(self.args, 'error_analysis_dir', 'diagnostics')
            if not os.path.isabs(err_dir):
                err_dir = os.path.join(os.getcwd(), err_dir)
            os.makedirs(err_dir, exist_ok=True)

            def pack_cases(cases):
                if not cases:
                    return (
                        np.empty((0,), dtype=np.float32),
                        np.empty((0,), dtype=np.int64),
                        np.empty((0,), dtype=np.int64),
                        np.empty((0, self.args.seq_len), dtype=np.float32),
                        np.empty((0, self.args.pred_len), dtype=np.float32),
                        np.empty((0, self.args.pred_len), dtype=np.float32),
                    )
                scores = np.asarray([c[0] for c in cases], dtype=np.float32)
                batches = np.asarray([c[1] for c in cases], dtype=np.int64)
                indices = np.asarray([c[2] for c in cases], dtype=np.int64)
                inputs = np.stack([c[3] for c in cases]).astype(np.float32)
                preds_case = np.stack([c[4] for c in cases]).astype(np.float32)
                trues_case = np.stack([c[5] for c in cases]).astype(np.float32)
                return scores, batches, indices, inputs, preds_case, trues_case

            hi_score, hi_batch, hi_index, hi_input, hi_pred, hi_true = pack_cases(high_error_cases)
            lo_score, lo_batch, lo_index, lo_input, lo_pred, lo_true = pack_cases(low_error_cases)
            if channel_sq_sum is None:
                channel_mse = np.empty((0,), dtype=np.float32)
                horizon_mse = np.empty((0,), dtype=np.float32)
                phase_channel_mse = np.empty((0, 0), dtype=np.float32)
            else:
                channel_mse = (channel_sq_sum / np.maximum(channel_count, 1.0)).astype(np.float32)
                horizon_mse = (horizon_sq_sum / np.maximum(horizon_count, 1.0)).astype(np.float32)
                phase_channel_mse = (
                    phase_channel_sq_sum / np.maximum(phase_channel_count, 1.0)
                ).astype(np.float32)
            err_path = os.path.join(err_dir, setting + '_error_analysis.npz')
            np.savez(
                err_path,
                setting=setting,
                pred_len=self.args.pred_len,
                error_cycle=error_cycle,
                sample_mse=np.concatenate(sample_mse_values, axis=0) if sample_mse_values else np.empty((0,), dtype=np.float32),
                sample_mae=np.concatenate(sample_mae_values, axis=0) if sample_mae_values else np.empty((0,), dtype=np.float32),
                channel_mse=channel_mse,
                horizon_mse=horizon_mse,
                phase_channel_mse=phase_channel_mse,
                high_score=hi_score,
                high_batch=hi_batch,
                high_index=hi_index,
                high_input=hi_input,
                high_pred=hi_pred,
                high_true=hi_true,
                low_score=lo_score,
                low_batch=lo_batch,
                low_index=lo_index,
                low_input=lo_input,
                low_pred=lo_pred,
                low_true=lo_true,
            )
            print(f'Saved PACR error analysis to {err_path}')

        return mse, mae
