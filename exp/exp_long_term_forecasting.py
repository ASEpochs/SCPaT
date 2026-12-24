from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.metrics import metric
from utils.tools import adjust_learning_rate


class Exp_Long_Term_Forecast(Exp_Basic):
    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_gpu and self.args.use_multi_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _forward_batch(self, batch, training=False):
        x, y, x_mark, y_mark = [value.float().to(self.device, non_blocking=True) for value in batch]
        prediction, auxiliary = self.model(x, is_training=training)
        first = -1 if self.args.features == 'MS' else 0
        prediction = prediction[:, -self.args.pred_len:, first:]
        truth = y[:, -self.args.pred_len:, first:]
        if prediction.shape != truth.shape:
            raise ValueError(f'prediction shape {prediction.shape} differs from target shape {truth.shape}')
        return prediction, truth, auxiliary.mean()

    def _autocast(self):
        return torch.autocast(device_type='cuda', dtype=torch.float16) if self.args.use_amp and self.device.type == 'cuda' else nullcontext()

    def vali(self, vali_data, vali_loader, criterion=None):
        previous = self.model.training
        self.model.eval()
        squared_error, count = 0., 0
        with torch.no_grad():
            for batch in vali_loader:
                with self._autocast():
                    prediction, truth, _ = self._forward_batch(batch)
                difference = prediction.float() - truth.float()
                squared_error += difference.square().sum().item()
                count += truth.numel()
        self.model.train(previous)
        if not count:
            raise ValueError('validation split contains no forecasting windows')
        return squared_error / count

    def train(self, setting):
        _, train_loader = self._get_data('train')
        validation_data, validation_loader = self._get_data('val')
        if len(train_loader) == 0:
            raise ValueError('training split contains no complete batch')
        directory = Path(self.args.checkpoints) / setting
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / 'checkpoint.pth'
        optimizer = self._select_optimizer()
        scaler = torch.amp.GradScaler('cuda', enabled=self.args.use_amp and self.device.type == 'cuda')
        best_loss, stale_epochs = float('inf'), 0
        for epoch in range(self.args.train_epochs):
            self.model.train()
            total_loss, samples = 0., 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    prediction, truth, auxiliary = self._forward_batch(batch, training=True)
                    loss = (prediction.float() - truth.float()).square().mean() + .05 * auxiliary
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                scaler.scale(loss).backward()
                if self.args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * truth.shape[0]
                samples += truth.shape[0]
            validation_loss = self.vali(validation_data, validation_loader)
            if not np.isfinite(validation_loss):
                raise FloatingPointError('nonfinite validation loss')
            print(f'Epoch {epoch + 1} Train {total_loss / samples:.7f} Validation {validation_loss:.7f}')
            if validation_loss < best_loss:
                best_loss, stale_epochs = validation_loss, 0
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(self.model.state_dict(), temporary)
                temporary.replace(checkpoint)
            else:
                stale_epochs += 1
            if stale_epochs >= self.args.patience:
                break
            adjust_learning_rate(optimizer, epoch + 1, self.args)
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        return self.model

    def test(self, setting, test=0):
        dataset, loader = self._get_data('test')
        if test:
            checkpoint = Path(self.args.checkpoints) / setting / 'checkpoint.pth'
            self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model.eval()
        predictions, truths = [], []
        with torch.no_grad():
            for batch in loader:
                with self._autocast():
                    prediction, truth, _ = self._forward_batch(batch)
                prediction, truth = prediction.float().cpu().numpy(), truth.float().cpu().numpy()
                if self.args.inverse and dataset.scale:
                    first = -1 if self.args.features == 'MS' else 0
                    mean, scale = dataset.scaler.mean_[first:], dataset.scaler.scale_[first:]
                    prediction, truth = prediction * scale + mean, truth * scale + mean
                predictions.append(prediction)
                truths.append(truth)
        if not predictions:
            raise ValueError('test split contains no forecasting windows')
        predictions, truths = np.concatenate(predictions), np.concatenate(truths)
        mae, mse, rmse, mape, mspe = metric(predictions, truths)
        print(f'MSE {mse:.7f} MAE {mae:.7f}')
        directory = Path('results') / setting
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / 'pred.npy', predictions)
        np.save(directory / 'true.npy', truths)
        np.save(directory / 'metrics.npy', np.asarray([mae, mse, rmse, mape, mspe]))
        return mse, mae
