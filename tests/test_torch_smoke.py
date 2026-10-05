"""Smoke tests for torch-backed training, metrics, and benchmarks."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(TORCH_AVAILABLE, 'torch is required')
class TorchBackedSmokeTest(unittest.TestCase):
    def test_model_registry_instantiates_tslib_placeholder_when_tslib_missing(self) -> None:
        from riskaware_pruning.models.registry import available_models, build_model

        self.assertIn('timesnet', available_models())
        self.assertIn('stockmixer', available_models())
        self.assertIn('lstm', available_models())
        model = build_model('timesnet', {'name': 'timesnet', 'input_dim': 3, 'output_dim': 1, 'lookback': 4})
        self.assertEqual(model.model_name, 'timesnet')
        self.assertTrue(hasattr(model, 'backbone'))

    def test_lstm_forward_supports_60_step_lookback(self) -> None:
        import torch

        from riskaware_pruning.models.registry import build_model

        model = build_model(
            'lstm',
            {
                'name': 'lstm',
                'input_dim': 6,
                'lookback': 60,
                'prediction_length': 5,
                'output_dim': 1,
                'hidden_dim': 16,
                'num_layers': 2,
                'dropout': 0.1,
                'aggregate_output': 'sum',
                'aggregate_steps': 5,
                'target_feature_index': 5,
            },
        )
        batch = {
            'x': torch.randn(3, 60, 6),
            'y': torch.randn(3, 5, 6),
        }
        output = model(batch)
        self.assertEqual(tuple(output.shape), (3, 1))
        self.assertEqual(tuple(model.loss_target(batch).shape), (3, 1))

    def test_stockmixer_forward_supports_60_step_lookback(self) -> None:
        import torch

        from riskaware_pruning.models.registry import build_model

        model = build_model(
            'stockmixer',
            {
                'name': 'stockmixer',
                'input_dim': 6,
                'lookback': 60,
                'prediction_length': 5,
                'output_dim': 1,
                'hidden_dim': 16,
                'temporal_hidden_dim': 24,
                'mixer_hidden_dim': 24,
                'head_hidden_dim': 24,
                'num_blocks': 2,
                'dropout': 0.1,
                'aggregate_output': 'sum',
                'aggregate_steps': 5,
                'target_feature_index': 5,
            },
        )
        batch = {
            'x': torch.randn(3, 60, 6),
            'y': torch.randn(3, 5, 6),
        }
        output = model(batch)
        self.assertEqual(tuple(output.shape), (3, 1))
        self.assertEqual(tuple(model.loss_target(batch).shape), (3, 1))

    def test_local_sequence_models_support_one_training_batch(self) -> None:
        import torch
        from torch.utils.data import DataLoader, Dataset

        from riskaware_pruning.models.registry import build_model
        from riskaware_pruning.training.losses import mse_loss
        from riskaware_pruning.training.trainer import _run_train_epoch

        class DictDataset(Dataset):
            def __len__(self) -> int:
                return 4

            def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
                generator = torch.Generator().manual_seed(index + 1)
                return {
                    'x': torch.randn(60, 6, generator=generator),
                    'y': torch.randn(5, 6, generator=generator),
                }

        loader = DataLoader(DictDataset(), batch_size=2)
        for model_name, extra_config in (
            ('lstm', {'hidden_dim': 16, 'num_layers': 2}),
            ('stockmixer', {'hidden_dim': 16, 'temporal_hidden_dim': 24, 'mixer_hidden_dim': 24, 'head_hidden_dim': 24, 'num_blocks': 2}),
        ):
            model = build_model(
                model_name,
                {
                    'name': model_name,
                    'input_dim': 6,
                    'lookback': 60,
                    'prediction_length': 5,
                    'output_dim': 1,
                    'dropout': 0.1,
                    'aggregate_output': 'sum',
                    'aggregate_steps': 5,
                    'target_feature_index': 5,
                    **extra_config,
                },
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss = _run_train_epoch(
                model,
                loader,
                optimizer,
                torch.device('cpu'),
                loss_fn=mse_loss,
                use_amp=False,
                scaler=None,
            )
            self.assertTrue(math.isfinite(loss))
            self.assertGreaterEqual(loss, 0.0)

    def test_one_batch_train_step_and_checkpoint_roundtrip(self) -> None:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset

        from riskaware_pruning.training.checkpointing import load_checkpoint, save_dense_checkpoint
        from riskaware_pruning.training.losses import mse_loss
        from riskaware_pruning.training.trainer import _run_train_epoch

        class DictDataset(Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
                return {'x': torch.ones(4, 3) * (index + 1), 'y': torch.ones(1)}

        class ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(3, 1)

            def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
                return self.linear(batch['x'][:, -1, :])

        model = ToyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = DataLoader(DictDataset(), batch_size=2)
        loss = _run_train_epoch(
            model,
            loader,
            optimizer,
            torch.device('cpu'),
            loss_fn=mse_loss,
            use_amp=False,
            scaler=None,
        )
        self.assertGreaterEqual(loss, 0.0)
        with TemporaryDirectory() as tmp_dir:
            checkpoint = save_dense_checkpoint(
                checkpoint_dir=tmp_dir,
                model=model,
                optimizer=optimizer,
                epoch=1,
                best_validation_metric=loss,
                model_config={'name': 'toy'},
                run_config={'data': {'dataset_name': 'toy'}},
                metrics={'mse': loss},
                metadata={'feature_columns': ['a', 'b', 'rolling_volatility_20']},
            )
            payload = load_checkpoint(checkpoint)
            self.assertIn('model_state_dict', payload)
            self.assertEqual(payload['epoch'], 1)

    def test_metrics_and_latency_smoke(self) -> None:
        import torch
        from torch import nn

        from riskaware_pruning.evaluation.latency import _benchmark_fixed_batch_latency
        from riskaware_pruning.training.metrics import financial_metrics, mae, mse

        class ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(3, 1)

            def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
                return self.linear(batch['x'][:, -1, :])

        prediction = torch.tensor([[1.0], [2.0]])
        target = torch.tensor([[1.0], [1.0]])
        self.assertGreaterEqual(mse(prediction, target), 0.0)
        self.assertGreaterEqual(mae(prediction, target), 0.0)

        financial = financial_metrics(
            torch.tensor([[1.0], [-1.0], [-0.5], [2.0]]),
            torch.tensor([[0.5], [-0.25], [0.3], [-0.2]]),
        )
        self.assertAlmostEqual(financial['directional_accuracy'], 0.5)
        self.assertFalse(math.isnan(financial['strategy_sortino_ratio']))
        self.assertGreater(financial['strategy_max_drawdown'], 0.0)

        metrics = _benchmark_fixed_batch_latency(
            ToyModel(),
            {'x': torch.zeros(2, 4, 3), 'y': torch.zeros(2, 1)},
            device='cpu',
            warmup=1,
            repeats=2,
        )
        self.assertEqual(metrics['repeats'], 2)
        self.assertGreaterEqual(metrics['latency_mean_ms'], 0.0)

    def test_timemixer_forward_supports_60_step_lookback_when_tslib_available(self) -> None:
        import torch

        tslib_root = Path(os.environ.get('TSLIB_ROOT', 'external/Time-Series-Library')).resolve()
        if not tslib_root.exists():
            self.skipTest('Vendored TSLib checkout is unavailable')
        sys.path.insert(0, str(tslib_root))
        try:
            from riskaware_pruning.models.registry import build_model
            from riskaware_pruning.utils.config import load_yaml

            config = load_yaml('configs/model/timemixer.yaml')
            config = dict(config)
            config['input_dim'] = 10
            config['output_dim'] = 1
            model = build_model('timemixer', config)
            import_error = getattr(model, 'import_error', None)
            if import_error is not None:
                self.skipTest(f'TimeMixer import unavailable: {import_error}')
            batch = {
                'x': torch.randn(2, 60, 10),
                'y': torch.randn(2, 1, 10),
                'x_mark': torch.randn(2, 60, 3),
                'y_mark': torch.randn(2, 1, 3),
            }
            output = model(batch)
            self.assertEqual(tuple(output.shape), (2, 1))
        finally:
            try:
                sys.path.remove(str(tslib_root))
            except ValueError:
                pass

    def test_multipatchformer_forward_supports_60_step_lookback_when_tslib_available(self) -> None:
        import torch

        tslib_root = Path(os.environ.get('TSLIB_ROOT', 'external/Time-Series-Library')).resolve()
        if not tslib_root.exists():
            self.skipTest('Vendored TSLib checkout is unavailable')
        sys.path.insert(0, str(tslib_root))
        try:
            from riskaware_pruning.models.registry import build_model
            from riskaware_pruning.utils.config import load_yaml

            config = load_yaml('configs/model/multipatchformer.yaml')
            config = dict(config)
            config['input_dim'] = 10
            config['output_dim'] = 1
            model = build_model('multipatchformer', config)
            import_error = getattr(model, 'import_error', None)
            if import_error is not None:
                self.skipTest(f'MultiPatchFormer import unavailable: {import_error}')
            batch = {
                'x': torch.randn(2, 60, 10),
                'y': torch.randn(2, 49, 10),
                'x_mark': torch.randn(2, 60, 3),
                'y_mark': torch.randn(2, 49, 3),
            }
            output = model(batch)
            self.assertEqual(tuple(output.shape), (2, 1))
        finally:
            try:
                sys.path.remove(str(tslib_root))
            except ValueError:
                pass


    def test_informer_forward_supports_single_step_decoder_when_tslib_available(self) -> None:
        import torch

        tslib_root = Path(os.environ.get('TSLIB_ROOT', 'external/Time-Series-Library')).resolve()
        if not tslib_root.exists():
            self.skipTest('Vendored TSLib checkout is unavailable')
        sys.path.insert(0, str(tslib_root))
        try:
            from riskaware_pruning.models.registry import build_model
            from riskaware_pruning.utils.config import load_yaml

            config = load_yaml('configs/model/informer.yaml')
            config = dict(config)
            config['input_dim'] = 10
            config['output_dim'] = 1
            model = build_model('informer', config)
            import_error = getattr(model, 'import_error', None)
            if import_error is not None:
                self.skipTest(f'Informer import unavailable: {import_error}')
            batch = {
                'x': torch.randn(2, 60, 10),
                'y': torch.randn(2, 1, 10),
                'x_mark': torch.randn(2, 60, 3),
                'y_mark': torch.randn(2, 1, 3),
            }
            output = model(batch)
            self.assertEqual(tuple(output.shape), (2, 1))
        finally:
            try:
                sys.path.remove(str(tslib_root))
            except ValueError:
                pass

    def test_energy_benchmark_smoke_with_mocked_codecarbon(self) -> None:
        import torch
        from torch import nn

        import riskaware_pruning.evaluation.energy as energy

        class ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(3, 1)

            def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
                return self.linear(batch['x'][:, -1, :])

        class FakeTracker:
            final_emissions_data = types.SimpleNamespace(energy_consumed=0.0, duration=0.0)

            def __init__(self, *args, **kwargs) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self) -> float:
                return 0.0

        fake_codecarbon = types.SimpleNamespace(EmissionsTracker=FakeTracker)
        batch = {'x': torch.zeros(2, 4, 3), 'y': torch.zeros(2, 1)}
        with patch.dict('sys.modules', {'codecarbon': fake_codecarbon}), \
            patch.object(energy, 'load_model_from_checkpoint', return_value=(ToyModel(), {'model_config': {'input_dim': 3, 'lookback': 4}})), \
            patch.object(energy, '_build_loader_or_batch', return_value=(batch, {'input_source': 'synthetic', 'split': 'test'})):
            metrics = energy.benchmark_checkpoint_energy('fake.pt', batch_size=2, num_batches=1, device='cpu')
        self.assertEqual(metrics['num_batches'], 1)
        self.assertEqual(metrics['co2_kg'], 0.0)


if __name__ == '__main__':
    unittest.main()
