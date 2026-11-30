"""Dependency-free repository structure smoke tests."""

from __future__ import annotations

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PKG = 'src/riskaware_pruning'


class RepositoryStructureSmokeTest(unittest.TestCase):
    def test_workflow_files_exist(self) -> None:
        expected = [
            'train_all_models.py',
            'run_pruning_from_checkpoints.py',
            'scripts/download_data.py',
            'scripts/preprocess_data.py',
            'scripts/prune.py',
            'scripts/physical_realization.py',
            'configs/experiment/default.yaml',
            'configs/pruning/risk_aware_taylor.yaml',
            f'{PKG}/pruning/risk_aware_taylor_v3.py',
            f'{PKG}/pruning/methods.py',
            f'{PKG}/pruning/groups.py',
            f'{PKG}/pruning/physical.py',
            f'{PKG}/evaluation/evaluate.py',
            f'{PKG}/training/metrics.py',
            'external/Time-Series-Library/LICENSE',
        ]
        for relative in expected:
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).exists(), relative)

    def test_output_placeholders_exist(self) -> None:
        for relative in ['data/raw/.gitkeep', 'data/processed/.gitkeep', 'outputs/.gitkeep']:
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).exists(), relative)


if __name__ == '__main__':
    unittest.main()
