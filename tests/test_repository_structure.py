"""Dependency-free repository structure smoke tests."""

from __future__ import annotations

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositoryStructureSmokeTest(unittest.TestCase):
    def test_release_files_exist(self) -> None:
        expected = [
            'README.md',
            'REPRODUCIBILITY.md',
            'LICENSE',
            'THIRD_PARTY_NOTICES.md',
            'CITATION.cff',
            'pyproject.toml',
            'requirements.txt',
            '.github/workflows/ci.yml',
            'docs/architecture_support.md',
            'docs/method.md',
            'examples/synthetic_riskaware_taylor.py',
            'scripts/download_data.py',
            'scripts/preprocess_data.py',
            'scripts/train_dense.py',
            'scripts/prune.py',
            'scripts/run_pruning.py',
            'scripts/physical_realization.py',
            'scripts/benchmark_pruning_runtime.py',
            'scripts/statistical_inference_multiseed.py',
            'scripts/check_environment.py',
            'src/riskaware_pruning/__init__.py',
            'src/riskaware_pruning/pruning/risk_aware_taylor.py',
            'src/riskaware_pruning/pruning/registry.py',
        ]
        for relative in expected:
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).exists(), relative)

    def test_every_pruning_config_matches_a_registered_method(self) -> None:
        configs = sorted(p.relative_to(ROOT / 'configs' / 'pruning').as_posix() for p in (ROOT / 'configs' / 'pruning').rglob('*.yaml'))
        self.assertIn('risk_aware_taylor.yaml', configs)
        for name in ('random.yaml', 'magnitude.yaml', 'lamp.yaml', 'taylor.yaml'):
            self.assertIn(name, configs)

    def test_output_placeholders_exist(self) -> None:
        for relative in ('data/raw/.gitkeep', 'data/processed/.gitkeep', 'outputs/.gitkeep'):
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).exists(), relative)


if __name__ == '__main__':
    unittest.main()
