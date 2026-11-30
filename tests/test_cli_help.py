"""CLI smoke tests that only exercise argparse --help."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Report builders without command-line options (they read existing outputs) are excluded.
ENTRYPOINTS = ['train_all_models.py', 'run_pruning_from_checkpoints.py'] + sorted(
    f'scripts/{path.name}' for path in (ROOT / 'scripts').glob('*.py') if 'argparse' in path.read_text()
)


class CLIHelpSmokeTest(unittest.TestCase):
    def test_entrypoints_parse_help(self) -> None:
        for script in ENTRYPOINTS:
            with self.subTest(script=script):
                completed = subprocess.run(
                    [sys.executable, script, '--help'],
                    cwd=ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
                self.assertIn('usage:', completed.stdout)


if __name__ == '__main__':
    unittest.main()
