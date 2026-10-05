"""CLI smoke tests that only exercise argparse --help, one test per script."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Optional extras some scripts import at module level (see pyproject.toml).
OPTIONAL_MODULES = ('matplotlib', 'scipy', 'codecarbon', 'torch_pruning', 'yfinance')

SCRIPTS = sorted(
    str(path.relative_to(ROOT)) for pattern in ('scripts/*.py', 'examples/*.py') for path in ROOT.glob(pattern)
)


def test_scripts_are_discovered() -> None:
    assert len(SCRIPTS) > 10


@pytest.mark.parametrize('script', SCRIPTS)
def test_script_parses_help(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, script, '--help'],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    missing = [m for m in OPTIONAL_MODULES if f"No module named '{m}'" in completed.stderr]
    if completed.returncode != 0 and missing:
        pytest.skip(f'{script} needs optional dependency {missing[0]}')
    assert completed.returncode == 0, completed.stderr
    assert 'usage:' in completed.stdout
