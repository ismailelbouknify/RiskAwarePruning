#!/usr/bin/env python
"""Regenerate pruning reports from `outputs/all_model_results_pruning.csv`.

Writes, under `outputs/reports/`: the paper comparison table
(`pruning_comparison.csv` / `.md` / `.tex`, one model block with Dense first
then each pruning method) plus `pruning_completeness.csv`,
`pruning_skipped.csv`, `pruning_failed.csv`, and `pruning_summary.csv`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_root', default='outputs')
    args = parser.parse_args()

    from riskaware_pruning.pruning.report import generate_pruning_reports

    for name, path in generate_pruning_reports(args.output_root).items():
        print(f'Report ({name}): {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
