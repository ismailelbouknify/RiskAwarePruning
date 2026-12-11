"""Result stores for the pruning pipeline.

Three outputs, written incrementally after every experiment:
- `outputs/all_model_results_pruning.csv`: the main comparison table. One row
  per (dataset, model, method); Dense is its own method row per model and all
  rows share one metric schema (no repeated `dense_*` columns).
- `outputs/raw/all_model_results_pruning_details.csv`: the full internal
  schema (dense-vs-pruned metrics, budget accounting, checkpoint paths) kept
  for debugging; never used for paper tables.
- `outputs/raw/{DATASET}_{MODEL}_raw.csv`: legacy compact rows upserted next to
  the Dense row, matching the training pipeline's style exactly. The training
  pipeline's `outputs/all_model_results.csv` is never touched.
"""

from __future__ import annotations

import csv
import fcntl
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Reuse the training pipeline's field list and value formatting so legacy raw
# rows are byte-for-byte compatible with the rows already on disk.
from riskaware_pruning.study import RESULT_FIELDNAMES, _format_value

DENSE_METHOD = 'Dense'

#: Optional per-method metadata columns; populated by RiskAwareTaylor (the
#: final unique-risk method) and the RiskAwareTaylorV1/V2 ablation rows, left
#: blank for Dense and every other method.
METHOD_METADATA_FIELDNAMES = [
    # Every pruning row (blank in archived results):
    'experiment_protocol',
    'pruning_device',
    'alpha',
    'beta',
    'gamma',
    'volatility_window',
    'stress_percentile',
    'lambda_stress',
    'lambda_downside',
    'calibration_batches',
    'score_type',
    'score_normalization',
    'stress_fraction',
    'downside_fraction',
    # RiskAwareTaylorV2 ablation only:
    'lambda_risk',
    'downside_quantile',
    'aggregation',
    'use_stress',
    'use_downside_tail',
    'use_pnl_downside',
    'k_position',
    'taylor_jaccard_overlap',
    'taylor_score_spearman',
    'pred_risk_spearman',
    'protected_mainly_by_risk',
    'protected_mainly_by_pred',
    # RiskAwareTaylor (final unique-risk method) only:
    'lambda_unique_risk',
    'orthogonalization',
    'pred_unique_risk_spearman',
    'taylor_riskaware_jaccard',
    'risk_protected_group_count',
    'predictive_protected_group_count',
    # AdaptiveRiskAwareTaylor only (validation-selected weights):
    'selected_alpha',
    'selected_lambda_risk',
    'selected_val_objective',
    'riskaware_point_val_objective',
    'riskaware_jaccard_overlap',
]

#: Main comparison CSV: one common metric schema for Dense and pruned rows.
MAIN_RESULT_FIELDNAMES = [
    'dataset',
    'model',
    'method',
    'seed',
    'pruning_rate',
    'device',
    'params',
    'mse',
    'mae',
    'directional_accuracy',
    'sortino_ratio',
    'max_drawdown',
    'latency_ms',
    'energy_kwh',
    'co2_kg',
    'achieved_group_sparsity',
    'achieved_parameter_sparsity',
    'structural_pruning_applied',
    'parameter_reduction',
    'status',
    'failure_reason',
    'skipped_reason',
    'note',
    *METHOD_METADATA_FIELDNAMES,
]

#: Internal details CSV: full dense-vs-pruned schema, for debugging only.
DETAIL_RESULT_FIELDNAMES = [
    'dataset',
    'model',
    'method',
    'seed',
    'pruning_rate',
    'target_sparsity',
    'mode',
    'device',
    'eval_split',
    'status',
    'failure_reason',
    'skipped_reason',
    'dense_consistency',
    'dense_mse',
    'dense_mae',
    'dense_directional_accuracy',
    'dense_sortino_ratio',
    'dense_max_drawdown',
    'pruned_mse',
    'pruned_mae',
    'pruned_directional_accuracy',
    'pruned_sortino_ratio',
    'pruned_max_drawdown',
    'latency_ms_dense',
    'latency_ms_pruned',
    'num_test_examples',
    'num_test_batches',
    'total_prunable_parameters',
    'target_parameter_budget',
    'selected_parameter_budget',
    'achieved_parameter_sparsity',
    'achieved_group_sparsity',
    'budget_error',
    'budget_error_fraction',
    'selected_group_count',
    'total_group_count',
    'structural_pruning_applied',
    'parameter_reduction',
    'parameters_before',
    'parameters_after',
    'energy_kwh_pruned',
    'co2_kg_pruned',
    'pruned_checkpoint_path',
    'note',
    *METHOD_METADATA_FIELDNAMES,
]

#: Fields identifying one logical pruning experiment; a rerun replaces its row.
PRUNING_ROW_KEY_FIELDS = ('dataset', 'model', 'method', 'pruning_rate', 'seed')
LEGACY_ROW_KEY_FIELDS = ('dataset', 'model', 'method', 'pruning_rate', 'seed', 'split')


def main_row_from_detail(detail_row: dict[str, Any]) -> dict[str, Any]:
    """Project one full detail row onto the main comparison schema."""
    return {
        'dataset': detail_row.get('dataset'),
        'model': detail_row.get('model'),
        'method': detail_row.get('method'),
        'seed': detail_row.get('seed'),
        'pruning_rate': detail_row.get('pruning_rate'),
        'device': detail_row.get('device'),
        'params': detail_row.get('parameters_after'),
        'mse': detail_row.get('pruned_mse'),
        'mae': detail_row.get('pruned_mae'),
        'directional_accuracy': detail_row.get('pruned_directional_accuracy'),
        'sortino_ratio': detail_row.get('pruned_sortino_ratio'),
        'max_drawdown': detail_row.get('pruned_max_drawdown'),
        'latency_ms': detail_row.get('latency_ms_pruned'),
        'energy_kwh': detail_row.get('energy_kwh_pruned'),
        'co2_kg': detail_row.get('co2_kg_pruned'),
        'achieved_group_sparsity': detail_row.get('achieved_group_sparsity'),
        'achieved_parameter_sparsity': detail_row.get('achieved_parameter_sparsity'),
        'structural_pruning_applied': detail_row.get('structural_pruning_applied'),
        'parameter_reduction': detail_row.get('parameter_reduction'),
        'status': detail_row.get('status'),
        'failure_reason': detail_row.get('failure_reason'),
        'skipped_reason': detail_row.get('skipped_reason'),
        'note': detail_row.get('note'),
        **{field: detail_row.get(field) for field in METHOD_METADATA_FIELDNAMES},
    }


@contextmanager
def _locked(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+', encoding='utf-8') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _row_key(row: dict[str, Any], key_fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_format_value(row.get(field)).strip() for field in key_fields)


def _read_rows(path: Path, fieldnames: list[str]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', newline='') as fh:
        return [{field: row.get(field) for field in fieldnames} for row in csv.DictReader(fh)]


def _write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.tmp')
    with tmp_path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_value(row.get(field)) for field in fieldnames})
    tmp_path.replace(path)


def _upsert(path: Path, fieldnames: list[str], key_fields: tuple[str, ...], new_rows: list[dict[str, Any]]) -> None:
    by_key: dict[tuple[str, ...], dict[str, Any]] = {}
    order: list[tuple[str, ...]] = []
    for row in (*_read_rows(path, fieldnames), *new_rows):
        normalized = {field: row.get(field) for field in fieldnames}
        key = _row_key(normalized, key_fields)
        if key not in by_key:
            order.append(key)
        by_key[key] = normalized
    _write_rows(path, fieldnames, [by_key[key] for key in order])


class PruningResultStore:
    """Crash-safe, lock-protected upsert store for pruning results."""

    def __init__(self, output_root: str | Path) -> None:
        self.output_root = Path(output_root)
        self.pruning_csv = self.output_root / 'all_model_results_pruning.csv'
        self.raw_dir = self.output_root / 'raw'
        self.details_csv = self.raw_dir / 'all_model_results_pruning_details.csv'
        self._lock_path = self.pruning_csv.with_suffix(f'{self.pruning_csv.suffix}.lock')

    def save(self, detail_row: dict[str, Any], legacy_row: dict[str, Any] | None = None) -> None:
        """Upsert one experiment: full row into the details CSV, its projection
        into the main comparison CSV, and (for completed runs) the legacy raw row."""
        with _locked(self._lock_path):
            _upsert(self.details_csv, DETAIL_RESULT_FIELDNAMES, PRUNING_ROW_KEY_FIELDS, [detail_row])
            _upsert(self.pruning_csv, MAIN_RESULT_FIELDNAMES, PRUNING_ROW_KEY_FIELDS, [main_row_from_detail(detail_row)])
            if legacy_row is not None:
                raw_csv = self.raw_dir / f"{legacy_row['dataset']}_{legacy_row['model']}_raw.csv"
                _upsert(raw_csv, RESULT_FIELDNAMES, LEGACY_ROW_KEY_FIELDS, [legacy_row])

    def save_main(self, row: dict[str, Any]) -> None:
        """Upsert one row already in the main schema (used for Dense rows)."""
        with _locked(self._lock_path):
            _upsert(self.pruning_csv, MAIN_RESULT_FIELDNAMES, PRUNING_ROW_KEY_FIELDS, [row])

    def read_all(self) -> list[dict[str, Any]]:
        return _read_rows(self.pruning_csv, MAIN_RESULT_FIELDNAMES)

    def register_pending(self, rows: list[dict[str, Any]]) -> int:
        """Insert 'pending' placeholder rows for experiments with no row yet.

        Experiments that already have a row (any status, e.g. from an earlier
        run) are left untouched; each experiment upserts its own row when it
        actually executes. Rows still 'pending' after a run mark work the
        process was killed before reaching (e.g. SLURM walltime, notebook
        kernel interrupt) -- without them a killed run is indistinguishable
        from a run that was never asked to do those experiments.
        """
        with _locked(self._lock_path):
            existing = {
                _row_key(row, PRUNING_ROW_KEY_FIELDS)
                for row in _read_rows(self.pruning_csv, MAIN_RESULT_FIELDNAMES)
            }
            missing = [row for row in rows if _row_key(row, PRUNING_ROW_KEY_FIELDS) not in existing]
            if missing:
                _upsert(self.pruning_csv, MAIN_RESULT_FIELDNAMES, PRUNING_ROW_KEY_FIELDS, missing)
            return len(missing)

    def fail_pending(self, dataset: str, model: str, reason: str) -> int:
        """Mark still-'pending' rows for one (dataset, model) as failed."""
        with _locked(self._lock_path):
            rows = _read_rows(self.pruning_csv, MAIN_RESULT_FIELDNAMES)
            changed = 0
            for row in rows:
                if (
                    row.get('dataset') == dataset
                    and row.get('model') == model
                    and (row.get('status') or '').strip() == 'pending'
                ):
                    row['status'] = 'failed'
                    row['failure_reason'] = reason
                    changed += 1
            if changed:
                _write_rows(self.pruning_csv, MAIN_RESULT_FIELDNAMES, rows)
            return changed

    def status_counts(self, keys: set[tuple[str, ...]]) -> dict[str, int]:
        """Count rows by status among the experiments identified by `keys`."""
        counts: dict[str, int] = {}
        for row in self.read_all():
            if pruning_row_key(row) in keys:
                status = (row.get('status') or 'missing').strip()
                counts[status] = counts.get(status, 0) + 1
        return counts


def pruning_row_key(row: dict[str, Any]) -> tuple[str, ...]:
    """Normalized identity key of one pruning experiment row."""
    return _row_key(row, PRUNING_ROW_KEY_FIELDS)
