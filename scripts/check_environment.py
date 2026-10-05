#!/usr/bin/env python
"""Check whether the active environment can run this repository."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT / 'src', PROJECT_ROOT / 'external' / 'Time-Series-Library'):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

REQUIRED_MODULES: dict[str, str] = {
    'numpy': 'numpy',
    'pandas': 'pandas',
    'PyYAML': 'yaml',
    'torch': 'torch',
    'yfinance': 'yfinance',
    'codecarbon': 'codecarbon',
    'tqdm': 'tqdm',
    'riskaware_pruning': 'riskaware_pruning',
}

TSLIB_CLASSES = [
    'models.TimeMixer.Model',
    'models.TimesNet.Model',
    'models.Informer.Model',
    'models.MultiPatchFormer.Model',
    'models.TemporalFusionTransformer.Model',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Print machine-readable JSON.')
    parser.add_argument('--skip_tslib', action='store_true', help='Skip TSLib class import checks.')
    parser.add_argument('--required_python', default='3.11', help='Required major.minor Python version.')
    return parser.parse_args()


def _check_python(required: str) -> dict[str, Any]:
    expected = tuple(int(part) for part in required.split('.', maxsplit=1))
    actual = (sys.version_info.major, sys.version_info.minor)
    return {
        'name': 'python',
        'required': required,
        'actual': f'{actual[0]}.{actual[1]}.{sys.version_info.micro}',
        'ok': actual == expected,
        'message': 'ok' if actual == expected else f'expected Python {required}.x',
    }


def _check_module(package_name: str, module_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return {'name': package_name, 'module': module_name, 'ok': False, 'message': 'not importable'}
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - environment report should keep going.
        return {'name': package_name, 'module': module_name, 'ok': False, 'message': f'{type(exc).__name__}: {exc}'}
    version = getattr(module, '__version__', None)
    return {'name': package_name, 'module': module_name, 'ok': True, 'version': version, 'message': 'ok'}


def _check_tslib_class(class_path: str) -> dict[str, Any]:
    module_name, class_name = class_path.rsplit('.', 1)
    try:
        module = importlib.import_module(module_name)
        getattr(module, class_name)
    except Exception as exc:  # noqa: BLE001 - environment report should keep going.
        return {'name': class_path, 'ok': False, 'message': f'{type(exc).__name__}: {exc}'}
    return {'name': class_path, 'ok': True, 'message': 'ok'}


def run_checks(skip_tslib: bool, required_python: str) -> dict[str, Any]:
    checks: dict[str, Any] = {
        'project_root': str(PROJECT_ROOT),
        'python': _check_python(required_python),
        'dependencies': [_check_module(package, module) for package, module in REQUIRED_MODULES.items()],
        'tslib_path_exists': (PROJECT_ROOT / 'external' / 'Time-Series-Library').exists(),
        'tslib': [],
    }
    if not skip_tslib:
        checks['tslib'] = [_check_tslib_class(class_path) for class_path in TSLIB_CLASSES]
    checks['ok'] = (
        checks['python']['ok']
        and all(item['ok'] for item in checks['dependencies'])
        and (skip_tslib or all(item['ok'] for item in checks['tslib']))
    )
    return checks


def _print_human(checks: dict[str, Any]) -> None:
    python = checks['python']
    print(f"python: {'OK' if python['ok'] else 'FAIL'} actual={python['actual']} required={python['required']} ({python['message']})")
    for item in checks['dependencies']:
        version = f" version={item['version']}" if item.get('version') else ''
        print(f"dependency {item['name']}: {'OK' if item['ok'] else 'FAIL'}{version} ({item['message']})")
    print(f"external/Time-Series-Library exists: {checks['tslib_path_exists']}")
    for item in checks['tslib']:
        print(f"TSLib {item['name']}: {'OK' if item['ok'] else 'FAIL'} ({item['message']})")
    print(f"overall: {'OK' if checks['ok'] else 'FAIL'}")


def main() -> None:
    args = parse_args()
    checks = run_checks(skip_tslib=args.skip_tslib, required_python=args.required_python)
    if args.json:
        print(json.dumps(checks, indent=2, sort_keys=True))
    else:
        _print_human(checks)
    raise SystemExit(0 if checks['ok'] else 1)


if __name__ == '__main__':
    main()
