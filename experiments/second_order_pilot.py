"""Prepare and manage the second-order DF-SSQP step-coefficient pilot.

Preparation never evaluates a loss or starts an optimizer worker:
    python -m experiments.second_order_pilot --output runs/<pilot>
    python -m experiments.second_order_pilot --output runs/<floor1_pilot> --hessian-lower 1
    python -m experiments.second_order_pilot --validate runs/<pilot>

Only an explicit launch/work command begins the frozen experiment:
    python -m experiments.second_order_pilot --launch runs/<pilot> --workers 4
    python -m experiments.second_order_pilot --report runs/<pilot>
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import config
from algorithms import df_ssqp_second_order as algorithm
from experiments import averaging_pilot, run, second_order
from experiments.pilot import public_config, settings

ROOT = Path(__file__).resolve().parents[1]
MODES = ('AI', 'ZI')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints():
    """Pin both the native runner inputs and the reused preparation/queue code."""
    files = ('config.py', 'experiments/second_order_pilot.py',
             'experiments/averaging_pilot.py', 'experiments/pilot.py')
    return {**second_order.fingerprints(), **{name: digest(ROOT / name) for name in files}}


def budget(steps, points, panel):
    result = {'optimization_fits': 4 * steps,
              'evaluation_fits': len(points) * len(panel),
              'inference_fits': 4}
    return {**result, 'total_fits': sum(result.values())}


def _validate_design(coefficients, steps, points, seeds, panel, base):
    if (not coefficients or len(coefficients) != len(set(coefficients))
            or any(not np.isfinite(c) or c <= 0 for c in coefficients)):
        raise ValueError('Step coefficients must be distinct, finite and positive.')
    if (type(steps) is not int or steps < 1 or not points
            or points != sorted(set(points)) or points[0] != 0 or points[-1] != steps
            or any(type(k) is not int for k in points)):
        raise ValueError('Evaluation checkpoints must increase from zero to the horizon.')
    for values in (seeds, panel):
        if (not values or len(values) != len(set(values))
                or any(type(s) is not int or s < 0 or s >= 2**32 for s in values)):
            raise ValueError('Pilot seed lists must contain distinct nonnegative integers below 2**32.')
    if (set(seeds) & set(panel) or set(seeds) & set(base['outer_seeds'])
            or set(panel) & set(base['evaluation_seeds'])):
        raise ValueError('Pilot seed lists must be separate from each other and the corresponding main seeds.')
    if (base['iota2'] != 1 or base['probe_main_coefficient'] != 0.1
            or (base['p1'], base['p2'], base['p3']) != (.751, .501, .25)
            or base['psi'] != 0):
        raise ValueError('The step pilot must preserve the agreed averaging, probe and exponent settings.')


def _case_folder(coefficient, mode, seed):
    return f'iota1_{coefficient:g}/{mode}_{seed}'


def _case_config(base, coefficient, mode, seed, steps, points, panel):
    return {**base, 'iota1': coefficient,
            'iota3': base['probe_main_coefficient'] / np.sqrt(base['dimension']),
            'modes': [mode], 'outer_seeds': [seed], 'sqp_steps': steps,
            'evaluation_seeds': panel, 'evaluation_steps': points,
            'experiment_name': _case_folder(coefficient, mode, seed)}


def _json_config(values):
    # Tuples and NumPy scalars have exactly the same meaning after the native
    # settings file has been serialized to JSON.
    return json.loads(json.dumps(values, default=run.json_value, allow_nan=False))


def _command(child):
    return [sys.executable, '-u', '-m', 'experiments.second_order', '--resume', str(child)]


def prepare(folder, *, hessian_lower=algorithm.HESSIAN_LOWER):
    """Freeze one native child per coefficient, mode and seed, with zero fits."""
    base = _json_config(public_config())
    coefficients = list(config.second_order_pilot_iota1s)
    steps = config.second_order_pilot_steps
    points = list(config.second_order_pilot_evaluation_steps)
    seeds, panel = list(config.pilot_run_seeds), list(config.pilot_evaluation_seeds)
    _validate_design(coefficients, steps, points, seeds, panel, base)
    hessian_bounds = second_order.bounds(hessian_lower, algorithm.HESSIAN_UPPER)
    run.check_data_settings()
    native_hashes = second_order.fingerprints()
    source_hashes = fingerprints()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout)

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    cases = []
    expected_budget = budget(steps, points, panel)
    try:
        for seed in seeds:
            for coefficient in coefficients:
                for mode in MODES:
                    relative = _case_folder(coefficient, mode, seed)
                    child_config = _case_config(base, coefficient, mode, seed, steps, points, panel)
                    with settings(**child_config):
                        child = second_order.prepare(folder / relative,
                            hessian_lower=hessian_bounds['lower'], hessian_upper=hessian_bounds['upper'])
                    if (read(child / 'budget.json') != expected_budget
                            or read(child / 'status.json') != {'state': 'prepared', 'pid': None, 'k': 0}):
                        raise ValueError(f'Native preparation did not produce the expected fresh case: {child}')
                    cases.append({'folder': relative, 'coefficient': coefficient,
                                  'mode': mode, 'outer_seed': seed,
                                  'settings_sha256': digest(child / 'settings.json'),
                                  'budget': expected_budget, 'command': _command(child)})
        totals = {key: len(cases) * count for key, count in expected_budget.items()}
        run.save_json(folder / 'protocol.json', {
            'study': 'second_order_step_pilot', 'varied_parameter': 'iota1',
            'steps': steps, 'coefficients': coefficients, 'modes': MODES,
            'seeds': seeds, 'evaluation_seeds': panel, 'evaluation_steps': points,
            'config': base, 'cases': cases, 'budget': totals,
            'iota2': base['iota2'], 'iota3': base['probe_main_coefficient'] / np.sqrt(base['dimension']),
            'hessian_lower': hessian_bounds['lower'], 'hessian_upper': hessian_bounds['upper'],
            'initial_state': algorithm.initialize(), 'all_fresh': True, 'inherited_fits': 0,
            'test_data_accessed': False, 'git_commit': revision, 'git_dirty': dirty,
            'runtime': run.runtime(), 'runner_sha256': native_hashes, 'source_sha256': source_hashes,
            'note': ('Four fits per update; final inference uses four extra fits at the final w. '
                     'Report all completed evaluation panels and failed runs. Review feasibility, '
                     'merit/ratio collapse, actual updates and Hessian safeguards along with MSE. '
                     'Early checkpoints are diagnostics only; no early pruning or automatic tuning. '
                     'Inference snapshots are algorithm estimates, not established coverage.')})
        run.save_json(folder / 'budget.json', totals)
        run.save_json(folder / 'status.json', {'state': 'prepared', 'pid': None})
        validate(folder, fresh=True)
    except Exception as error:
        run.save_json(folder / 'status.json', {'state': 'preparation_failed', 'pid': None,
                                              'error': str(error)})
        raise
    return folder


def validate(folder, *, fresh=False, current_inputs=True):
    """Verify the frozen case grid, settings, commands and budgets before dispatch."""
    folder = Path(folder).resolve()
    protocol = read(folder / 'protocol.json')
    if protocol['study'] != 'second_order_step_pilot' or protocol['modes'] != list(MODES):
        raise ValueError('Not the second-order step pilot.')
    if (not protocol['all_fresh'] or protocol['inherited_fits'] != 0
            or protocol['test_data_accessed']):
        raise ValueError('Unexpected inherited fits or test-period access.')
    if current_inputs and (protocol['source_sha256'] != fingerprints()
                           or protocol['runner_sha256'] != second_order.fingerprints()
                           or protocol['runtime'] != run.runtime()):
        raise ValueError('Frozen source, data or runtime changed.')
    base = protocol['config']
    coefficients, steps = protocol['coefficients'], protocol['steps']
    points, seeds, panel = (protocol[key] for key in ('evaluation_steps', 'seeds', 'evaluation_seeds'))
    _validate_design(coefficients, steps, points, seeds, panel, base)
    if (coefficients != base['second_order_pilot_iota1s'] or steps != base['second_order_pilot_steps']
            or points != base['second_order_pilot_evaluation_steps'] or seeds != base['pilot_run_seeds']
            or panel != base['pilot_evaluation_seeds'] or protocol['iota2'] != base['iota2']
            or protocol['iota3'] != base['probe_main_coefficient'] / np.sqrt(base['dimension'])):
        raise ValueError('The frozen design does not match its configuration.')
    expected_bounds = {'lower': protocol['hessian_lower'], 'upper': protocol['hessian_upper']}
    if (expected_bounds != second_order.bounds(**expected_bounds)
            or expected_bounds['upper'] != algorithm.HESSIAN_UPPER):
        raise ValueError('Invalid frozen Hessian bounds.')
    if current_inputs:
        with settings(**base):
            initial_state = _json_config(algorithm.initialize())
        if protocol['initial_state'] != initial_state:
            raise ValueError('Frozen initialization changed.')
    expected = {(c, m, s) for c in coefficients for m in MODES for s in seeds}
    cases = protocol['cases']
    if len(cases) != len(expected) or {(c['coefficient'], c['mode'], c['outer_seed']) for c in cases} != expected:
        raise ValueError('Frozen case grid is incomplete or duplicated.')
    expected_budget = budget(steps, points, panel)
    totals = {key: len(cases) * count for key, count in expected_budget.items()}
    if protocol['budget'] != totals or read(folder / 'budget.json') != totals:
        raise ValueError('Pilot budget does not match the frozen design.')
    for case in cases:
        coefficient, mode, seed = (case[key] for key in ('coefficient', 'mode', 'outer_seed'))
        relative = _case_folder(coefficient, mode, seed)
        child = folder / relative
        if case['folder'] != relative or child.resolve() != child:
            raise ValueError('Unexpected child folder.')
        if current_inputs and case['command'] != _command(child):
            raise ValueError('Unexpected child execution command.')
        saved = read(child / 'settings.json')
        expected_config = _json_config(_case_config(base, coefficient, mode, seed, steps, points, panel))
        if (digest(child / 'settings.json') != case['settings_sha256']
                or saved['config'] != expected_config or saved['sha256'] != protocol['runner_sha256']
                or saved['runtime'] != protocol['runtime'] or saved['git_commit'] != protocol['git_commit']
                or saved['algorithm'] != 'second_order' or saved['second_probe'] != 'b_tilde=b'
                or saved['hessian_bounds'] != expected_bounds):
            raise ValueError(f'Frozen child settings changed: {child}')
        if case['budget'] != expected_budget or read(child / 'budget.json') != expected_budget:
            raise ValueError(f'Unexpected child budget: {child}')
        if fresh:
            status = read(child / 'status.json')
            if (status['state'] != 'prepared' or status['pid'] is not None
                    or set(p.name for p in child.iterdir()) != {'settings.json', 'budget.json', 'status.json'}):
                raise ValueError(f'Prepared case is not empty: {child}')
    if fresh and (read(folder / 'status.json') != {'state': 'prepared', 'pid': None}
                  or (folder / 'queue.lock').exists() or (folder / 'queue_events.jsonl').exists()):
        raise ValueError('Preparation started a queue unexpectedly.')
    return protocol


def report(folder):
    validate(folder, current_inputs=False)
    folder = Path(folder)
    result = averaging_pilot.report(folder)
    # CSV history views are atomically replaced by the native runner. Reading
    # them here cannot truncate a partial journal while a worker is writing it.
    rows = []
    protocol = read(folder / 'protocol.json')
    for case in result['cases']:
        target = folder / case['folder'] / f"{case['mode']}_{case['outer_seed']}"
        row = {key: case[key] for key in ('mode', 'coefficient', 'outer_seed', 'state')}
        path = target / 'history.csv'
        if path.exists():
            with path.open() as handle:
                history = list(csv.DictReader(handle))
            if history:
                row.update(history_k=int(history[-1]['k']),
                           max_feasibility=max(float(r['feasibility']) for r in history),
                           last_feasibility=float(history[-1]['feasibility']))
            updates = [r for r in history if int(r['k']) > 0]
            if updates:
                last = updates[-1]
                row.update(last_tau=float(last['tau']), last_nu=float(last['nu']),
                           last_s=float(last['s']), max_update_norm=max(float(r['update_norm']) for r in updates),
                           hessian_active_count=sum(r['hessian_active'] == 'True' for r in updates),
                           hessian_norm_capped_count=sum(r['hessian_norm_capped'] == 'True' for r in updates))
        final = target / 'inference' / f"{protocol['steps']}.json"
        if final.exists():
            snapshot = read(final)
            widths = np.asarray(snapshot['ci_upper']) - np.asarray(snapshot['ci_lower'])
            row.update(final_inference_k=snapshot['k'], mean_ci_width=float(widths.mean()),
                       max_ci_width=float(widths.max()))
        rows.append(row)
    run.write_csv(folder / 'diagnostics.csv', rows)
    return result


def work(folder, workers=4):
    validate(folder)
    averaging_pilot.work(Path(folder), workers)
    report(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ('output', 'validate', 'launch', 'work', 'report', 'pause', 'status'):
        group.add_argument('--' + action, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--hessian-lower', type=float, default=None,
                        help='Fixed reduced Hessian floor when preparing a new pilot.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    if args.hessian_lower is not None and not args.output:
        parser.error('--hessian-lower is only allowed for a new --output; resume uses frozen settings.')
    if args.output:
        lower = algorithm.HESSIAN_LOWER if args.hessian_lower is None else args.hessian_lower
        print(prepare(args.output, hessian_lower=lower))
    elif args.validate:
        protocol = validate(args.validate)
        print(json.dumps({'cases': len(protocol['cases']), 'budget': protocol['budget']}, indent=2))
    elif args.report:
        print(json.dumps(report(args.report)['selection'], indent=2))
    elif args.work:
        work(args.work.resolve(), args.workers)
    elif args.pause or args.status:
        folder = (args.pause or args.status).resolve()
        validate(folder, current_inputs=False)
        if args.pause:
            if not averaging_pilot.locked(folder / 'queue.lock'):
                parser.error('No active pilot queue to pause.')
            (folder / 'PAUSE').touch()
            print(f'Pause requested: {folder}')
        else:
            status = read(folder / 'status.json')
            status['process_active'] = averaging_pilot.locked(folder / 'queue.lock')
            print(json.dumps(status, indent=2))
    else:
        folder = args.launch.resolve()
        validate(folder)
        if averaging_pilot.locked(folder / 'queue.lock'):
            parser.error('A pilot queue is already active.')
        with (folder / 'queue.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.second_order_pilot',
                '--work', str(folder), '--workers', str(args.workers)], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Background queue {process.pid}; {folder}')


if __name__ == '__main__':
    main()
