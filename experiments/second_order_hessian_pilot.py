"""Fresh second-order curvature-floor diagnostic; no automatic follow-up.

python -m experiments.second_order_hessian_pilot --output runs/<pilot>
python -m experiments.second_order_hessian_pilot --validate runs/<pilot>
python -m experiments.second_order_hessian_pilot --launch runs/<pilot> --workers 8
python -m experiments.second_order_hessian_pilot --report runs/<pilot>
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import config
from algorithms import df_ssqp_second_order as algorithm
from experiments import averaging_pilot, run, second_order, second_order_pilot
from experiments.pilot import public_config, settings
from experiments.second_order_pilot import read, digest, budget, _json_config, _command

ROOT = Path(__file__).resolve().parents[1]
MODES = ('AI', 'ZI')
UPPER = 1e3


def fingerprints():
    """Freeze inputs as well as the reused runner and reporting helpers."""
    files = ('config.py', 'experiments/second_order_hessian_pilot.py',
             'experiments/second_order_pilot.py', 'experiments/averaging_pilot.py')
    return {**second_order.fingerprints(), **{f: digest(ROOT / f) for f in files}}


def _validate_design(floors, steps, points, seeds, panel, base):
    second_order_pilot._validate_design(floors, steps, points, seeds, panel, base)
    if any(f >= UPPER for f in floors):
        raise ValueError('Hessian floors must be below the fixed upper bound.')


def _case_folder(floor, mode, seed):
    return f'hessian_lower_{floor:g}/{mode}_{seed}'


def _case_config(base, floor, mode, seed, steps, points, panel):
    return {**base, 'iota1': 1.0,
            'iota3': base['probe_main_coefficient'] / np.sqrt(base['dimension']),
            'modes': [mode], 'outer_seeds': [seed], 'sqp_steps': steps,
            'evaluation_steps': points, 'evaluation_seeds': panel,
            'experiment_name': _case_folder(floor, mode, seed)}


def prepare(folder):
    """Prepare every fresh floor/mode/seed case without starting any fit."""
    base = _json_config(public_config())
    floors = list(config.second_order_hessian_lowers)
    steps = config.second_order_hessian_steps
    points = list(config.second_order_hessian_evaluation_steps)
    seeds, panel = list(config.pilot_run_seeds), list(config.pilot_evaluation_seeds)
    _validate_design(floors, steps, points, seeds, panel, base)
    run.check_data_settings()
    native_hashes, source_hashes = second_order.fingerprints(), fingerprints()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    cases, expected_budget = [], budget(steps, points, panel)
    try:
        for seed in seeds:
            for floor in floors:
                for mode in MODES:
                    relative = _case_folder(floor, mode, seed)
                    with settings(**_case_config(base, floor, mode, seed, steps, points, panel)):
                        child = second_order.prepare(folder / relative,
                            hessian_lower=floor, hessian_upper=UPPER)
                    if (read(child / 'budget.json') != expected_budget
                            or read(child / 'status.json') != {'state': 'prepared', 'pid': None, 'k': 0}):
                        raise ValueError(f'Not a fresh native case: {child}')
                    cases.append({'folder': relative, 'coefficient': floor, 'mode': mode,
                                  'outer_seed': seed, 'settings_sha256': digest(child / 'settings.json'),
                                  'budget': expected_budget, 'command': _command(child)})
        totals = {key: len(cases) * value for key, value in expected_budget.items()}
        run.save_json(folder / 'protocol.json', {
            'study': 'second_order_hessian_pilot', 'varied_parameter': 'hessian_lower',
            'diagnostic_only': True, 'coefficients_fixed': True,
            'steps': steps, 'coefficients': floors, 'modes': MODES,
            'seeds': seeds, 'evaluation_seeds': panel, 'evaluation_steps': points,
            'config': base, 'cases': cases, 'budget': totals, 'iota1': 1.0,
            'iota2': base['iota2'], 'iota3': base['probe_main_coefficient'] / np.sqrt(base['dimension']),
            'hessian_upper': UPPER, 'initial_state': algorithm.initialize(),
            'all_fresh': True, 'inherited_fits': 0, 'test_data_accessed': False,
            'git_commit': revision, 'git_dirty': dirty, 'runtime': run.runtime(),
            'runner_sha256': native_hashes, 'source_sha256': source_hashes,
            'note': ('Vary only the Hessian floor in the existing null-space safeguard. '
                     'Inspect early merit/ratio collapse, step size, actual movement, feasibility, '
                     'Hessian activity and validation MSE; no automatic selection or follow-up. '
                     'Terminal inference fits are recorded but intervals are not calibrated.')})
        run.save_json(folder / 'budget.json', totals)
        run.save_json(folder / 'status.json', {'state': 'prepared', 'pid': None})
        validate(folder, fresh=True)
    except Exception as error:
        run.save_json(folder / 'status.json', {'state': 'preparation_failed', 'pid': None,
                                              'error': str(error)})
        raise
    return folder


def validate(folder, *, fresh=False, current_inputs=True):
    """Check every frozen case and source fingerprint before worker dispatch."""
    folder = Path(folder).resolve()
    protocol = read(folder / 'protocol.json')
    if (protocol['study'] != 'second_order_hessian_pilot'
            or protocol['varied_parameter'] != 'hessian_lower'
            or protocol['modes'] != list(MODES) or not protocol['diagnostic_only']
            or not protocol['coefficients_fixed'] or not protocol['all_fresh']
            or protocol['inherited_fits'] != 0 or protocol['test_data_accessed']):
        raise ValueError('Not a fresh curvature-floor diagnostic.')
    if current_inputs and (protocol['source_sha256'] != fingerprints()
                           or protocol['runner_sha256'] != second_order.fingerprints()
                           or protocol['runtime'] != run.runtime()):
        raise ValueError('Frozen source, data or runtime changed.')
    base, floors, steps = (protocol[k] for k in ('config', 'coefficients', 'steps'))
    points, seeds, panel = (protocol[k] for k in ('evaluation_steps', 'seeds', 'evaluation_seeds'))
    _validate_design(floors, steps, points, seeds, panel, base)
    if (floors != base['second_order_hessian_lowers'] or steps != base['second_order_hessian_steps']
            or points != base['second_order_hessian_evaluation_steps'] or seeds != base['pilot_run_seeds']
            or panel != base['pilot_evaluation_seeds'] or protocol['hessian_upper'] != UPPER
            or protocol['iota1'] != 1.0 or protocol['iota2'] != base['iota2']
            or protocol['iota3'] != base['probe_main_coefficient'] / np.sqrt(base['dimension'])):
        raise ValueError('The configured diagnostic differs from the frozen design.')
    if current_inputs:
        with settings(**base):
            initial_state = _json_config(algorithm.initialize())
        if initial_state != protocol['initial_state']:
            raise ValueError('Frozen initialization changed.')
    expected = {(f, m, s) for f in floors for m in MODES for s in seeds}
    cases = protocol['cases']
    if len(cases) != len(expected) or {(c['coefficient'], c['mode'], c['outer_seed']) for c in cases} != expected:
        raise ValueError('Frozen case grid is incomplete or duplicated.')
    expected_budget = budget(steps, points, panel)
    totals = {key: len(cases) * value for key, value in expected_budget.items()}
    if protocol['budget'] != totals or read(folder / 'budget.json') != totals:
        raise ValueError('Frozen budget changed.')
    for case in cases:
        floor, mode, seed = (case[k] for k in ('coefficient', 'mode', 'outer_seed'))
        relative = _case_folder(floor, mode, seed)
        child = folder / relative
        if case['folder'] != relative or child.resolve() != child:
            raise ValueError('Unexpected child folder.')
        if current_inputs and case['command'] != _command(child):
            raise ValueError('Unexpected child execution command.')
        saved = read(child / 'settings.json')
        expected_config = _json_config(_case_config(base, floor, mode, seed, steps, points, panel))
        if (digest(child / 'settings.json') != case['settings_sha256']
                or saved['config'] != expected_config or saved['sha256'] != protocol['runner_sha256']
                or saved['runtime'] != protocol['runtime'] or saved['git_commit'] != protocol['git_commit']
                or saved['algorithm'] != 'second_order' or saved['second_probe'] != 'b_tilde=b'
                or saved['hessian_bounds'] != {'lower': floor, 'upper': UPPER}):
            raise ValueError(f'Frozen child settings changed: {child}')
        if case['budget'] != expected_budget or read(child / 'budget.json') != expected_budget:
            raise ValueError(f'Unexpected child budget: {child}')
        if fresh and (read(child / 'status.json') != {'state': 'prepared', 'pid': None, 'k': 0}
                      or {p.name for p in child.iterdir()} != {'settings.json', 'budget.json', 'status.json'}):
            raise ValueError(f'Prepared case is not empty: {child}')
    if fresh and (read(folder / 'status.json') != {'state': 'prepared', 'pid': None}
                  or (folder / 'queue.lock').exists() or (folder / 'queue_events.jsonl').exists()):
        raise ValueError('Preparation started a queue unexpectedly.')
    return protocol


def report(folder):
    """Read atomic reporting views only; preserve all failed/incomplete cases."""
    validate(folder, current_inputs=False)
    folder = Path(folder)
    result = averaging_pilot.report(folder)
    rows = []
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
                           last_s=float(last['s']), last_update_norm=float(last['update_norm']),
                           total_update_norm=sum(float(r['update_norm']) for r in updates),
                           max_update_norm=max(float(r['update_norm']) for r in updates),
                           max_direction_norm=max(float(r['direction_norm']) for r in updates),
                           first_nu_below_1e_minus_6=next((int(r['k']) for r in updates if float(r['nu']) < 1e-6), ''),
                           hessian_active_count=sum(r['hessian_active'] == 'True' for r in updates),
                           hessian_norm_capped_count=sum(r['hessian_norm_capped'] == 'True' for r in updates))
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
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    if args.output:
        print(prepare(args.output))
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
            process = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.second_order_hessian_pilot',
                '--work', str(folder), '--workers', str(args.workers)], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Background queue {process.pid}; {folder}')


if __name__ == '__main__':
    main()
