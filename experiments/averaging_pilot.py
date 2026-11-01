"""Fresh DF-SSQP averaging pilot, using the existing experiment runner.

python -m experiments.averaging_pilot --output runs/<pilot>
python -m experiments.averaging_pilot --launch runs/<pilot> --workers 4
python -m experiments.averaging_pilot --report runs/<pilot>
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

import config
from experiments import run as df_runner
from experiments.pilot import settings

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder, *, probe=False, main=False):
    """Freeze fresh cases, sharing native execution for pilots and fixed-probe main."""
    if main:
        if not probe:
            raise ValueError('The main option is for the fixed-probe experiment.')
        coefficients = [config.probe_main_coefficient]
        steps, points = config.probe_main_steps, list(config.probe_main_evaluation_steps)
        seeds, panel = list(config.outer_seeds), list(config.evaluation_seeds)
        if set(seeds) & set(config.pilot_run_seeds) or set(panel) & set(config.pilot_evaluation_seeds):
            raise ValueError('Main and pilot seed panels must be separate.')
    else:
        coefficients = list(config.probe_pilot_coefficients if probe else config.averaging_pilot_iota2s)
        steps = config.probe_pilot_steps if probe else config.averaging_pilot_steps
        points = list(config.probe_pilot_evaluation_steps if probe else config.averaging_pilot_evaluation_steps)
        seeds, panel = list(config.pilot_run_seeds), list(config.pilot_evaluation_seeds)
        if set(seeds) & set(config.outer_seeds) or set(panel) & set(config.evaluation_seeds):
            raise ValueError('Pilot and main seed panels must be separate.')
    parameter = 'iota3' if probe else 'iota2'
    if (not coefficients or len(set(coefficients)) != len(coefficients)
            or any(not np.isfinite(c) or c <= 0 for c in coefficients)):
        raise ValueError('Use distinct finite positive coefficients.')
    if type(steps) is not int or steps < 1 or points != sorted(set(points)):
        raise ValueError('Invalid horizon or reporting points.')
    if not points or points[0] != 0 or points[-1] != steps:
        raise ValueError('Reporting points must start at0 and end at the horizon.')
    if any(type(k) is not int or not 0 <= k <= steps for k in points):
        raise ValueError('Invalid reporting checkpoint.')
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    cases = []
    # Every coefficient/mode/run gets its own native campaign: failures stay isolated.
    for seed in seeds:
        for coefficient in coefficients:
            for mode in ('AI', 'ZI'):
                relative = Path(f'probe_{coefficient:g}' if probe else f'iota2_{coefficient:g}') / f'{mode}_{seed}'
                value = coefficient / np.sqrt(config.dimension) if probe else coefficient
                with settings(**{parameter: value}, modes=(mode,), outer_seeds=[seed],
                              evaluation_seeds=panel, sqp_steps=steps,
                              evaluation_steps=points, experiment_name=str(relative)):
                    child = df_runner.prepare(folder / relative)
                budget = {'optimization_fits': 2 * steps, 'evaluation_fits': len(panel) * len(points)}
                budget['total_fits'] = sum(budget.values())
                df_runner.save_json(child / 'budget.json', budget)
                df_runner.save_json(child / 'status.json', {'state': 'prepared', 'pid': None, 'k': 0})
                cases.append({'folder': str(relative), 'coefficient': coefficient,
                    'mode': mode, 'outer_seed': seed,
                    'iota3': float(value) if probe else config.iota3,
                    'settings_sha256': digest(child / 'settings.json'),
                    'budget': budget, 'command': [sys.executable, '-u', '-m', 'experiments.run',
                                                '--resume', str(child)]})
    total = {k: sum(c['budget'][k] for c in cases) for k in cases[0]['budget']}
    df_runner.save_json(folder / 'protocol.json', {
        'study': 'probe_main' if main else 'probe_pilot' if probe else 'averaging_pilot',
        'coefficients_fixed': main,
        'steps': steps, 'coefficients': coefficients, 'seeds': seeds,
        'evaluation_seeds': panel, 'evaluation_steps': points, 'cases': cases, 'budget': total,
        'iota1': config.iota1, 'iota2': config.iota2,
        ('baseline_iota3' if probe else 'iota3'): config.iota3,
        'varied_parameter': parameter,
        'coefficient_definition': ('b_k = coefficient / (sqrt(dimension) * (k+1)**p3)'
                                   if probe else 'beta_k = coefficient / (k+1)**p2'),
        'p1': config.p1, 'p2': config.p2, 'p3': config.p3,
        'all_fresh': True, 'inherited_fits': 0, 'test_data_accessed': False,
        'initial_state': df_runner.initialize(),
        'source_sha256': df_runner.fingerprints(), 'runtime': df_runner.runtime(),
        'preparation_sha256': digest(Path(__file__)),
        'note': ('Probe multiplier only; keep Rademacher coordinates and sqrt(dimension) scaling. '
                 'No probe or iterate projection. ' if probe else
                 'Literal beta schedule; no clipping or special initial update. ')
                + 'Inspect paired MSE, SE and feasibility; failed runs remain visible. '
                  'An endpoint winner triggers review of an additional decade, not an automatic launch.'})
    df_runner.save_json(folder / 'budget.json', total)
    df_runner.save_json(folder / 'status.json', {'state': 'prepared', 'pid': None})
    return folder


def report(folder):
    """Report complete panels, never disguise failed/incomplete cases as full candidates."""
    folder = Path(folder).resolve()
    protocol = read(folder / 'protocol.json')
    rows, states, panels = [], [], {}
    for case in protocol['cases']:
        child = folder / case['folder']
        if digest(child / 'settings.json') != case['settings_sha256']:
            raise ValueError(f'Frozen settings changed: {child}')
        status = read(child / 'status.json') if (child / 'status.json').exists() else {'state': 'prepared'}
        states.append({**case, 'state': status['state'], 'k': status.get('k', 0),
                       'error': status.get('error')})
        path = child / f"{case['mode']}_{case['outer_seed']}" / 'evaluations.csv'
        if not path.exists():
            continue
        with path.open() as f:
            for r in csv.DictReader(f):
                if r['panel_complete'] != 'True' or int(r['evaluation_fits']) != len(protocol['evaluation_seeds']):
                    continue
                value = (float(r['mean_mse']), float(r['feasibility']))
                if not np.isfinite(value).all() or value[1] < 0:
                    raise ValueError('Invalid reporting panel.')
                panels.setdefault((case['mode'], case['coefficient'], int(r['k'])), []).append(value)
    for (mode, coefficient, k), values in sorted(panels.items()):
        a = np.asarray(values)
        se = a.std(axis=0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else [None, None]
        rows.append({'mode': mode, 'coefficient': coefficient, 'k': k, 'runs': len(a),
            'mean_mse': float(a[:, 0].mean()), 'se_mse': float(se[0]) if se[0] is not None else '',
            'mean_feasibility': float(a[:, 1].mean()),
            'se_feasibility': float(se[1]) if se[1] is not None else ''})
    if rows:
        df_runner.write_csv(folder / 'summary.csv', rows)
    df_runner.save_json(folder / 'per_case.json', states)
    finished = all(c['state'] in ('completed', 'failed') for c in states)
    selection = {'all_cases_attempted_and_terminal': finished, 'methods': {}}
    for mode in ('AI', 'ZI'):
        candidates = []
        for coefficient in protocol['coefficients']:
            cases = [c for c in states if c['mode'] == mode and c['coefficient'] == coefficient]
            final = next((r for r in rows if r['mode'] == mode and r['coefficient'] == coefficient
                          and r['k'] == protocol['steps']), None)
            complete = all(c['state'] == 'completed' for c in cases) and final is not None and final['runs'] == len(protocol['seeds'])
            candidates.append({'coefficient': coefficient, 'complete': complete,
                'failed_runs': sum(c['state'] == 'failed' for c in cases), 'final': final})
        valid = [c for c in candidates if c['complete']]
        best = (min(valid, key=lambda c: c['final']['mean_mse'])['coefficient']
                if finished and valid and not protocol.get('coefficients_fixed', False) else None)
        selection['methods'][mode] = {'candidates': candidates,
            'lowest_mse_complete_coefficient': best,
            'note': ('Fixed coefficient: report results without further selection.'
                     if protocol.get('coefficients_fixed', False) else
                     'Provisional MSE screening only; inspect feasibility and paired uncertainty before adoption.')}
    df_runner.save_json(folder / 'selection.json', selection)
    return {'rows': rows, 'cases': states, 'selection': selection}


def locked(path):
    if not path.exists():
        return False
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def work(folder, workers=4):
    """Small queue of existing native runners; each failed run leaves others scheduled."""
    folder = Path(folder).resolve()
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be positive.')
    with (folder / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = read(folder / 'protocol.json')
        active, pending, stopping = [], [], False
        for case in protocol['cases']:
            child = folder / case['folder']
            if digest(child / 'settings.json') != case['settings_sha256']:
                raise ValueError('Frozen child settings changed.')
            status = read(child / 'status.json')
            if locked(child / 'runner.lock'):
                active.append((case, None, None, status.get('pid')))
            elif status['state'] not in ('completed', 'failed'):
                pending.append(case)

        def pause(signum=None, frame=None):
            nonlocal stopping
            if not stopping:
                stopping = True
                for case, process, log, pid in active:
                    # Native pause files also cover a worker still importing Torch.
                    (folder / case['folder'] / 'PAUSE').touch()

        signals = {s: signal.signal(s, pause) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            while pending or active:
                if (folder / 'PAUSE').exists():
                    pause()
                while pending and len(active) < workers and not stopping:
                    case = pending.pop(0)
                    child = folder / case['folder']
                    log = (child / 'run.log').open('a')
                    process = subprocess.Popen(case['command'], cwd=ROOT, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT)
                    active.append((case, process, log, process.pid))
                    df_runner.append(folder / 'queue_events.jsonl', {
                        'event': 'start', 'case': case['folder'], 'pid': process.pid, 'time': time.time()})
                for entry in list(active):
                    case, process, log, pid = entry
                    child = folder / case['folder']
                    done = process.poll() is not None if process is not None else not locked(child / 'runner.lock')
                    if not done:
                        continue
                    if log:
                        log.close()
                    active.remove(entry)
                    state = read(child / 'status.json')
                    if state['state'] == 'paused' and not stopping:
                        pause()
                    if state['state'] not in ('completed', 'failed', 'paused'):
                        state.update(state='interrupted', error='Native worker exited without a terminal status.')
                        df_runner.save_json(child / 'status.json', state)
                        pause()
                    df_runner.append(folder / 'queue_events.jsonl', {
                        'event': 'exit', 'case': case['folder'], 'pid': pid,
                        'returncode': process.returncode if process is not None else None,
                        'state': state['state'], 'time': time.time()})
                df_runner.save_json(folder / 'status.json', {'state': 'pausing' if stopping else 'running',
                    'pid': os.getpid(), 'active': len(active), 'pending': len(pending),
                    'updated_utc': time.time()})
                if stopping and not active:
                    break
                if active:
                    time.sleep(2)
            result = report(folder)
            state = ('paused' if stopping else 'needs_attention'
                     if not result['selection']['all_cases_attempted_and_terminal'] else
                     'completed_with_failures' if any(c['state'] == 'failed' for c in result['cases'])
                     else 'completed')
            df_runner.save_json(folder / 'status.json', {'state': state, 'pid': os.getpid(),
                'active': 0, 'pending': len(pending), 'updated_utc': time.time()})
            (folder / 'PAUSE').unlink(missing_ok=True)
        finally:
            for s, handler in signals.items():
                signal.signal(s, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--launch', type=Path)
    group.add_argument('--work', type=Path)
    group.add_argument('--report', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.output:
        print(prepare(args.output))
    elif args.report:
        print(json.dumps(report(args.report)['selection'], indent=2))
    elif args.work:
        work(args.work, args.workers)
    else:
        folder = args.launch.resolve()
        with (folder / 'queue.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.averaging_pilot',
                '--work', str(folder), '--workers', str(args.workers)], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Background queue {process.pid}; {folder}')


if __name__ == '__main__':
    main()
