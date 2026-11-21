"""Run one second-order DF-SSQP case with four fits per iteration.

Prepare individual cases through experiments.second_order_pilot.
python -m experiments.second_order --resume runs/<pilot>/<case>
"""

import argparse
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess

import numpy as np
import torch

import config
from algorithms import df_ssqp_second_order as algorithm
from experiments import run
from experiments.pilot import public_config, settings

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('plus', 'minus', 'plus_tilde', 'minus_tilde')


def read(path):
    return json.loads(path.read_text())


def fingerprints():
    """Freeze the algorithm, execution helpers, models and development data."""
    paths = ('experiments/second_order.py', 'algorithms/df_ssqp_second_order.py',
             'experiments/run.py', 'experiments/pilot.py', 'models/objective.py',
             'models/single_index.py', 'data/processed/training.npz',
             'data/processed/validation.npz', 'data/processed/metadata.json')
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def bounds(lower=algorithm.HESSIAN_LOWER, upper=algorithm.HESSIAN_UPPER):
    if not 0 < lower <= upper < np.inf:
        raise ValueError('Require finite positive ordered Hessian bounds.')
    return {'lower': float(lower), 'upper': float(upper)}


def validate_settings():
    run.validate_settings()
    if len(config.modes) != 1 or len(config.outer_seeds) != 1:
        raise ValueError('Each second-order case must contain exactly one mode and run seed.')
    if not (0 < config.iota2 <= 1 and 0 < config.p1 < 1 and config.psi == 0):
        raise ValueError('Use the agreed averaging and inference schedules.')
    values = [config.iota1, config.iota3, config.p2, config.p3,
              config.L_f, config.L_c]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Schedule coefficients and exponents must be positive and finite.')


def budget():
    costs = {'optimization_fits': 4 * config.sqp_steps,
             'evaluation_fits': len(config.evaluation_steps) * len(config.evaluation_seeds),
             'inference_fits': 4}
    return {**costs, 'total_fits': sum(costs.values())}


def prepare(folder, *, hessian_lower=algorithm.HESSIAN_LOWER, hessian_upper=algorithm.HESSIAN_UPPER):
    """Freeze one fresh case. No model fits or optimizer calls occur here."""
    validate_settings()
    run.check_data_settings()
    hessian_bounds = bounds(hessian_lower, hessian_upper)
    folder = Path(folder).resolve()
    hashes = fingerprints()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    folder.mkdir(parents=True, exist_ok=False)
    run.sync_directory(folder.parent)
    run.save_json(folder / 'settings.json', {
        'algorithm': 'second_order', 'config': public_config(), 'sha256': hashes,
        'runtime': run.runtime(), 'git_commit': revision, 'hessian_bounds': hessian_bounds,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'second_probe': 'b_tilde=b',
    })
    run.save_json(folder / 'budget.json', budget())
    run.save_json(folder / 'status.json', {'state': 'prepared', 'pid': None, 'k': 0})
    return folder


def check_case(folder):
    saved = read(folder / 'settings.json')
    if (saved['algorithm'] != 'second_order' or saved['sha256'] != fingerprints()
            or saved['runtime'] != run.runtime()
            or saved['second_probe'] != 'b_tilde=b'):
        raise ValueError('Code, data, safeguard or runtime differs from the frozen case.')
    if saved['hessian_bounds'] != bounds(**saved['hessian_bounds']):
        raise ValueError('Invalid frozen Hessian bounds.')
    with settings(**saved['config']):
        validate_settings()
        run.check_data_settings()
        if read(folder / 'budget.json') != budget():
            raise ValueError('Saved case budget does not match the frozen protocol.')
    return saved


def record_for(state, metrics):
    # Keep w/lambda at each step; only the latest checkpoint keeps B_bar and Q.
    return {'state': {key: state[key] for key in ('k', 'w', 'lam')}, 'metrics': metrics}


def commit_step(folder, state, record, history, settings_sha256):
    """The durable checkpoint precedes the small journal record by at most one step."""
    run.save_json(folder / 'checkpoint.json', {'state': state, 'record': record,
              'settings_sha256': settings_sha256})
    run.append(folder / 'history.jsonl', record)
    history.append(record)


def restore(folder, settings_sha256):
    history = run.read_journal(folder / 'history.jsonl')
    path = folder / 'checkpoint.json'
    if [r['state']['k'] for r in history] != list(range(len(history))):
        raise ValueError('Non-contiguous iteration journal.')
    if path.exists():
        saved = read(path)
        if saved['settings_sha256'] != settings_sha256:
            raise ValueError('Frozen settings changed after the checkpoint was created.')
        state, record = saved['state'], saved['record']
        k = state['k']
        if (record['state'] != {key: state[key] for key in ('k', 'w', 'lam')}
                or record['metrics']['k'] != k or not 0 <= k <= config.sqp_steps):
            raise ValueError('Inconsistent checkpoint.')
        if k == len(history):
            # The checkpoint reached disk just before a crash/partial journal append.
            run.append(folder / 'history.jsonl', record)
            history.append(record)
        elif k != len(history) - 1 or record != history[-1]:
            raise ValueError('Checkpoint does not match the iteration journal.')
        for key in ('w', 'lam', 'g_bar', 'G_bar', 'B_bar', 'Q'):
            state[key] = np.asarray(state[key], dtype=np.float64)
    else:
        if history:
            raise ValueError('Missing state checkpoint for existing history.')
        state = algorithm.initialize()
        record = record_for(state, {'k': 0, 'feasibility': abs(float(state['w'] @ state['w']) - 1)})
        commit_step(folder, state, record, history, settings_sha256)
    return state, history


def snapshot(folder, trace):
    """Inference belongs to input w_k, not the next updated iterate."""
    target = folder / 'inference'
    target.mkdir(exist_ok=True)
    run.sync_directory(folder)
    keys = ('k', 'w', 'lam', 'B', 'G', 'Q', 'Sigma', 'omega', 's',
            'standard_error', 'ci_lower', 'ci_upper', 'inference_only',
            'hessian_checks', 'tau', 'nu')
    run.save_json(target / f"{trace['k']}.json", {key: trace[key] for key in keys})


def metrics_for(state, trace):
    """Record every step's scalar diagnostics, without repeating matrix states."""
    keys = ('alpha', 'beta', 'b', 'b_tilde', 'seed', 'L_plus', 'L_minus',
            'L_plus_tilde', 'L_minus_tilde', 'tau', 'nu', 's', 'signed_curvature',
            'curvature', 'tau_denominator', 'g_dot_d')
    return {
        'k': state['k'], 'feasibility': abs(float(state['w'] @ state['w']) - 1),
        **{key: trace[key] for key in keys},
        'direction_norm': float(np.linalg.norm(trace['d'])),
        'update_norm': float(np.linalg.norm(trace['s'] * trace['d'])),
        'gradient_norm': float(np.linalg.norm(trace['g_bar'])),
        'predicted_reduction': trace['reduction'],
        'singular_value': float(trace['singular_values'][0]),
        'clipped': trace['clipped'], 'zero_step': trace['roundoff']['zero_step'],
        'kkt_residual': trace['roundoff']['kkt_residual_inf'],
        'kkt_backward_error': trace['roundoff']['kkt_backward_error'],
        **{'hessian_' + key: value for key, value in trace['hessian_checks'].items()},
    }


def export(folder, history, completed):
    # Reuse the original MSE/feasibility and fit accounting, adding final inference.
    run.export_run(folder, history, completed)
    path = folder / 'costs.json'
    costs = read(path)
    selected = [e for e in run.read_journal(folder / 'fits.jsonl') if e['key'].startswith('infer:')]
    costs['infer'] = {kind: sum(e['event'] == kind for e in selected)
                      for kind in ('start', 'done', 'failed', 'interrupted')}
    costs['infer']['recorded_fit_seconds'] = sum(e.get('seconds', 0) for e in selected)
    run.save_json(path, costs)


def verify_complete(folder, state, history, completed):
    """A terminal run must contain all planned optimizer, reporting and inference fits."""
    n = config.sqp_steps
    expected = {f'opt:{k}:{side}' for k in range(n) for side in SIDES}
    expected |= {f'eval:{k}:{seed}' for k in config.evaluation_steps for seed in config.evaluation_seeds}
    expected |= {f'infer:{n}:{side}' for side in SIDES}
    if set(completed) != expected or state['k'] != n:
        raise ValueError('Incomplete or unexpected fit keys at final iteration.')
    for k in config.evaluation_steps:
        snapshot_path = folder / 'inference' / f'{k}.json'
        saved, iterate = read(snapshot_path), history[k]['state']
        if (saved['k'] != k or saved['inference_only'] != (k == n)
                or not np.array_equal(saved['w'], iterate['w'])
                or not np.array_equal(saved['lam'], iterate['lam'])):
            raise ValueError(f'Inference does not describe the saved iterate at k={k}.')


def execute(folder, stop_after=None):
    """Restore -> evaluate current checkpoint -> four-point step -> save -> repeat."""
    folder = Path(folder).resolve()
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError('stop_after must be positive.')
    with (folder / 'runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This experiment already has a running process.') from None
        saved = check_case(folder)
        with settings(**saved['config']):
            _execute(folder, stop_after, saved['hessian_bounds'])


def _execute(folder, stop_after, hessian_bounds):
    mode, outer_seed = config.modes[0], config.outer_seeds[0]
    target = folder / f'{mode}_{outer_seed}'
    target.mkdir(exist_ok=True)
    run.sync_directory(folder)
    torch.set_num_threads(config.torch_threads)
    data = []
    for name in ('training', 'validation'):
        with np.load(ROOT / f'data/processed/{name}.npz', allow_pickle=False) as file:
            data.append({key: file[key] for key in ('z', 'u', 'y')})
    fit, completed = run.fit_evaluator(target, *data)
    stopping = False
    steps_this_session = 0
    status = {'pid': os.getpid(), 'mode': mode, 'outer_seed': outer_seed, 'k': 0}
    settings_sha256 = hashlib.sha256((folder / 'settings.json').read_bytes()).hexdigest()

    def request_pause(signum, frame):
        nonlocal stopping
        stopping = True

    def pause_requested():
        return stopping or (folder / 'PAUSE').exists()

    def publish(state):
        status.update(state=state, updated_utc=datetime.now(timezone.utc).isoformat())
        run.save_json(folder / 'status.json', status)

    handlers = {s: signal.signal(s, request_pause) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        state, history = restore(target, settings_sha256)
        status['k'] = state['k']
        publish('running')
        while True:
            k = state['k']
            if k in config.evaluation_steps:
                for seed in config.evaluation_seeds:
                    if pause_requested():
                        break
                    fit(f'eval:{k}:{seed}', state['w'], seed)
                export(target, history, completed)
            if pause_requested() or (stop_after is not None and steps_this_session >= stop_after):
                export(target, history, completed)
                run.export_summary(folder)
                (folder / 'PAUSE').unlink(missing_ok=True)
                publish('paused')
                return

            # Extra final inference has separate fit keys and never advances w or lambda.
            final = k == config.sqp_steps
            role, sides = ('infer' if final else 'opt'), iter(SIDES)

            def loss(w, seed):
                return fit(f'{role}:{k}:{next(sides)}', w, seed)

            next_state, trace = algorithm.step(
                state, outer_seed, mode, loss, inference_only=final,
                hessian_lower=hessian_bounds['lower'], hessian_upper=hessian_bounds['upper'])
            if k in config.evaluation_steps:
                snapshot(target, trace)
            if final:
                verify_complete(target, next_state, history, completed)
                export(target, history, completed)
                run.export_summary(folder)
                (folder / 'PAUSE').unlink(missing_ok=True)
                publish('completed')
                return
            state = next_state
            commit_step(target, state, record_for(state, metrics_for(state, trace)), history, settings_sha256)
            steps_this_session += 1
            status['k'] = state['k']
            publish('running')
            if state['k'] in config.evaluation_steps:
                print(f'{target.name}: {state["k"]}/{config.sqp_steps} steps', flush=True)
    except Exception as error:
        status['error'] = str(error)
        if 'history' in locals():
            # A failed numerical step is not a completed iteration. Preserve its
            # attempted fits and export the last committed trajectory for diagnosis.
            try:
                history = run.read_journal(target / 'history.jsonl')
                export(target, history, completed)
                run.export_summary(folder)
            except Exception as export_error:
                status['export_error'] = str(export_error)
        publish('failed')
        raise
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    execute(args.resume, args.stop_after)


if __name__ == '__main__':
    main()
