"""Second-order persistence, fit accounting, and inference alignment on cheap oracles."""

import hashlib
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import config
from algorithms import df_ssqp_second_order as algorithm
from experiments import run as storage
from experiments import second_order as runner


SEED = 56100901
STEPS = 3
POINTS = [0, 1, STEPS]
PANEL = [46100901, 46100902]
FIT_COUNT = 4 * STEPS + len(POINTS) * len(PANEL) + 4


def read(path):
    return json.loads(path.read_text())


def oracle(w, seed):
    return float(np.mean((w - np.linspace(-1, 1, len(w)))**2) + (seed % 17)*0.001)


@pytest.fixture
def small(monkeypatch, tmp_path):
    settings = {'modes': ['ZI'], 'outer_seeds': [SEED], 'sqp_steps': STEPS,
                'evaluation_steps': POINTS.copy(), 'evaluation_seeds': PANEL.copy(),
                'iota1': 0.1, 'iota2': 1.0, 'iota3': 0.1 / np.sqrt(48),
                'p1': 0.751, 'p2': 0.501, 'p3': 0.25, 'psi': 0.0}
    for key, value in settings.items():
        monkeypatch.setattr(config, key, value)
    metadata = (storage.ROOT / 'data/processed/metadata.json').read_text()
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'fingerprints', lambda: {'inputs': 'fixed'})
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='fixture'))
    data = tmp_path / 'data/processed'
    data.mkdir(parents=True)
    (data / 'metadata.json').write_text(metadata)
    for name in ('training', 'validation'):
        np.savez(data / f'{name}.npz', z=np.zeros((64, 48)), u=np.zeros(64), y=np.zeros(64))
    calls = []

    def loss(w, seed, training, validation):
        calls.append((w.copy(), int(seed)))
        return oracle(w, seed)

    monkeypatch.setattr(storage, 'evaluate', loss)
    return tmp_path, calls, loss


def run_folder(folder, mode='ZI'):
    return folder / f'{mode}_{SEED}'


def results(folder, mode='ZI'):
    case = run_folder(folder, mode)
    return {
        'history': storage.read_journal(case / 'history.jsonl'),
        'state': read(case / 'checkpoint.json')['state'],
        'inference': {p.name: read(p) for p in sorted((case / 'inference').glob('*.json'))},
        'fits': {e['key']: (e['seed'], e['w_sha256'], e['mse'])
                 for e in storage.read_journal(case / 'fits.jsonl') if e['event'] == 'done'},
    }


def restore(state):
    state = state.copy()
    for key in ('w', 'lam', 'g_bar', 'G_bar', 'B_bar', 'Q'):
        state[key] = np.asarray(state[key], dtype=np.float64)
    return state


def assert_fit_accounting(folder, mode='ZI', *, interrupted=0):
    case = run_folder(folder, mode)
    events = storage.read_journal(case / 'fits.jsonl')
    done = {e['key']: e for e in events if e['event'] == 'done'}
    assert len(done) == FIT_COUNT
    assert sum(e['event'] == 'done' for e in events) == FIT_COUNT
    assert sum(e['event'] == 'start' for e in events) == FIT_COUNT + interrupted
    assert sum(e['event'] == 'interrupted' for e in events) == interrupted
    assert not any(e['event'] == 'failed' for e in events)
    assert {k for k in done if k.startswith('eval:')} == {
        f'eval:{k}:{s}' for k in POINTS for s in PANEL}
    for k in range(STEPS + 1):
        role = 'opt' if k < STEPS else 'infer'
        stream = np.random.SeedSequence([SEED, k, 20260910]).spawn(2)[1]
        expected_seed = int(np.random.default_rng(stream).integers(2**32, np.iinfo(np.int64).max))
        group = [e for key, e in done.items() if key.startswith(f'{role}:{k}:')]
        assert len(group) == 4
        assert {e['seed'] for e in group} == {expected_seed}
    costs = read(case / 'costs.json')
    assert costs['opt']['done'] == 4 * STEPS
    assert costs['eval']['done'] == len(POINTS) * len(PANEL)
    assert costs['infer']['done'] == 4
    assert sum(costs[role]['interrupted'] for role in ('opt', 'eval', 'infer')) == interrupted


@pytest.mark.parametrize('mode', ['AI', 'ZI'])
def test_pause_resume_exact_state_inference_and_fit_reuse(small, monkeypatch, mode):
    root, calls, _ = small
    monkeypatch.setattr(config, 'modes', [mode])
    uninterrupted = runner.prepare(root / 'uninterrupted')
    assert calls == []
    runner.execute(uninterrupted)
    assert len(calls) == FIT_COUNT
    expected = results(uninterrupted, mode)

    paused = runner.prepare(root / 'paused')
    runner.execute(paused, stop_after=1)
    assert read(paused / 'status.json')['state'] == 'paused'
    checkpoint = read(run_folder(paused, mode) / 'checkpoint.json')['state']
    assert checkpoint['k'] == 1
    assert np.asarray(checkpoint['B_bar']).shape == (48, 48)
    assert np.asarray(checkpoint['Q']).shape == (48, 48)
    assert np.any(np.asarray(checkpoint['Q']))

    # Resume must use frozen settings rather than a subsequently edited config.
    monkeypatch.setattr(config, 'iota1', 7.)
    monkeypatch.setattr(config, 'sqp_steps', 99)
    runner.execute(paused)
    assert read(paused / 'status.json')['state'] == 'completed'
    assert len(calls) == 2 * FIT_COUNT
    assert results(paused, mode) == expected
    assert (paused / 'summary.csv').read_text() == (uninterrupted / 'summary.csv').read_text()
    assert_fit_accounting(paused, mode)

    runner.execute(paused)
    assert len(calls) == 2 * FIT_COUNT
    assert results(paused, mode) == expected


@pytest.mark.parametrize('role,k', [('opt', 0), ('infer', STEPS)])
def test_interrupted_four_point_evaluation_and_final_inference(small, monkeypatch, role, k):
    root, calls, loss = small
    full = runner.prepare(root / 'full')
    runner.execute(full)
    expected = results(full)
    interrupted = runner.prepare(root / 'interrupted')
    path = run_folder(interrupted) / 'fits.jsonl'
    count = 0

    def interrupt(*args):
        nonlocal count
        # The durable start event exists before evaluate is called. Fail on the
        # third fit of the specified group without relying on report ordering.
        if storage.read_journal(path)[-1]['key'].startswith(f'{role}:{k}:'):
            count += 1
            if count == 3:
                raise KeyboardInterrupt('simulated termination during a fit')
        return loss(*args)

    monkeypatch.setattr(storage, 'evaluate', interrupt)
    with pytest.raises(KeyboardInterrupt, match='simulated termination'):
        runner.execute(interrupted)
    assert count == 3
    monkeypatch.setattr(storage, 'evaluate', loss)
    runner.execute(interrupted)
    assert read(interrupted / 'status.json')['state'] == 'completed'
    assert results(interrupted) == expected
    assert len(calls) == 2 * FIT_COUNT
    assert_fit_accounting(interrupted, interrupted=1)


def test_checkpoint_ahead_of_partial_history_is_repaired(small):
    root, calls, _ = small
    full = runner.prepare(root / 'full')
    runner.execute(full)
    interrupted = runner.prepare(root / 'interrupted')
    runner.execute(interrupted, stop_after=1)
    case = run_folder(interrupted)
    checkpoint = read(case / 'checkpoint.json')['state']
    path = case / 'history.jsonl'
    lines = path.read_bytes().splitlines(keepends=True)
    assert len(lines) == 2 and checkpoint['k'] == 1
    # The current complete checkpoint is durable, but the last history line
    # was cut off during the subsequent journal append.
    path.write_bytes(lines[0] + lines[1][:40])
    runner.execute(interrupted)
    assert len(list(case.glob('history.jsonl.partial-*'))) == 1
    assert results(interrupted) == results(full)
    assert len(calls) == 2 * FIT_COUNT
    assert_fit_accounting(interrupted)


def test_inference_snapshots_match_current_iterates(small):
    root, _, _ = small
    folder = runner.prepare(root / 'alignment')
    runner.execute(folder)
    saved = results(folder)
    history = saved['history']
    assert [r['state']['k'] for r in history] == list(range(STEPS + 1))
    assert {int(name.removesuffix('.json')) for name in saved['inference']} == set(POINTS)

    # Independently replay the core algorithm to check both stored state and
    # inferential quantities, not just consistency between two runner invocations.
    state = algorithm.initialize()
    for k in range(STEPS + 1):
        np.testing.assert_array_equal(history[k]['state']['w'], state['w'])
        next_state, trace = algorithm.step(state, SEED, 'ZI', oracle, inference_only=k == STEPS)
        if k in POINTS:
            snapshot = saved['inference'][f'{k}.json']
            assert snapshot['k'] == k
            for key in ('w', 'lam', 'Q', 'Sigma', 'standard_error', 'ci_lower', 'ci_upper'):
                np.testing.assert_array_equal(snapshot[key], trace[key])
            assert all(np.isfinite(snapshot[key]).all() for key in ('Sigma', 'ci_lower', 'ci_upper'))
            np.testing.assert_array_equal(snapshot['w'], history[k]['state']['w'])
        role = 'opt' if k < STEPS else 'infer'
        group = [fit for name, fit in saved['fits'].items() if name.startswith(f'{role}:{k}:')]
        expected_hashes = [hashlib.sha256(np.asarray(trace[key], dtype=np.float64).tobytes()).hexdigest()
                           for key in ('w_plus', 'w_minus', 'w_plus_tilde', 'w_minus_tilde')]
        assert sorted(fit[1] for fit in group) == sorted(expected_hashes)
        state = next_state
    restored = restore(saved['state'])
    for key, value in state.items():
        np.testing.assert_array_equal(restored[key], value)
    assert_fit_accounting(folder)


def test_failed_probe_is_visible_without_committing_iteration(small, monkeypatch):
    root, _, loss = small
    folder = runner.prepare(root / 'failed')
    case = run_folder(folder)

    def fail_probe(w, seed, training, validation):
        if seed >= 2**32:
            raise FloatingPointError('synthetic failed probe')
        return loss(w, seed, training, validation)

    monkeypatch.setattr(storage, 'evaluate', fail_probe)
    with pytest.raises(FloatingPointError, match='synthetic failed'):
        runner.execute(folder)
    assert read(folder / 'status.json')['state'] == 'failed'
    assert read(case / 'checkpoint.json')['state']['k'] == 0
    assert read(case / 'costs.json')['opt']['failed'] == 1
    assert read(case / 'costs.json')['opt']['done'] == 0
    monkeypatch.setattr(storage, 'evaluate', loss)
    runner.execute(folder)
    assert read(folder / 'status.json')['state'] == 'completed'
    assert read(case / 'costs.json')['opt']['done'] == 4 * STEPS
    assert read(case / 'costs.json')['opt']['failed'] == 1
