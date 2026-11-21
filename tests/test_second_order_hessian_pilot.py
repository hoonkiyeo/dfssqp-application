"""Frozen Hessian-floor diagnostic and non-default native runner bounds."""

import copy
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import config
from algorithms import df_ssqp_second_order as algorithm
from experiments import run, second_order, second_order_hessian_pilot as pilot
from experiments.pilot import public_config


FLOORS = [.001, .01, .1, 1.]
SEEDS = [66102401, 66102402, 66102403]
PANEL = list(range(47102401, 47102421))
POINTS = [0, 1, 2, 5, 10, 20, 50, 100, 200]


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    metadata = (run.ROOT / 'data/processed/metadata.json').read_text()
    for key, value in public_config().items():
        monkeypatch.setattr(config, key, copy.deepcopy(value))
    data = tmp_path / 'data/processed'
    data.mkdir(parents=True)
    (data / 'metadata.json').write_text(metadata)
    for name in ('training', 'validation'):
        np.savez(data / f'{name}.npz', z=np.zeros((64, 48)),
                 u=np.zeros(64), y=np.zeros(64))
    for module in (run, second_order, pilot):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(second_order, 'fingerprints', lambda: {'native': 'fixture'})
    monkeypatch.setattr(pilot, 'fingerprints', lambda: {'supervisor': 'fixture'})
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='fixture'))

    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must never fit or launch workers.')

    monkeypatch.setattr(run, 'evaluate', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    return tmp_path


def test_prepare_frozen_24_cases_exact_budget(sandbox, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must never execute a case.')

    monkeypatch.setattr(second_order, 'execute', forbidden)
    original = public_config()
    folder = pilot.prepare(sandbox / 'hessian_diagnostic')
    protocol = pilot.validate(folder, fresh=True)
    assert public_config() == original
    assert protocol['study'] == 'second_order_hessian_pilot'
    assert protocol['varied_parameter'] == 'hessian_lower'
    assert protocol['coefficients'] == FLOORS
    assert protocol['steps'] == 200
    assert protocol['seeds'] == SEEDS
    assert protocol['evaluation_seeds'] == PANEL
    assert protocol['evaluation_steps'] == POINTS
    assert protocol['hessian_upper'] == 1000.
    assert len(protocol['cases']) == 24
    assert {(c['coefficient'], c['mode'], c['outer_seed']) for c in protocol['cases']} == {
        (floor, mode, seed) for floor in FLOORS for mode in ('AI', 'ZI') for seed in SEEDS}
    assert protocol['budget'] == {'optimization_fits': 19200, 'evaluation_fits': 4320,
                                  'inference_fits': 96, 'total_fits': 23616}
    assert protocol['all_fresh'] and protocol['inherited_fits'] == 0
    assert not protocol['test_data_accessed']
    assert read(folder / 'status.json') == {'state': 'prepared', 'pid': None}
    np.testing.assert_array_equal(protocol['initial_state']['w'], algorithm.initialize()['w'])
    np.testing.assert_array_equal(protocol['initial_state']['B_bar'], np.eye(48))
    for case in protocol['cases']:
        child = folder / case['folder']
        frozen = read(child / 'settings.json')
        local = frozen['config']
        assert local['modes'] == [case['mode']]
        assert local['outer_seeds'] == [case['outer_seed']]
        assert local['sqp_steps'] == 200
        assert local['iota1'] == local['iota2'] == 1.
        assert local['iota3'] == .1 / np.sqrt(48)
        assert local['evaluation_seeds'] == PANEL and local['evaluation_steps'] == POINTS
        for key in ('p1', 'p2', 'p3', 'sigma', 'epsilon', 'L_f', 'L_c', 'psi', 'p',
                    'jacobian_lower', 'jacobian_upper', 'initialization_seed',
                    'lambda_initial', 'gradient_average_initial', 'jacobian_average_initial',
                    'tau_initial', 'nu_initial', 'training_steps', 'learning_rate',
                    'batch_size', 'hidden_width', 'standardize', 'torch_threads'):
            assert local[key] == original[key]
        assert frozen['algorithm'] == 'second_order' and frozen['second_probe'] == 'b_tilde=b'
        assert frozen['hessian_bounds'] == {'lower': case['coefficient'], 'upper': 1000.}
        assert case['command'] == [sys.executable, '-u', '-m', 'experiments.second_order', '--resume', str(child)]
        assert case['budget'] == {'optimization_fits': 800, 'evaluation_fits': 180,
                                  'inference_fits': 4, 'total_fits': 984}
        assert read(child / 'budget.json') == case['budget']
        assert set(p.name for p in child.iterdir()) == {'settings.json', 'budget.json', 'status.json'}
    for pattern in ('fits.jsonl', 'history.jsonl', 'runner.lock', 'queue.lock'):
        assert not list(folder.rglob(pattern))


@pytest.mark.parametrize('tamper', ['floor', 'upper', 'step_coefficient', 'seed', 'budget', 'grid'])
def test_preflight_rejects_tampering_even_with_recomputed_child_hash(sandbox, tamper):
    folder = pilot.prepare(sandbox / 'tamper')
    protocol = read(folder / 'protocol.json')
    case = protocol['cases'][0]
    path = folder / case['folder'] / 'settings.json'
    frozen = read(path)
    if tamper == 'grid':
        protocol['cases'].pop()
    elif tamper == 'budget':
        case['budget']['optimization_fits'] += 4
    else:
        if tamper == 'floor':
            frozen['hessian_bounds']['lower'] = 1.0
        elif tamper == 'upper':
            frozen['hessian_bounds']['upper'] = 100.
        elif tamper == 'step_coefficient':
            frozen['config']['iota1'] = 10.
        else:
            frozen['config']['outer_seeds'] = [123]
        run.save_json(path, frozen)
        case['settings_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    run.save_json(folder / 'protocol.json', protocol)
    with pytest.raises(ValueError):
        pilot.validate(folder)
    assert not list(folder.rglob('fits.jsonl'))


def oracle(w, seed):
    return float(np.mean((w - np.linspace(-1., 1., len(w)))**2) + (seed % 17)*.001)


def scientific_result(folder, mode):
    native = folder / f'{mode}_{SEEDS[0]}'
    checkpoint = read(native / 'checkpoint.json')
    return {
        'history': run.read_journal(native / 'history.jsonl'),
        'checkpoint': {key: checkpoint[key] for key in ('state', 'record')},
        'snapshots': {file.name: read(file) for file in (native / 'inference').glob('*.json')},
        'fits': {event['key']: (event['seed'], event['w_sha256'], event['mse'])
                 for event in run.read_journal(native / 'fits.jsonl') if event['event'] == 'done'},
    }


@pytest.mark.parametrize('mode', ['AI', 'ZI'])
@pytest.mark.parametrize('floor', [.1, 1.])
def test_native_hessian_bound_hits_step_and_inference_after_resume(sandbox, monkeypatch, mode, floor):
    for key, value in {'modes': [mode], 'outer_seeds': SEEDS[:1], 'sqp_steps': 3,
                       'evaluation_steps': [0, 1, 3], 'evaluation_seeds': PANEL[:2],
                       'iota1': 1., 'iota2': 1., 'iota3': .1/np.sqrt(48)}.items():
        monkeypatch.setattr(config, key, value)
    calls = []

    def fake_fit(w, seed, training, validation):
        calls.append((w.copy(), seed))
        return oracle(w, seed)

    monkeypatch.setattr(run, 'evaluate', fake_fit)
    full = second_order.prepare(sandbox / 'full', hessian_lower=floor, hessian_upper=1000.)
    interrupted = second_order.prepare(sandbox / 'interrupted', hessian_lower=floor, hessian_upper=1000.)
    assert not calls
    second_order.execute(full)
    expected = scientific_result(full, mode)
    fit_count = 4*3 + 2*3 + 4
    assert len(calls) == fit_count
    second_order.execute(interrupted, stop_after=1)
    assert read(interrupted / 'status.json')['state'] == 'paused'
    # The explicit bounds are frozen even though the caller's default config changes.
    monkeypatch.setattr(config, 'iota1', 7.)
    second_order.execute(interrupted)
    assert len(calls) == 2*fit_count
    assert read(interrupted / 'status.json')['state'] == 'completed'
    assert scientific_result(interrupted, mode) == expected
    assert len(expected['fits']) == fit_count
    assert expected['snapshots']['0.json']['hessian_checks']['active']
    assert expected['snapshots']['0.json']['hessian_checks']['safe_min'] == pytest.approx(floor, abs=1e-9)
    # Test actual matrices independently, not merely the bound reported by the trace.
    for snapshot in expected['snapshots'].values():
        B = np.array(snapshot['B'])
        Z = np.linalg.svd(np.array(snapshot['G']), full_matrices=True)[2].T[:, 1:]
        assert snapshot['hessian_checks']['lower_bound'] == floor
        assert snapshot['hessian_checks']['upper_bound'] == 1000.
        assert np.linalg.eigvalsh(Z.T @ B @ Z)[0] >= floor - 1e-9
        assert np.linalg.norm(B, 2) <= 1000. + 1e-8
    assert expected['snapshots']['3.json']['inference_only']
    assert read(interrupted / 'settings.json')['hessian_bounds'] == {'lower': floor, 'upper': 1000.}


def test_paused_native_run_rejects_changed_floor_before_another_fit(sandbox, monkeypatch):
    for key, value in {'modes': ['AI'], 'outer_seeds': SEEDS[:1], 'sqp_steps': 3,
                       'evaluation_steps': [0, 1, 3], 'evaluation_seeds': PANEL[:2],
                       'iota1': 1., 'iota2': 1., 'iota3': .1/np.sqrt(48)}.items():
        monkeypatch.setattr(config, key, value)
    calls = []

    def fake_fit(w, seed, training, validation):
        calls.append(seed)
        return oracle(w, seed)

    monkeypatch.setattr(run, 'evaluate', fake_fit)
    folder = second_order.prepare(sandbox / 'tamper_after_pause', hessian_lower=.1, hessian_upper=1000.)
    second_order.execute(folder, stop_after=1)
    assert read(folder / 'status.json')['state'] == 'paused'
    before = len(calls)
    native = folder / f'AI_{SEEDS[0]}'
    checkpoint = read(native / 'checkpoint.json')
    path = folder / 'settings.json'
    frozen = read(path)
    frozen['hessian_bounds']['lower'] = 1.
    run.save_json(path, frozen)
    with pytest.raises(ValueError, match='Frozen settings changed'):
        second_order.execute(folder)
    assert len(calls) == before
    assert read(native / 'checkpoint.json') == checkpoint


def test_default_and_explicit_default_second_order_match():
    state = algorithm.initialize()
    implicit, trace1 = algorithm.step(state, SEEDS[0], 'AI', oracle)
    explicit, trace2 = algorithm.step(state, SEEDS[0], 'AI', oracle,
                                      hessian_lower=1e-3, hessian_upper=1e3)
    for key in implicit:
        np.testing.assert_array_equal(implicit[key], explicit[key])
    for key in ('B_bar', 'g_bar', 'G_bar', 'B', 'G', 'K', 'd', 'eta', 'Q', 'Sigma', 'tau', 'nu', 's'):
        np.testing.assert_array_equal(trace1[key], trace2[key])
    assert trace1['hessian_checks'] == trace2['hessian_checks']
