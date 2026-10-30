"""Probe pilot: fresh preparation, radius scaling and native pause/resume."""
import importlib
import subprocess

import numpy as np
import pytest

import config
from algorithms import df_ssqp
from experiments import averaging_pilot as shared
from test_averaging_pilot import (
    context, public_config, read_json, cases, science, fake_final_panels,
)


@pytest.fixture
def probe_context(context, monkeypatch):
    monkeypatch.setattr(config, 'probe_pilot_coefficients', (.01, .1, 1., 10.), raising=False)
    monkeypatch.setattr(config, 'probe_pilot_steps', 6, raising=False)
    monkeypatch.setattr(config, 'probe_pilot_evaluation_steps', [0, 2, 6], raising=False)
    pilot = importlib.import_module('experiments.probe_pilot')
    return context, pilot


def test_all_24_probe_cases_are_fresh_and_only_change_probe(probe_context, monkeypatch):
    fixture, pilot = probe_context

    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must neither fit nor launch.')

    monkeypatch.setattr(fixture.native, 'evaluate', forbidden)
    monkeypatch.setattr(fixture.native, 'execute', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    before = public_config()
    folder = pilot.prepare(fixture.root / 'prepared')
    assert public_config() == before
    protocol = read_json(folder / 'protocol.json')
    assert protocol['varied_parameter'] == 'iota3'
    assert protocol['coefficient_definition']
    assert protocol['iota1'] == 10.
    assert protocol['iota2'] == 1.
    assert protocol['all_fresh'] and protocol['inherited_fits'] == 0
    assert protocol['test_data_accessed'] is False
    assert len(cases(folder)) == 24
    assert not list(folder.rglob('history.jsonl'))
    assert not list(folder.rglob('fits.jsonl'))
    assert read_json(folder / 'status.json')['state'] == 'prepared'
    expected = {(c, m, s) for c in (.01, .1, 1., 10.) for m in ('AI', 'ZI')
                for s in before['pilot_run_seeds']}
    assert {(c['coefficient'], c['mode'], c['outer_seed']) for c in cases(folder)} == expected
    for case in cases(folder):
        saved = read_json(folder / case['folder'] / 'settings.json')['config']
        assert saved['iota3'] == case['coefficient'] / np.sqrt(before['dimension'])
        assert saved['modes'] == [case['mode']]
        assert saved['outer_seeds'] == [case['outer_seed']]
        assert saved['evaluation_seeds'] == before['pilot_evaluation_seeds']
        assert saved['evaluation_steps'] == [0, 2, 6]
        assert saved['sqp_steps'] == 6
        changed = {'iota3', 'modes', 'outer_seeds', 'evaluation_seeds',
                   'evaluation_steps', 'sqp_steps', 'experiment_name'}
        for key in saved.keys() - changed:
            assert saved[key] == before[key] or saved[key] == (
                list(before[key]) if isinstance(before[key], tuple) else before[key])
        assert case['command'][2:4] == ['-m', 'experiments.run']
        assert '--resume' in case['command']
    assert not fixture.calls


def test_probe_full_10000_step_budget(probe_context, monkeypatch):
    fixture, pilot = probe_context
    monkeypatch.setattr(config, 'probe_pilot_steps', 10000)
    monkeypatch.setattr(config, 'probe_pilot_evaluation_steps',
                        [0, 100, 500, 1000, 2000, 3500, 5000, 6500, 8000, 10000])
    monkeypatch.setattr(config, 'pilot_evaluation_seeds', list(range(47102401, 47102421)))
    folder = pilot.prepare(fixture.root / 'budget')
    expected = {'optimization_fits': 480000, 'evaluation_fits': 4800, 'total_fits': 484800}
    assert read_json(folder / 'budget.json') == expected
    assert read_json(folder / 'protocol.json')['budget'] == expected
    assert all(case['budget'] == {'optimization_fits': 20000, 'evaluation_fits': 200,
                                  'total_fits': 20200} for case in cases(folder))
    assert not fixture.calls


@pytest.mark.parametrize('mode', ['AI', 'ZI'])
@pytest.mark.parametrize('coefficient', [.01, .1, 1., 10.])
def test_probe_native_resume_matches_continuous(probe_context, mode, coefficient):
    fixture, pilot = probe_context
    folder = pilot.prepare(fixture.root / 'pilot')
    case = next(c for c in cases(folder) if c['mode'] == mode
                and c['coefficient'] == coefficient and c['outer_seed'] == 66102401)
    child = folder / case['folder']
    cfg = read_json(child / 'settings.json')['config']
    with shared.settings(**cfg):
        reference = fixture.native.prepare(fixture.root / 'continuous')
    fixture.native.execute(reference)
    expected = science(reference)
    fixture.native.execute(child, stop_after=1)
    assert read_json(child / 'status.json')['state'] == 'paused'
    fixture.native.execute(child)
    assert science(child) == expected
    n_calls = len(fixture.calls)
    fixture.native.execute(child)
    assert len(fixture.calls) == n_calls
    history = fixture.native.read_journal(child / f'{mode}_66102401/history.jsonl')
    for k, entry in enumerate(history[1:]):
        assert entry['metrics']['beta'] == 1. / np.power(np.float64(k + 1), np.float64(config.p2))
        assert entry['metrics']['b'] == cfg['iota3'] / np.power(np.float64(k + 1), np.float64(config.p3))
    events = fixture.native.read_journal(child / f'{mode}_66102401/fits.jsonl')
    for event in events:
        if event['event'] == 'done':
            assert (event['seed'] < 2**32) == event['key'].startswith('eval:')


def test_probe_radius_distribution_and_shared_randomness(probe_context):
    fixture, pilot = probe_context
    initial = df_ssqp.initialize()
    for k in (0, 1, 99, 9999):
        state = {**initial, 'k': k}
        traces = []
        for coefficient in (.01, .1, 1., 10.):
            for mode in ('AI', 'ZI'):
                calls = []

                def loss(w, seed):
                    calls.append((w.copy(), seed))
                    return float(1.e-6 * np.mean((w - np.linspace(-1, 1, 48))**2)
                                 + (seed % 17) * 1.e-8)

                with shared.settings(iota3=coefficient / np.sqrt(config.dimension)):
                    _, trace = df_ssqp.step(state, 66102401, mode, loss)
                radius = coefficient / (k + 1)**config.p3
                assert len(calls) == 2 and calls[0][1] == calls[1][1]
                assert calls[0][1] >= 2**32
                assert set(trace['delta']) <= {-1., 1.}
                assert np.linalg.norm(trace['delta']) == np.sqrt(48)
                np.testing.assert_allclose(np.linalg.norm(trace['w_plus'] - state['w']), radius,
                                           rtol=2.e-13, atol=2.e-16)
                np.testing.assert_allclose(np.linalg.norm(trace['w_minus'] - state['w']), radius,
                                           rtol=2.e-13, atol=2.e-16)
                assert trace['beta'] == 1. / np.power(np.float64(k + 1), np.float64(config.p2))
                traces.append(trace)
        for trace in traces[1:]:
            np.testing.assert_array_equal(trace['delta'], traces[0]['delta'])
            assert trace['seed'] == traces[0]['seed']


def test_probe_report_preserves_failures_and_incomplete_runs(probe_context):
    fixture, pilot = probe_context
    folder = pilot.prepare(fixture.root / 'report')
    fake_final_panels(folder, missing=(.01, 'AI', 66102401), failed=(.1, 'ZI', 66102401))
    result = shared.report(folder)
    for mode, coefficient in [('AI', .01), ('ZI', .1)]:
        candidate = next(c for c in result['selection']['methods'][mode]['candidates']
                         if c['coefficient'] == coefficient)
        assert candidate['complete'] is False
        assert result['selection']['methods'][mode]['lowest_mse_complete_coefficient'] != coefficient
    failed = next(c for c in result['selection']['methods']['ZI']['candidates']
                  if c['coefficient'] == .1)
    assert failed['failed_runs'] == 1


def test_failed_probe_preparation_restores_config(probe_context, monkeypatch):
    fixture, pilot = probe_context
    before = public_config()
    real = fixture.native.prepare
    n = 0

    def failing(*args, **kwargs):
        nonlocal n
        n += 1
        if n == 2:
            config.iota3 = 999.
            config.outer_seeds.append(999)
            raise RuntimeError('simulated preparation failure')
        return real(*args, **kwargs)

    monkeypatch.setattr(fixture.native, 'prepare', failing)
    with pytest.raises(RuntimeError, match='simulated'):
        pilot.prepare(fixture.root / 'failure')
    assert public_config() == before
    assert not fixture.calls
