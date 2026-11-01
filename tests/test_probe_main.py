"""Fixed common-probe main experiment: fresh cases, budgets and native resumption."""
import subprocess

import numpy as np
import pytest

import config
from algorithms import df_ssqp
from experiments import averaging_pilot as shared
from test_averaging_pilot import (
    context, public_config, read_json, cases, science, fake_final_panels,
)

RUNS = list(range(67102501, 67102511))
PANEL = list(range(48102501, 48102521))
POINTS = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, *range(1000, 10001, 500)]


@pytest.fixture
def main_context(context, monkeypatch):
    overrides = {
        'probe_main_coefficient': .1,
        'probe_main_steps': 6,
        'probe_main_evaluation_steps': [0, 2, 6],
        'outer_seeds': RUNS,
        'evaluation_seeds': PANEL,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(config, name, value, raising=False)
    return context


def prepare(root):
    return shared.prepare(root, probe=True, main=True)


def test_main_preparation_is_fresh_common_probe_and_never_fits_or_launches(main_context, monkeypatch):
    fixture = main_context

    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must not fit or launch any work.')

    monkeypatch.setattr(fixture.native, 'evaluate', forbidden)
    monkeypatch.setattr(fixture.native, 'execute', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    before = public_config()
    folder = prepare(fixture.root / 'main')
    assert public_config() == before
    protocol = read_json(folder / 'protocol.json')
    assert protocol['study'] == 'probe_main'
    assert protocol['coefficients_fixed'] is True
    assert protocol['coefficients'] == [.1]
    assert protocol['all_fresh'] and protocol['inherited_fits'] == 0
    assert protocol['test_data_accessed'] is False
    assert protocol['seeds'] == RUNS and protocol['evaluation_seeds'] == PANEL
    assert len(cases(folder)) == 20
    assert {(c['coefficient'], c['mode'], c['outer_seed']) for c in cases(folder)} == {
        (.1, mode, seed) for mode in ('AI', 'ZI') for seed in RUNS}
    assert not list(folder.rglob('history.jsonl'))
    assert not list(folder.rglob('fits.jsonl'))
    assert not list(folder.rglob('runner.lock'))
    assert read_json(folder / 'status.json')['state'] == 'prepared'
    for case in cases(folder):
        child = folder / case['folder']
        saved = read_json(child / 'settings.json')['config']
        assert read_json(child / 'status.json')['state'] == 'prepared'
        assert saved['iota3'] == .1 / np.sqrt(48)
        assert saved['iota1'] == 10. and saved['iota2'] == 1.
        assert saved['modes'] == [case['mode']]
        assert saved['outer_seeds'] == [case['outer_seed']]
        assert saved['evaluation_seeds'] == PANEL
        assert saved['evaluation_steps'] == [0, 2, 6]
        assert saved['sqp_steps'] == 6
        changed = {'iota3', 'modes', 'outer_seeds', 'evaluation_seeds',
                   'evaluation_steps', 'sqp_steps', 'experiment_name'}
        for key in saved.keys() - changed:
            expected = list(before[key]) if isinstance(before[key], tuple) else before[key]
            assert saved[key] == expected
        assert case['command'][2:4] == ['-m', 'experiments.run']
        assert '--resume' in case['command']
    state = df_ssqp.initialize()
    for key, expected in state.items():
        np.testing.assert_array_equal(protocol['initial_state'][key], expected)
    assert not fixture.calls


def test_exact_10000_step_main_budget(main_context, monkeypatch):
    monkeypatch.setattr(config, 'probe_main_steps', 10000)
    monkeypatch.setattr(config, 'probe_main_evaluation_steps', POINTS)
    folder = prepare(main_context.root / 'budget')
    protocol = read_json(folder / 'protocol.json')
    assert len(POINTS) == 29
    assert protocol['budget'] == {
        'optimization_fits': 400000, 'evaluation_fits': 11600, 'total_fits': 411600}
    assert read_json(folder / 'budget.json') == protocol['budget']
    assert all(c['budget'] == {'optimization_fits': 20000, 'evaluation_fits': 580,
                               'total_fits': 20580} for c in cases(folder))
    assert not main_context.calls


@pytest.mark.parametrize('mode', ['AI', 'ZI'])
def test_native_main_resume_is_identical_to_fresh_continuous(main_context, mode):
    fixture = main_context
    folder = prepare(fixture.root / 'main')
    case = next(c for c in cases(folder) if c['mode'] == mode and c['outer_seed'] == RUNS[0])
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
    history = fixture.native.read_journal(child / f'{mode}_{RUNS[0]}/history.jsonl')
    assert history[1]['metrics']['b'] == .1 / np.sqrt(48)
    assert history[1]['metrics']['beta'] == 1.
    for event in fixture.native.read_journal(child / f'{mode}_{RUNS[0]}/fits.jsonl'):
        if event['event'] == 'done':
            assert (event['seed'] < 2**32) == event['key'].startswith('eval:')


def test_rademacher_probe_and_shared_pair_randomness_stay_unchanged(main_context):
    initial = df_ssqp.initialize()
    traces = []
    for mode in ('AI', 'ZI'):
        calls = []

        def loss(w, seed):
            calls.append((w.copy(), seed))
            return float(1.e-6 * np.mean((w - np.linspace(-1, 1, 48))**2))

        with shared.settings(iota3=.1 / np.sqrt(48)):
            _, trace = df_ssqp.step(initial, RUNS[0], mode, loss)
        assert len(calls) == 2 and calls[0][1] == calls[1][1]
        assert calls[0][1] >= 2**32 and calls[0][1] not in PANEL
        assert set(trace['delta']) <= {-1., 1.}
        assert np.linalg.norm(trace['delta']) == np.sqrt(48)
        for name in ('w_plus', 'w_minus'):
            np.testing.assert_allclose(np.linalg.norm(trace[name] - initial['w']), .1,
                                       rtol=2.e-14, atol=2.e-16)
        traces.append(trace)
    np.testing.assert_array_equal(traces[0]['delta'], traces[1]['delta'])
    assert traces[0]['seed'] == traces[1]['seed']
    assert not set(RUNS) & set(config.pilot_run_seeds)
    assert not set(PANEL) & set(config.pilot_evaluation_seeds)
    assert not set(RUNS) & set(PANEL)


def test_main_report_retains_all_ten_runs_without_selecting_new_coefficient(main_context):
    folder = prepare(main_context.root / 'report')
    fake_final_panels(folder)
    result = shared.report(folder)
    assert result['selection']['all_cases_attempted_and_terminal'] is True
    for mode in ('AI', 'ZI'):
        report = result['selection']['methods'][mode]
        assert report['lowest_mse_complete_coefficient'] is None
        candidate, = report['candidates']
        assert candidate['coefficient'] == .1 and candidate['complete'] is True
        assert candidate['final']['runs'] == 10


@pytest.mark.parametrize('field,values', [
    ('outer_seeds', [66102401]),
    ('evaluation_seeds', [47102401]),
])
def test_main_rejects_pilot_seed_overlap_before_creating_output(main_context, monkeypatch, field, values):
    monkeypatch.setattr(config, field, values)
    folder = main_context.root / 'invalid'
    before = public_config()
    with pytest.raises(ValueError):
        prepare(folder)
    assert not folder.exists()
    assert public_config() == before
    assert not main_context.calls


def test_main_flag_requires_probe_and_never_overwrites_prepared_data(main_context):
    with pytest.raises(ValueError):
        shared.prepare(main_context.root / 'bad', main=True)
    assert not (main_context.root / 'bad').exists()
    folder = prepare(main_context.root / 'existing')
    expected = (folder / 'protocol.json').read_bytes()
    with pytest.raises(FileExistsError):
        prepare(folder)
    assert (folder / 'protocol.json').read_bytes() == expected
    assert not main_context.calls


def test_main_entry_point_checks_reference_before_preparing_new_cases(main_context, monkeypatch):
    import importlib
    import json
    from pathlib import Path
    entry = importlib.import_module('experiments.probe_main')
    folder = main_context.root / 'entry_point'
    reference = main_context.root / 'previous_completed'
    checked = []

    def metadata(source):
        assert not folder.exists()
        checked.append(Path(source))
        return {'fixture': 'frozen reference metadata'}

    def forbidden(*args, **kwargs):
        pytest.fail('The entry point must only prepare, not fit or launch.')

    monkeypatch.setattr(entry, 'reference_metadata', metadata)
    monkeypatch.setattr(main_context.native, 'evaluate', forbidden)
    monkeypatch.setattr(main_context.native, 'execute', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    before = public_config()
    output = entry.prepare(folder, reference=reference)
    assert output == folder
    assert checked == [reference]
    assert len(cases(output)) == 20
    assert 'frozen reference metadata' in json.dumps(read_json(output / 'protocol.json'))
    assert public_config() == before
    assert not main_context.calls


def test_invalid_reference_stops_main_entry_point_before_output(main_context, monkeypatch):
    import importlib
    entry = importlib.import_module('experiments.probe_main')
    folder = main_context.root / 'invalid_reference'

    def invalid(source):
        raise ValueError('Reference is not complete.')

    monkeypatch.setattr(entry, 'reference_metadata', invalid)
    with pytest.raises(ValueError, match='Reference'):
        entry.prepare(folder, reference=main_context.root / 'incomplete')
    assert not folder.exists()
    assert not main_context.calls
