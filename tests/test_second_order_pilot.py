"""Second-order pilot preparation/validation: no training or worker launches."""

import copy
import csv
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import config
from experiments import run, second_order, second_order_pilot as pilot
from experiments.pilot import public_config


@pytest.fixture
def prepared_context(monkeypatch, tmp_path):
    metadata = (run.ROOT / 'data/processed/metadata.json').read_text()
    for key, value in public_config().items():
        monkeypatch.setattr(config, key, copy.deepcopy(value))
    data = tmp_path / 'data/processed'
    data.mkdir(parents=True)
    (data / 'metadata.json').write_text(metadata)
    # Preparation checks metadata and fingerprints; it must never load/train models.
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    monkeypatch.setattr(second_order, 'ROOT', tmp_path)
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    monkeypatch.setattr(second_order, 'fingerprints', lambda: {'native': 'fixture'})
    monkeypatch.setattr(pilot, 'fingerprints', lambda: {'supervisor': 'fixture'})
    monkeypatch.setattr(subprocess, 'run', lambda command, **kwargs:
                        SimpleNamespace(stdout='fixture-revision\n' if command[1] == 'rev-parse' else ''))

    def forbidden(*args, **kwargs):
        pytest.fail('Pilot preparation or reporting must not fit or launch.')

    monkeypatch.setattr(run, 'evaluate', forbidden)
    monkeypatch.setattr(second_order, 'execute', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    return tmp_path


@pytest.mark.parametrize('explicit_floor', [None, 1.0])
def test_prepare_frozen_18_cases_exact_budget_and_no_launch(prepared_context, explicit_floor):
    before = public_config()
    floor = .001 if explicit_floor is None else explicit_floor
    options = {} if explicit_floor is None else {'hessian_lower': explicit_floor}
    folder = pilot.prepare(prepared_context / 'pilot', **options)
    protocol = pilot.validate(folder, fresh=True)
    assert protocol['hessian_lower'] == floor and protocol['hessian_upper'] == 1000.
    assert public_config() == before
    assert protocol['coefficients'] == [.1, 1, 10]
    assert protocol['steps'] == 5000
    assert protocol['seeds'] == [66102401, 66102402, 66102403]
    assert protocol['evaluation_seeds'] == list(range(47102401, 47102421))
    assert protocol['evaluation_steps'] == [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3500, 5000]
    assert protocol['budget'] == {'optimization_fits': 360000, 'evaluation_fits': 5040,
                                  'inference_fits': 72, 'total_fits': 365112}
    assert protocol['inherited_fits'] == 0 and protocol['all_fresh']
    assert not protocol['test_data_accessed']
    assert pilot.read(folder / 'status.json') == {'state': 'prepared', 'pid': None}
    assert len(protocol['cases']) == 18
    expected = {(coefficient, mode, seed) for coefficient in (.1, 1, 10)
                for mode in ('AI', 'ZI') for seed in protocol['seeds']}
    assert {(c['coefficient'], c['mode'], c['outer_seed']) for c in protocol['cases']} == expected
    assert not set(protocol['seeds']) & set(before['outer_seeds'])
    assert not set(protocol['evaluation_seeds']) & set(before['evaluation_seeds'])
    for case in protocol['cases']:
        child = folder / case['folder']
        saved = pilot.read(child / 'settings.json')
        child_config = saved['config']
        assert child_config['modes'] == [case['mode']]
        assert child_config['outer_seeds'] == [case['outer_seed']]
        assert child_config['iota1'] == case['coefficient']
        assert child_config['iota3'] == .1 / np.sqrt(48)
        np.testing.assert_array_equal(protocol['initial_state']['B_bar'], np.eye(48))
        np.testing.assert_array_equal(protocol['initial_state']['Q'], np.zeros((48, 48)))
        for key in ('iota2', 'p1', 'p2', 'p3', 'sigma', 'epsilon', 'psi', 'p', 'L_f', 'L_c',
                    'initialization_seed', 'lambda_initial', 'gradient_average_initial',
                    'jacobian_average_initial', 'tau_initial', 'nu_initial', 'training_steps',
                    'learning_rate', 'batch_size', 'hidden_width', 'standardize', 'torch_threads'):
            assert child_config[key] == before[key]
        assert child_config['evaluation_seeds'] == protocol['evaluation_seeds']
        assert child_config['evaluation_steps'] == protocol['evaluation_steps']
        assert saved['algorithm'] == 'second_order' and saved['second_probe'] == 'b_tilde=b'
        assert saved['hessian_bounds'] == {'lower': floor, 'upper': 1000.0}
        assert case['command'] == [sys.executable, '-u', '-m', 'experiments.second_order', '--resume', str(child)]
        assert case['budget'] == {'optimization_fits': 20000, 'evaluation_fits': 280,
                                  'inference_fits': 4, 'total_fits': 20284}
        assert set(p.name for p in child.iterdir()) == {'settings.json', 'budget.json', 'status.json'}
    assert not list(folder.rglob('fits.jsonl'))
    assert not list(folder.rglob('history.jsonl'))
    assert not list(folder.rglob('runner.lock'))
    assert public_config() == before
    with pytest.raises(FileExistsError):
        pilot.prepare(folder)


@pytest.mark.parametrize('floor', [0., -1., np.nan, np.inf, 1001.])
def test_invalid_hessian_floor_rejected_before_preparation(prepared_context, floor):
    folder = prepared_context / 'invalid'
    with pytest.raises(ValueError, match='Hessian bounds'):
        pilot.prepare(folder, hessian_lower=floor)
    assert not folder.exists()


def test_hessian_floor_cannot_override_frozen_launch(prepared_context, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['second_order_pilot', '--launch', str(prepared_context),
                                    '--hessian-lower', '1'])
    with pytest.raises(SystemExit) as err:
        pilot.main()
    assert err.value.code == 2


def test_floor_one_parent_and_child_cannot_disagree(prepared_context):
    folder = pilot.prepare(prepared_context / 'floor_one', hessian_lower=1.)
    protocol = pilot.read(folder / 'protocol.json')
    case = protocol['cases'][0]
    path = folder / case['folder'] / 'settings.json'
    saved = pilot.read(path)
    saved['hessian_bounds']['lower'] = .001
    run.save_json(path, saved)
    case['settings_sha256'] = pilot.digest(path)
    run.save_json(folder / 'protocol.json', protocol)
    with pytest.raises(ValueError, match='Frozen child settings'):
        pilot.validate(folder)


@pytest.mark.parametrize('tamper', ['grid', 'command', 'budget', 'settings', 'algorithm',
                                   'second_probe', 'hessian_bounds', 'parent_bounds', 'source'])
def test_preflight_rejects_tampered_protocol_or_settings(prepared_context, monkeypatch, tamper):
    folder = pilot.prepare(prepared_context / 'tamper')
    protocol = pilot.read(folder / 'protocol.json')
    case = protocol['cases'][0]
    child = folder / case['folder']
    settings_path = child / 'settings.json'
    saved = pilot.read(settings_path)
    if tamper == 'grid':
        protocol['cases'].pop()
    elif tamper == 'command':
        case['command'][-1] = '/other/folder'
    elif tamper == 'budget':
        altered = dict(case['budget'], optimization_fits=20001)
        run.save_json(child / 'budget.json', altered)
    elif tamper == 'parent_bounds':
        protocol['hessian_lower'] = 0.01
    elif tamper == 'source':
        monkeypatch.setattr(second_order, 'fingerprints', lambda: {'native': 'changed'})
    else:
        if tamper == 'settings':
            saved['config']['iota1'] = 33
        elif tamper == 'algorithm':
            saved['algorithm'] = 'first_order'
        elif tamper == 'second_probe':
            saved['second_probe'] = 'different'
        else:
            saved['hessian_bounds']['lower'] = .01
        # Even a consistent settings-file hash cannot justify an incorrect case.
        run.save_json(settings_path, saved)
        case['settings_sha256'] = pilot.digest(settings_path)
    run.save_json(folder / 'protocol.json', protocol)
    with pytest.raises(ValueError):
        pilot.validate(folder)
    assert not list(folder.rglob('fits.jsonl'))


def test_no_global_config_side_effect_on_partial_preparation_error(prepared_context, monkeypatch):
    before = public_config()
    native_prepare = second_order.prepare
    calls = 0

    def fail_on_second(folder, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            config.iota1 = 999
            config.outer_seeds.append(999)
            raise RuntimeError('simulated preparation failure')
        return native_prepare(folder, **kwargs)

    monkeypatch.setattr(second_order, 'prepare', fail_on_second)
    target = prepared_context / 'partial'
    with pytest.raises(RuntimeError, match='simulated'):
        pilot.prepare(target)
    assert public_config() == before
    assert pilot.read(target / 'status.json')['state'] == 'preparation_failed'
    assert not list(target.rglob('fits.jsonl'))


def test_rejects_overlapping_pilot_seed_labels_before_preparation(prepared_context, monkeypatch):
    monkeypatch.setattr(config, 'pilot_evaluation_seeds', list(config.evaluation_seeds))
    target = prepared_context / 'bad_seeds'
    with pytest.raises(ValueError, match='separate'):
        pilot.prepare(target)
    assert not target.exists()


def test_report_failed_and_incomplete_candidates_never_selected(prepared_context):
    folder = pilot.prepare(prepared_context / 'report')
    protocol = pilot.read(folder / 'protocol.json')
    seed0 = protocol['seeds'][0]
    incomplete = (.1, 'AI', seed0)
    failure = (.1, 'ZI', seed0)
    for case in protocol['cases']:
        key = (case['coefficient'], case['mode'], case['outer_seed'])
        child = folder / case['folder']
        if key == failure:
            run.save_json(child / 'status.json', {'state': 'failed', 'pid': None, 'k': 12,
                                                 'error': 'simulated numerical exception'})
            continue
        run.save_json(child / 'status.json', {'state': 'completed', 'pid': None, 'k': protocol['steps']})
        run_dir = child / f"{case['mode']}_{case['outer_seed']}"
        run_dir.mkdir()
        n = len(protocol['evaluation_seeds'])
        run.write_csv(run_dir / 'evaluations.csv', [{'k': protocol['steps'],
            'evaluation_fits': n if key != incomplete else n - 1,
            'panel_complete': key != incomplete, 'mean_mse': case['coefficient'],
            'feasibility': 1e-5}])

    result = pilot.report(folder)
    assert result['selection']['all_cases_attempted_and_terminal']
    for mode in ('AI', 'ZI'):
        method = result['selection']['methods'][mode]
        best = method['lowest_mse_complete_coefficient']
        assert best == 1
        candidate = next(c for c in method['candidates'] if c['coefficient'] == .1)
        assert not candidate['complete']
        assert candidate['final']['runs'] == 2
        assert candidate['failed_runs'] == (1 if mode == 'ZI' else 0)
    assert any(c['error'] == 'simulated numerical exception' for c in result['cases'])
    assert 'failed' in (folder / 'per_case.json').read_text()

    # A genuinely unfinished case also suppresses all provisional selections.
    first_case = folder / protocol['cases'][0]['folder']
    run.save_json(first_case / 'status.json', {'state': 'paused', 'pid': None, 'k': 100})
    result = pilot.report(folder)
    assert not result['selection']['all_cases_attempted_and_terminal']
    assert all(m['lowest_mse_complete_coefficient'] is None
               for m in result['selection']['methods'].values())


def test_report_diagnostics_from_saved_history_and_inference(prepared_context):
    folder = pilot.prepare(prepared_context / 'diagnostics')
    protocol = pilot.read(folder / 'protocol.json')
    case = protocol['cases'][0]
    target = folder / case['folder'] / f"{case['mode']}_{case['outer_seed']}"
    target.mkdir()
    run.write_csv(target / 'history.csv', [
        {'k': 0, 'feasibility': 0.},
        {'k': 1, 'feasibility': .2, 'tau': 1., 'nu': .01, 's': .1, 'update_norm': .5,
         'hessian_active': True, 'hessian_norm_capped': False},
        {'k': 2, 'feasibility': .1, 'tau': .1, 'nu': 1e-6, 's': 1e-8, 'update_norm': 1e-4,
         'hessian_active': True, 'hessian_norm_capped': True},
    ])
    inference = target / 'inference'
    inference.mkdir()
    run.save_json(inference / f"{protocol['steps']}.json", {
        'k': protocol['steps'], 'ci_lower': [-.1, -.2], 'ci_upper': [.1, .2],
    })
    pilot.report(folder)
    with (folder / 'diagnostics.csv').open() as handle:
        row = next(csv.DictReader(handle))
    assert int(row['history_k']) == 2
    assert float(row['max_feasibility']) == .2 and float(row['last_feasibility']) == .1
    assert float(row['last_tau']) == .1 and float(row['last_nu']) == 1e-6 and float(row['last_s']) == 1e-8
    assert int(row['hessian_active_count']) == 2 and int(row['hessian_norm_capped_count']) == 1
    assert float(row['mean_ci_width']) == pytest.approx(.3)
    assert float(row['max_ci_width']) == pytest.approx(.4)
