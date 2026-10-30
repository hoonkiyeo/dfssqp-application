"""Fresh averaging pilot: preparation, literal schedules and native resume checks."""
import copy
import csv
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

import config
from experiments import averaging_pilot as pilot


def read_json(path):
    return json.loads(path.read_text())


def public_config():
    return {k: copy.deepcopy(v) for k, v in vars(config).items()
            if not k.startswith('_') and not callable(v)}


@pytest.fixture
def context(monkeypatch, tmp_path):
    native = pilot.df_runner
    metadata = (native.ROOT / 'data/processed/metadata.json').read_text()
    for key, value in public_config().items():
        monkeypatch.setattr(config, key, copy.deepcopy(value))
    overrides = {
        'averaging_pilot_iota2s': (.01, .1, 1., 10.),
        'averaging_pilot_steps': 6,
        'averaging_pilot_evaluation_steps': [0, 2, 6],
        'pilot_run_seeds': [66102401, 66102402, 66102403],
        'pilot_evaluation_seeds': [47102401, 47102402],
        'iota1': 10., 'iota2': 1., 'iota3': 1 / np.sqrt(48),
    }
    for key, value in overrides.items():
        monkeypatch.setattr(config, key, value, raising=False)
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    monkeypatch.setattr(native, 'ROOT', tmp_path)
    monkeypatch.setattr(native, 'fingerprints', lambda: {'fixture': 'fixed'})
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw:
                        SimpleNamespace(stdout='fixture', stderr='', returncode=0))
    data = tmp_path / 'data/processed'
    data.mkdir(parents=True)
    (data / 'metadata.json').write_text(metadata)
    for split in ('training', 'validation'):
        np.savez(data / f'{split}.npz', z=np.zeros((64, 48)), u=np.zeros(64), y=np.zeros(64))
    calls = []

    def loss(w, seed, training, validation):
        calls.append((np.asarray(w).copy(), int(seed)))
        target = np.linspace(-1., 1., len(w))
        return float(1.e-6 * np.mean((np.asarray(w) - target)**2) + (seed % 17) * 1.e-8)

    monkeypatch.setattr(native, 'evaluate', loss)
    return SimpleNamespace(root=tmp_path, native=native, calls=calls, loss=loss)


def cases(folder):
    return read_json(folder / 'protocol.json')['cases']


def science(folder):
    result = {}
    for p in sorted(folder.rglob('history.jsonl')):
        result[str(p.relative_to(folder))] = pilot.df_runner.read_journal(p)
    for p in sorted(folder.rglob('fits.jsonl')):
        result[str(p.relative_to(folder))] = {
            e['key']: (e['seed'], e['w_sha256'], e['mse'])
            for e in pilot.df_runner.read_journal(p) if e['event'] == 'done'}
    return result


def test_all_24_cases_are_fresh_without_launch_or_fit(context, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('Preparation must not fit or launch.')
    monkeypatch.setattr(context.native, 'evaluate', forbidden)
    monkeypatch.setattr(context.native, 'execute', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    before = public_config()
    folder = pilot.prepare(context.root / 'prepared')
    assert public_config() == before
    assert len(cases(folder)) == 24
    assert not list(folder.rglob('history.jsonl'))
    assert not list(folder.rglob('fits.jsonl'))
    assert read_json(folder / 'status.json')['state'] == 'prepared'
    expected = {(c, m, s) for c in (.01, .1, 1., 10.) for m in ('AI', 'ZI')
                for s in before['pilot_run_seeds']}
    assert {(c['coefficient'], c['mode'], c['outer_seed']) for c in cases(folder)} == expected
    for c in cases(folder):
        saved = read_json(folder / c['folder'] / 'settings.json')['config']
        assert saved['iota2'] == c['coefficient']
        assert saved['modes'] == [c['mode']]
        assert saved['outer_seeds'] == [c['outer_seed']]
        assert saved['evaluation_seeds'] == before['pilot_evaluation_seeds']
        assert saved['evaluation_steps'] == [0, 2, 6]
        for k in ('iota1', 'iota3', 'p1', 'p2', 'p3', 'initialization_seed',
                  'gradient_average_initial', 'jacobian_average_initial',
                  'training_steps', 'learning_rate', 'batch_size', 'hidden_width'):
            assert saved[k] == before[k]
        assert c['command'][2:4] == ['-m', 'experiments.run']
        assert '--resume' in c['command']


def test_fresh_10000_step_budget(context, monkeypatch):
    monkeypatch.setattr(config, 'averaging_pilot_steps', 10000)
    monkeypatch.setattr(config, 'averaging_pilot_evaluation_steps',
                        [0, 100, 500, 1000, 2000, 3500, 5000, 6500, 8000, 10000])
    monkeypatch.setattr(config, 'pilot_evaluation_seeds', list(range(47102401, 47102421)))
    folder = pilot.prepare(context.root / 'budget')
    expected = {'optimization_fits': 480000, 'evaluation_fits': 4800, 'total_fits': 484800}
    assert read_json(folder / 'protocol.json')['budget'] == expected
    assert read_json(folder / 'budget.json') == expected
    for key, value in expected.items():
        assert sum(c['budget'][key] for c in cases(folder)) == value
    assert not context.calls


@pytest.mark.parametrize('mode', ['AI', 'ZI'])
@pytest.mark.parametrize('coefficient', [.01, .1, 1., 10.])
def test_native_pause_resume_matches_fresh_continuous_and_keeps_beta(context, mode, coefficient):
    folder = pilot.prepare(context.root / 'pilot')
    chosen = next(c for c in cases(folder) if c['mode'] == mode
                  and c['coefficient'] == coefficient and c['outer_seed'] == 66102401)
    child = folder / chosen['folder']
    cfg = read_json(child / 'settings.json')['config']
    with pilot.settings(**cfg):
        reference = context.native.prepare(context.root / 'continuous')
    context.native.execute(reference)
    expected = science(reference)
    context.native.execute(child, stop_after=1)
    assert read_json(child / 'status.json')['state'] == 'paused'
    context.native.execute(child)
    assert science(child) == expected
    n_calls = len(context.calls)
    context.native.execute(child)
    assert len(context.calls) == n_calls
    history = context.native.read_journal(child / f'{mode}_66102401/history.jsonl')
    assert history[1]['metrics']['beta'] == coefficient
    if coefficient == 10.:
        assert history[1]['metrics']['beta'] > 1  # No beta clipping/first-step override.
    events = context.native.read_journal(child / f'{mode}_66102401/fits.jsonl')
    for e in events:
        if e['event'] == 'done':
            assert (e['seed'] < 2**32) == e['key'].startswith('eval:')


def test_failed_prepare_restores_global_settings(context, monkeypatch):
    before = public_config()
    real = context.native.prepare
    n = 0

    def failing(*a, **kw):
        nonlocal n
        n += 1
        if n == 2:
            config.iota1 = 999.
            config.outer_seeds.append(999)
            raise RuntimeError('simulated preparation failure')
        return real(*a, **kw)

    monkeypatch.setattr(context.native, 'prepare', failing)
    with pytest.raises(RuntimeError, match='simulated'):
        pilot.prepare(context.root / 'failure')
    assert public_config() == before
    assert not context.calls


def fake_final_panels(folder, missing=None, failed=None):
    protocol = read_json(folder / 'protocol.json')
    for c in cases(folder):
        key = (c['coefficient'], c['mode'], c['outer_seed'])
        child = folder / c['folder']
        status = 'failed' if key == failed else 'completed'
        pilot.df_runner.save_json(child / 'status.json', {'state': status, 'pid': None})
        if key in (missing, failed):
            continue
        run = child / f'{c["mode"]}_{c["outer_seed"]}'
        run.mkdir(parents=True)
        offset = protocol['seeds'].index(c['outer_seed'])
        row = {'k': protocol['steps'], 'evaluation_fits': len(protocol['evaluation_seeds']),
               'panel_complete': True, 'mean_mse': 1 + (np.log10(c['coefficient']) + 1)**2 + offset,
               'feasibility': .001 * (offset + 1)}
        with (run / 'evaluations.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row));w.writeheader();w.writerow(row)


def test_report_keeps_incomplete_and_failed_cases_visible(context):
    folder = pilot.prepare(context.root / 'report')
    fake_final_panels(folder, missing=(.01, 'AI', 66102401), failed=(.1, 'ZI', 66102401))
    result = pilot.report(folder)
    with (folder / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    for coefficient, mode in ((.01, 'AI'), (.1, 'ZI')):
        row = next(r for r in rows if float(r['coefficient']) == coefficient
                   and r['mode'] == mode and int(r['k']) == 6)
        assert int(row['runs']) == 2
    text = (folder / 'per_case.json').read_text()
    assert 'failed' in text
    for coefficient, mode in ((.01, 'AI'), (.1, 'ZI')):
        candidate = next(c for c in result['selection']['methods'][mode]['candidates']
                         if c['coefficient'] == coefficient)
        assert not candidate['complete']
        assert result['selection']['methods'][mode]['lowest_mse_complete_coefficient'] != coefficient
    failed = next(c for c in result['selection']['methods']['ZI']['candidates']
                  if c['coefficient'] == .1)
    assert failed['failed_runs'] == 1


def test_report_rejects_frozen_setting_changes(context):
    folder = pilot.prepare(context.root / 'changed')
    child = folder / cases(folder)[0]['folder']
    p = child / 'settings.json'
    j = read_json(p);j['config']['iota2'] = 123.;p.write_text(json.dumps(j))
    with pytest.raises(ValueError, match='settings|Settings|changed|Changed'):
        pilot.report(folder)


def replace_with_dummy_commands(folder, failed_index=None):
    """Queue tests execute only tiny status writers, never a model or native runner."""
    path = folder / 'protocol.json'
    protocol = read_json(path)
    code = (
        'import json,os,sys; from pathlib import Path; '
        'p=Path(sys.argv[1]); failed=sys.argv[2]=="failed"; '
        '(p/"attempted.json").write_text(json.dumps({"pid":os.getpid()})); '
        '(p/"status.json").write_text(json.dumps({"state":"failed" if failed else "completed", '
        '"pid":os.getpid(),"k":6})); '
        'sys.exit(1 if failed else 0)'
    )
    for i, case in enumerate(protocol['cases']):
        case['command'] = [sys.executable, '-c', code, str(folder / case['folder']),
                           'failed' if i == failed_index else 'completed']
    path.write_text(json.dumps(protocol))


def speed_up_queue(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr(pilot.time, 'sleep', lambda seconds: real_sleep(.01))


def test_queue_attempts_all_24_cases_despite_one_failure(context, monkeypatch):
    folder = pilot.prepare(context.root / 'queue_failure')
    replace_with_dummy_commands(folder, failed_index=1)
    speed_up_queue(monkeypatch)
    pilot.work(folder, workers=4)
    states = [read_json(folder / c['folder'] / 'status.json')['state'] for c in cases(folder)]
    assert states.count('failed') == 1
    assert states.count('completed') == 23
    assert all((folder / c['folder'] / 'attempted.json').exists() for c in cases(folder))
    assert read_json(folder / 'status.json')['state'] == 'completed_with_failures'
    events = context.native.read_journal(folder / 'queue_events.jsonl')
    assert sum(e['event'] == 'start' for e in events) == 24
    assert sum(e['event'] == 'exit' for e in events) == 24
    active = maximum = 0
    for event in events:
        active += 1 if event['event'] == 'start' else -1
        maximum = max(maximum, active)
    assert active == 0 and maximum <= 4
    assert not context.calls


def test_preexisting_parent_pause_launches_nothing_then_resumes(context, monkeypatch):
    folder = pilot.prepare(context.root / 'queue_pause')
    replace_with_dummy_commands(folder)
    speed_up_queue(monkeypatch)
    (folder / 'PAUSE').touch()
    pilot.work(folder, workers=4)
    assert read_json(folder / 'status.json')['state'] == 'paused'
    assert not (folder / 'PAUSE').exists()
    assert not any((folder / c['folder'] / 'attempted.json').exists() for c in cases(folder))
    assert not (folder / 'queue_events.jsonl').exists()
    pilot.work(folder, workers=4)
    assert read_json(folder / 'status.json')['state'] == 'completed'
    assert all(read_json(folder / c['folder'] / 'status.json')['state'] == 'completed'
               for c in cases(folder))
    assert all((folder / c['folder'] / 'attempted.json').exists() for c in cases(folder))
    assert not context.calls
