"""Prepare the common-probe main experiment; no training or launch on preparation.

python -m experiments.probe_main --output runs/<main>
Later authorized execution uses the existing averaging_pilot queue --launch.
"""
import argparse
import csv
from math import sqrt
from pathlib import Path

import config
from experiments import averaging_pilot as pilot
from experiments import zo_rsgd, mistp


def reference_metadata(source):
    """Pin completed comparisons in place; never copy their fits or histories."""
    source = Path(source).resolve()
    result = {'source': str(source), 'campaigns': [], 'files_sha256': {}}
    common = ('dimension', 'initialization_seed', 'outer_seeds', 'evaluation_seeds',
              'iota1', 'iota2', 'p1', 'p2', 'p3', 'sigma', 'epsilon', 'L_f', 'L_c',
              'jacobian_lower', 'jacobian_upper', 'psi', 'p', 'lambda_initial',
              'gradient_average_initial', 'jacobian_average_initial', 'tau_initial', 'nu_initial',
              'hidden_width', 'activation', 'initialization_gain', 'neural_bias_initial',
              'linear_beta_initial', 'learning_rate', 'training_steps', 'batch_size',
              'adam_betas', 'adam_epsilon', 'minibatch_policy', 'standardize',
              'standardization_ddof', 'dtype', 'device', 'torch_threads')
    for name, runner, prefix, calls in [('df_ai', pilot.df_runner, '', 2),
            ('df_zi', pilot.df_runner, '', 2), ('zo_rsgd', zo_rsgd, 'zo_rsgd_', 2),
            ('mistp', mistp, 'mistp_', 3)]:
        child = source / name
        saved = pilot.read(child / 'settings.json'); cfg = saved['config']
        if pilot.read(child / 'status.json')['state'] != 'completed':
            raise ValueError(f'Reference is incomplete: {name}')
        if saved['sha256'] != runner.fingerprints() or saved['runtime'] != pilot.df_runner.runtime():
            raise ValueError(f'Reference source/data/runtime changed: {name}')
        for key in common:
            expected = getattr(config, key)
            expected = list(expected) if isinstance(expected, tuple) else expected
            if cfg[key] != expected:
                raise ValueError(f'Reference differs in {key}: {name}')
        if prefix and (cfg[prefix + 'run_seeds'] != config.outer_seeds
                       or cfg[prefix + 'evaluation_seeds'] != config.evaluation_seeds):
            raise ValueError(f'Reference method-specific seeds differ: {name}')
        horizon = cfg[prefix + 'steps' if prefix else 'sqp_steps']
        points = cfg[prefix + 'evaluation_steps']
        if horizon != config.probe_main_steps or not set(config.probe_main_evaluation_steps) <= set(points):
            raise ValueError(f'Reference horizon/checkpoints differ: {name}')
        if not prefix and (cfg['iota3'] != 1 / sqrt(config.dimension)
                           or points != config.probe_main_evaluation_steps):
            raise ValueError(f'Reference must be the original unit-radius probe: {name}')
        files = [child / p for p in ('settings.json', 'status.json', 'summary.csv')]
        for seed in config.outer_seeds:
            relative = (f'{name[-2:].upper()}_{seed}' if not prefix else
                        f'run_{seed}' if name == 'zo_rsgd' else
                        f"alpha_{float(cfg['mistp_alphas'][0])}/run_{seed}")
            path = child / relative / 'evaluations.csv'
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if ([int(r['k']) for r in rows] != points or any(
                    r['panel_complete'] != 'True' or int(r['evaluation_fits']) != len(config.evaluation_seeds)
                    for r in rows)):
                raise ValueError(f'Reference reporting panel is incomplete: {path}')
            files.append(path)
        result['campaigns'].append({'name': name, 'source': str(child),
            'steps': horizon, 'fits_per_step': calls, 'optimization_fits_per_run': calls * horizon,
            'equal_budget_step': (2 * horizon) // calls})
        result['files_sha256'].update({str(p): pilot.digest(p) for p in files})
    return result


def prepare(folder, reference=None):
    source = Path(reference) if reference is not None else pilot.ROOT / config.probe_main_reference
    references = reference_metadata(source)
    folder = pilot.prepare(folder, probe=True, main=True)
    protocol = pilot.read(folder / 'protocol.json')
    protocol.update(entry_point_sha256=pilot.digest(Path(__file__)), references=references,
        note='Fixed common probe coefficient; no coefficient selection. References stay unchanged. '
             'Existing main seeds provide pairing; these validation results are not a held-out test.')
    pilot.df_runner.save_json(folder / 'protocol.json', protocol)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Prepared only; no training started: {prepare(args.output)}')
