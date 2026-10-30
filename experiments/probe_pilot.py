"""Fresh probe-coefficient pilot, sharing the existing pilot queue and reporter.

python -m experiments.probe_pilot --output runs/<pilot>
python -m experiments.probe_pilot --launch runs/<pilot> --workers 8
python -m experiments.probe_pilot --report runs/<pilot>
"""
import argparse
from pathlib import Path
import subprocess
import sys

from experiments import averaging_pilot as pilot


def prepare(folder):
    folder = pilot.prepare(folder, probe=True)
    protocol = pilot.read(folder / 'protocol.json')
    protocol['entry_point_sha256'] = pilot.digest(Path(__file__))
    pilot.df_runner.save_json(folder / 'protocol.json', protocol)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--launch', type=Path)
    group.add_argument('--report', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.output:
        print(prepare(args.output))
    elif args.report:
        print(pilot.report(args.report)['selection'])
    else:
        folder = args.launch.resolve()
        with (folder / 'queue.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.averaging_pilot',
                '--work', str(folder), '--workers', str(args.workers)], cwd=pilot.ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Background queue {process.pid}; {folder}')


if __name__ == '__main__':
    main()
