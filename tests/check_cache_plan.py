"""Check converter and runtime slot planning at the exact fixture RAM floor."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from convert_lfm25 import plan as lfm_plan
from convert_ling import plan as ling_plan


def check(engine, directory):
    cfg = json.loads((directory / 'cfg.json').read_text())
    sizes = [0] * cfg['n_layers']
    for line in (directory / 'manifest.txt').read_text().splitlines():
        if line.startswith('eszl '):
            _, layer, size, *_ = line.split()
            sizes[int(layer)] = int(size)
    plan = {'lfm25': lfm_plan, 'ling': ling_plan}[engine]
    args = (cfg, (directory / 'dense.bin').stat().st_size, sizes, cfg['ctx'])
    floor = plan(*args, 1)['min_ram_gb']
    for delta, fits in [(0, True), (-1 / 2**30, False)]:
        budget = floor + delta
        p = plan(*args, budget)
        slots = cfg['topk'] if fits else cfg['topk'] - 1
        assert p['slots_per_layer'] == slots and p['ok'] == fits
        assert p['cache_bytes'] == slots * sum(sizes)
        run = subprocess.run([f'./{engine}', directory, '--ram', str(budget),
                              '--check', '--kv', 'off', '--batch', '3'],
                             capture_output=True, text=True)
        expected = f'{slots} slots/layer' if fits else 'below topk='
        assert (run.returncode == 0) == fits and expected in run.stderr, run.stderr + run.stdout
    print(f'{engine}: cache floor fits top-k exactly; one byte less is rejected')


if __name__ == '__main__':
    check(sys.argv[1], Path(sys.argv[2]))
