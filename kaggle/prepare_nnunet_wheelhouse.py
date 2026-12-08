"""Build an offline delta wheelhouse in a connected copy of the target Kaggle Linux image."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


def build(out, requirements):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Run in a connected x86_64 Linux container matching the target Kaggle GPU image')
    if out.exists():
        raise FileExistsError('Choose a fresh wheelhouse directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    base = {name: version(name) for name in ('torch', 'torchvision')}
    with TemporaryDirectory(dir=out.parent) as scratch:
        staging = Path(scratch) / 'wheels'
        staging.mkdir()
        report = Path(scratch) / 'resolver.json'
        pip = [sys.executable, '-m', 'pip']
        pins = staging / 'constraints.txt'
        pins.write_text(''.join(f'{key}=={value}\n' for key, value in base.items()), encoding='utf-8')
        subprocess.run([*pip, 'install', '--dry-run', '--report', str(report), '-c', str(pins),
                        '-r', str(requirements)], check=True)
        needed = {r['metadata']['name']: r['metadata']['version']
                  for r in json.loads(report.read_text(encoding='utf-8'))['install']}
        requested = [f'{key}=={value}' for key, value in sorted(needed.items())]
        if requested:
            subprocess.run([*pip, 'wheel', '--no-deps', '--wheel-dir', str(staging), *requested], check=True)
        with pins.open('a', encoding='utf-8') as fp:
            fp.writelines(x + '\n' for x in requested)
        # Validate resolution using only prepared wheels and the target base runtime. This does not install globally.
        subprocess.run([*pip, 'install', '--dry-run', '--no-index', '--only-binary=:all:', '--find-links', str(staging),
                        '-c', str(pins), '-r', str(requirements)], check=True)
        hashes = {}
        for path in sorted(staging.iterdir()):
            with path.open('rb') as stream:
                hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        info = {'python': list(sys.version_info[:2]), 'machine': platform.machine(), 'base_torch': base,
                'wheel_packages': needed, 'sha256': hashes}
        (staging / 'nnunet-wheelhouse.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
        staging.rename(out)
    print(f'Prepared {len(requested)} Linux dependency wheels in {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--requirements', type=Path, default=Path(__file__).resolve().parents[1] / 'nnunet_comparison/requirements.txt')
    args = p.parse_args()
    build(args.out.resolve(), args.requirements.resolve())
