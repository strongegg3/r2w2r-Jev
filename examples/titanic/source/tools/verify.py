"""Verify all distributed files using only Python's standard library."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    errors, checked = [], 0
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf8').splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT / name
        if not path.is_file():
            errors.append(f'Missing {name}')
        elif digest(path) != expected:
            errors.append(f'Changed {name}')
        checked += 1
    if not checked:
        raise ValueError('The manifest is empty')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'OK: {checked} distributed files match SHA256SUMS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
