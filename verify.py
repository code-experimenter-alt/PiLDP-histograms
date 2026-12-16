"""Check the contents of the extracted archive against FILE_MANIFEST.json."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
entries = json.loads((base / 'FILE_MANIFEST.json').read_text(encoding='utf-8'))
for relative, row in entries.items():
    p = base / relative
    if p.is_symlink() or base not in p.resolve().parents or not p.is_file():
        raise ValueError(relative)
    with p.open('rb') as stream:
        h = hashlib.sha256()
        for data in iter(lambda: stream.read(1 << 20), b''):
            h.update(data)
    if p.stat().st_size != row['bytes'] or h.hexdigest() != row['sha256']:
        raise ValueError(relative)
print('Verified', len(entries), 'files')
