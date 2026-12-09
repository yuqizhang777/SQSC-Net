"""Verify the downloaded release against its file manifest."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
for row in manifest:
    p=root/row['file']
    assert p.is_file(), row['file']
    assert p.stat().st_size==row['bytes'], row['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'], row['file']
print(f'PASS: {len(manifest)} files match the manifest.')
