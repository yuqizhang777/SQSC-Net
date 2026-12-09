"""Download and safely extract the versioned 60-day training input archive."""
from pathlib import Path
import argparse,hashlib,json,os,tarfile,urllib.request

URL='https://github.com/yuqizhang777/SQSC-Net/releases/download/training-60d-v1/training_assets_60d.tar.gz'
SHA256='366ff682101f9368a92bcf964d3f46dc085b0873f55d03a3c581805ae1dd99f5'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=Path('training_data'))
    p.add_argument('--archive',type=Path,help='Use an already downloaded archive instead of fetching it')
    a=p.parse_args();dest=a.directory.resolve();dest.mkdir(parents=True,exist_ok=True)
    archive=a.archive.resolve()if a.archive else dest/'training_assets_60d.tar.gz'
    if not archive.is_file():
        if a.archive:raise FileNotFoundError(archive)
        part=archive.with_suffix('.partial')
        with urllib.request.urlopen(URL)as source,part.open('wb')as out:
            while True:
                block=source.read(4*1024*1024)
                if not block:break
                out.write(block)
        if sha(part)!=SHA256:raise ValueError('Archive checksum mismatch')
        os.replace(part,archive)
    if sha(archive)!=SHA256:raise ValueError('Archive checksum mismatch')
    with tarfile.open(archive,'r:gz')as z:
        for member in z.getmembers():
            target=(dest/member.name).resolve();target.relative_to(dest)
            if not member.isfile():raise ValueError('Only regular file members are allowed')
            target.parent.mkdir(parents=True,exist_ok=True)
            data=z.extractfile(member).read()
            if target.exists() and target.read_bytes()!=data:raise ValueError('Refusing to overwrite modified input: '+member.name)
            if not target.exists():target.write_bytes(data)
    manifest=json.loads((dest/'ASSET_MANIFEST.json').read_text())
    for item in manifest['files']:
        if sha(dest/item['path'])!=item['sha256']:raise ValueError('Input checksum mismatch: '+item['path'])
    print(f"Verified {len(manifest['files'])} files in {dest}")

if __name__=='__main__':main()
