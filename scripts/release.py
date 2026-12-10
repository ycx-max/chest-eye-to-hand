"""Build a source ZIP from an allowlist and audit every distribution."""
import hashlib
import json
from pathlib import Path
import re
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
ROOT_FILES={'README.md','LICENSE','THIRD_PARTY_NOTICES.md','pyproject.toml','MANIFEST.in','.gitignore'}
DIR_SUFFIXES={'src':{'.py','.yaml'},'tests':{'.py'},'docs':{'.md'},
              'examples':{'.py','.yaml'},'scripts':{'.py','.sh'},'.github':{'.yml','.yaml'}}
PATTERNS=[
    re.compile(rb'rdp_[A-Za-z0-9_-]{20,}'),
    re.compile(rb'kitt15-[0-9]{3}'),
    re.compile(rb'devops[.]lingrobotics[.]com'),
    re.compile(rb'/home/' + rb'nvidia/workspace/'),
    re.compile(rb'/srv/codex-(?:workspaces|platform)'),
    re.compile(rb'-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----'),
]
FORBIDDEN_PARTS={'.venv','vendor','sessions','capture_bursts','migration_data',
                 '.codex-attachments','.git','__pycache__','runs'}
def sources():
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if set(rel.parts)&FORBIDDEN_PARTS:continue
        if rel.as_posix() in ROOT_FILES or (rel.parts[0] in DIR_SUFFIXES and p.suffix in DIR_SUFFIXES[rel.parts[0]]):
            if not any(part.endswith('.egg-info') for part in rel.parts):
                yield p
def inspect(name,data):
    parts=Path(name).parts
    if set(parts)&FORBIDDEN_PARTS or Path(name).suffix.lower() in ('.png','.jpg','.jpeg','.stl','.urdf'):
        raise ValueError('Runtime/vendor artifact included: '+name)
    if any(pattern.search(data) for pattern in PATTERNS):
        raise ValueError('Site-specific information found: '+name)
def scan(path):
    count=0
    if path.suffix in ('.zip','.whl'):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith('/'):continue
                inspect(name,z.read(name));count+=1
    elif path.name.endswith('.tar.gz'):
        with tarfile.open(path) as t:
            for member in t.getmembers():
                if member.issym() or member.islnk():raise ValueError('Unexpected distribution symlink')
                if member.isfile():inspect(member.name,t.extractfile(member).read());count+=1
    return count
def main():
    out=ROOT/'dist';out.mkdir(exist_ok=True)
    files=list(sources())
    archive=out/'chest-eye-to-hand-0.1.0-source.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            relative=p.relative_to(ROOT).as_posix()
            inspect(relative,p.read_bytes())
            z.write(p,'chest-eye-to-hand-0.1.0/'+relative)
    artifacts=[]
    for p in sorted(out.iterdir()):
        if p.suffix not in ('.zip','.whl') and not p.name.endswith('.tar.gz'):continue
        count=scan(p)
        artifacts.append({'file':p.name,'bytes':p.stat().st_size,'file_count':count,
                          'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    (out/'release_manifest.json').write_text(json.dumps({'version':'0.1.0','artifacts':artifacts},indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(a['sha256']+'  '+a['file']+'\n' for a in artifacts))
    print(json.dumps({'source_files':len(files),'artifacts':artifacts},indent=2))
if __name__=='__main__':main()
