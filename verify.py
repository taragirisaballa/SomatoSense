"""Fetch the complete recording, resume partial transfers and verify the published SHA."""
import hashlib
from pathlib import Path
import subprocess
import sys

folder = Path('work')
folder.mkdir(exist_ok=True)
path = folder/'full.nwb'
asset = 'https://api.dandiarchive.org/api/assets/ded26b6c-418d-43f5-8a37-dfd072c2dbd4/download/'
if not path.exists() or path.stat().st_size < 1822876234:
    subprocess.run(['curl','-fLsS','--retry','5','-C','-','-o',str(path),asset],check=True)
with path.open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest() != '639b1a03ab813f96fec76681110a1634942476badc0fd4c93d406c24701f5db2':
        sys.exit('SHA-256 mismatch')
with open('work/full.txt','w') as report:
    subprocess.run([sys.executable,'replay.py',str(path)],stdout=report,check=True)
if Path('work/full.txt').read_bytes()!=Path('outputs/results.txt').read_bytes():
    sys.exit('Review numerical differences in work/full.txt')
print('Full file verified. Stage 01 results match.')
