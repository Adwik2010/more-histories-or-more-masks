import json,hashlib
import os,subprocess,sys,argparse,tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]
v4=R/'prior/scieval-v4';v3=v4/'prior/scieval-v3'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=R/'replay/figures')
p.add_argument('--check',action='store_true',help='Require the same PNG pixels (same fonts and environment)')
a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
with tempfile.TemporaryDirectory() as w:
    env=dict(os.environ,WIN_FIG=str(out),V4_FIG=str(out),V4_OUT=str(v4/'results'),WIN_OUT=str(v3/'results'),
        V4_CACHE=w,WIN_WORK=w,WIN_PP=w,WIN_MOT=w,MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    for job in [[v3/'src/figures.py'],[v4/'src/plots.py'],[R/'src/plots.py','--out',out],[R/'src/final_figures.py','--out',out]]:
        subprocess.run([sys.executable,*job],cwd=R,env=env,check=True)
pngs=json.loads((R/'experiments/manifest.json').read_text())['figure_pixels']
assert len(pngs)==12
for name,digest in pngs.items():
    b=out/name
    assert b.is_file() and b.with_suffix('.pdf').is_file()
    if a.check:
        from PIL import Image
        with Image.open(b) as im:
            assert hashlib.sha256(im.tobytes()).hexdigest()==digest,name
print('PASS all 12 regenerated figure pairs'+(', identical PNG pixels' if a.check else ''))
