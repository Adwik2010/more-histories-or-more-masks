import sys,os,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'prior/scieval-v4'
CACHE=Path(os.environ.get('V5_CACHE',ROOT/'cache')).resolve()
OUT=Path(os.environ.get('V5_OUT',ROOT/'results')).resolve()
for p in [CACHE,OUT,CACHE/'fit',CACHE/'scores']:p.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(OLD/'src'))
CFG=json.loads((ROOT/'experiments/config.json').read_text())
def key(name):return int.from_bytes(hashlib.sha256(str(name).encode()).digest()[:8],'big')
def rand(*keys):return np.random.default_rng(CFG['seed']+key('/'.join(map(str,keys))))
def table(s):return pd.read_csv(OUT/(s+'.csv'))
def save(x,s):
    t=pd.DataFrame(x)
    t.to_csv(OUT/(s+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    return t
def log(*a):print(*a,flush=True)
def hashfile(f):
    with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
