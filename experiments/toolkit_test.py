import os,sys,subprocess,tempfile,hashlib,argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--vision',type=Path,default=root/'replay/cache/vision0.npz')
a=parser.parse_args()
seed=json.loads((root/'experiments/config.json').read_text())['seed']
with tempfile.TemporaryDirectory() as w, np.load(a.vision,allow_pickle=False) as z:
    w=Path(w);models=z['names'];ys=z['target'];x=z['loss']
    frame=pd.DataFrame(x,columns=models)
    frame.insert(0,'role','test');frame.insert(0,'group',ys);frame.insert(0,'item',np.arange(len(ys)))
    assert x.shape==(10000,30)
    indexes=[]
    for i in range(10):
        g=np.random.default_rng(seed+int.from_bytes(hashlib.sha256(('cifar/'+str(i)).encode()).digest()[:8],'big'))
        j=g.permutation(np.flatnonzero(ys==i));frame.loc[j[:200],'role']='rank';frame.loc[j[200:500],'role']='calibrate'
        indexes.extend(j)
    frame=frame.loc[indexes]
    frame.to_csv(w/'audit.csv',index=False)
    np.savez_compressed(w/'audit.npz',group=ys[indexes],role=np.array(frame.role.tolist()),loss=x[indexes].T,models=models)
    ref=pd.read_csv(root/'results/domains.csv').query("menu=='top10' and dataset=='cifar' and method=='default'").iloc[0].loss
    for suffix in ['csv','npz']:
        env=dict(os.environ)
        for k in ['V5_CACHE','V5_OUT']:env.pop(k,None)
        r=subprocess.run([sys.executable,root/'src/toolkit.py',w/('audit.'+suffix),'--top','10','--stream','cifar','--out',w/suffix],
                         stdout=subprocess.PIPE,env=env,encoding='utf8',check=True)
        df=pd.read_csv(w/suffix/'summary.csv').set_index('method')
        assert df.shape[0]==21 and df.loc['default','cost']==0 and df.loc['adaptive','cost']>=54
        np.testing.assert_allclose(df.loc['default','loss'],ref,atol=1e-10)
        tab=pd.read_csv(root/'results/domains.csv').query("menu=='top10' and dataset=='cifar'").set_index('method')
        for key in ['cost','loss','regret','exact','large','avoidable','tail','item_labels']:
            np.testing.assert_allclose(df.loc[tab.index,key],tab[key],atol=1e-9)
        for t in ['coverage','triples','usage','summary','covariance']:
            if suffix=='npz':
                pd.testing.assert_frame_equal(*[pd.read_csv(w/b/(t+'.csv')) for b in ['npz','csv']])
        if suffix=='csv':print(r.stdout)
    print('PASS both real-data interfaces, all five tables, 120 triples, 21 methods')
