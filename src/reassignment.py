import argparse
from pathlib import Path
import numpy as np,pandas as pd
from decision import ACTIONS
R=Path(__file__).resolve().parents[1]
def compute(d):
    q=pd.read_csv(d/'pp_blocks.csv')
    rows=[]
    for v,b in q.groupby('video'):
        acts=b.action.to_numpy()
        p=np.array([(acts==a).mean() for a in ACTIONS])
        assert np.isclose(p.sum(),1)
        w=float(p[3:].sum())
        calls=54+108*w
        assert np.isclose(calls,b.cost.mean())
        np.testing.assert_allclose(b.adaptive,[s[a] for a,(_,s) in zip(acts,b.iterrows())])
        shuf=b[ACTIONS].mean().to_numpy()@p
        two=w*b.uniform_shrink.mean()+(1-w)*b.stop_shrink.mean()
        rows.append(dict(video=v,cluster=b.cluster.iloc[0],calls=calls,continued=w,adaptive=b.adaptive.mean(),
                        shuffled=shuf,blend=two,pilot_blend=b.stop_shrink.mean()))
    x=pd.DataFrame(rows)
    result=[]
    for k in ['shuffled','blend','pilot_blend']:
        e=x.adaptive-x[k]
        z=e.groupby(x.cluster).agg(['size','sum'])
        j=np.random.default_rng(122426).integers(len(z),size=(5000,len(z)))
        b=z['sum'].values[j].sum(1)/z['size'].values[j].sum(1)
        lo,hi=np.quantile(b,[.025,.975])
        result.append(dict(reference=k,adaptive=x.adaptive.mean(),cost=x.calls.mean(),control=x[k].mean(),
                    other_cost=54 if k=='pilot_blend' else x.calls.mean(),delta=e.mean(),lower=lo,upper=hi))
    return x,pd.DataFrame(result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=R/'results')
    d=p.parse_args().results
    x,g=compute(d)
    for b,k in [(x,'reassignment_video'),(g,'reassignment')]:b.to_csv(d/(k+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    print(g.round(6).to_string(index=False))
