import argparse,itertools,sys,os
from pathlib import Path
import numpy as np
import pandas as pd
def load(path):
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as d:
            x=d['loss'].astype(float).T
            group=d['group'].astype(str);role=d['role'].astype(str);models=d['models'].astype(str)
        frame=pd.DataFrame(x,columns=models)
        frame.insert(0,'group',group);frame.insert(0,'role',role)
    else:
        frame=pd.read_csv(path,dtype={'group':str,'role':str})
        models=[s for s in frame if s not in ('role','group','item')]
        if 'item' in frame and not frame['item'].is_unique:raise ValueError('Item identifiers must be unique.')
    if len(models)<2 or not np.isfinite(frame[list(models)].to_numpy(float)).all():raise ValueError('Need finite paired losses for 2 or more candidates.')
    if set(frame.role)!=set(['calibrate','rank','test']):raise ValueError('Expected rank, calibrate, test roles.')
    if frame.group.isna().any() or frame.group.str.contains('|',regex=False).any():raise ValueError('Set group IDs without the | character.')
    return frame,list(models)
def audit(path,out,top,reps,seed,stream='user'):

    os.environ.setdefault('V5_CACHE',str(out/'cache'));os.environ.setdefault('V5_OUT',str(out))
    import decision as dc
    from common5 import CFG
    import domains,link
    CFG.update(seed=seed,repeats=reps)
    frame,names=load(path)
    ref=frame.query('role=="rank"').groupby('group')[names].mean().mean().values
    if top and (top<2 or top>len(names)):raise ValueError('Invalid number of candidates')
    ix=np.sort(np.argsort(ref.round(12),kind='stable')[:top or len(ref)]);r=ref[ix]
    def groups(role):
        a={k:v[names].to_numpy(float) for k,v in frame[frame.role==role].groupby('group') if len(v)>=180}
        if len(a)<3:raise ValueError('Need at least three groups with 180 items each in '+role)
        return a
    cal,test=groups('calibrate'),groups('test')
    frame.groupby(['role','group']).size().to_csv(out/'coverage.csv')
    def episode(role,g):return domains.bundles(stream,role,g,None,ix,r)
    policy=dc.fit_policy((b for _,b,_ in episode('cal',cal)),True,CFG['regression_penalty'])
    b=link.beta(t for _,t,_ in episode('cal',cal))
    rows=[];checks=[];usage=[]
    for group,(p,q,u,h,v,y),_ in episode('test',test):
        k='|'.join(group);d,c,s,m,a=dc.apply(p,q,u,h,v,policy,True)
        extra,info=link.evaluate(p,q,b,True)
        for name in ['linked','fitted','unlinked']:
            d[name]=extra[name];c[name]=c['balanced']
        for z in dc.metrics(d,c,y,CFG['cost_for_large']*abs(r.min())):rows.append(dict(triple=k,**z,item_labels=270 if z['method']=='elimination' else z['cost']))
        checks.append(dict(triple=k,**info))
        usage.append(dict(triple=k,**{name:(a==j).mean() for j,name in enumerate(dc.ACTIONS)}))
    v=pd.DataFrame(rows)
    v.to_csv(out/'triples.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'covariance.csv',index=False)
    pd.DataFrame(usage).to_csv(out/'usage.csv',index=False)
    agg=v.groupby('method').mean(numeric_only=True)
    base=v.pivot(index='triple',columns='method',values='loss')
    r=base.sub(base.balanced,axis=0)
    if len(test)>3:
        drops=pd.DataFrame([r[[key not in s.split('|') for s in r.index]].mean(axis=0) for key in test])
        agg['vs_balanced_loo_min']=drops.min();agg['vs_balanced_loo_max']=drops.max()
    agg['vs_balanced']=r.mean()
    agg.to_csv(out/'summary.csv')
    print('Selected candidates',*[names[j] for j in ix])
    print('Calibration choice',dc.ACTIONS[policy.fixed],'Pilot coefficient',np.clip(b,0,1))
    print(agg[['cost','loss','regret','tail','vs_balanced']].round(5).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('path',type=Path);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--top',type=int,default=0);a.add_argument('--repeats',type=int,default=24);a.add_argument('--seed',type=int,default=501227)
    a.add_argument('--stream',default='user',help='Random panel stream name for exact replays')
    x=a.parse_args()
    if x.repeats<1:raise ValueError('Positive repeats required')
    x.out.mkdir(exist_ok=True,parents=True);audit(x.path,x.out,x.top,x.repeats,x.seed,x.stream)
