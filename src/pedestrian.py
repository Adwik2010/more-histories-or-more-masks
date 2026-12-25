from common5 import *
import lab as L
import adapt as old
import decision as dc
from lab import COUNT,POOL
def arms(X,ij,g):
    A,B=old.draw(g,len(ij))
    def part(count):
        j,w=B
        keep=[];weight=[];start=0
        for f,k in zip([4,7,11,14],count):
            keep+=list(range(start,start+k));weight+=[.25/k]*k;start+=f
        return j[:,keep],np.tile(weight,(len(j),1))
    return tuple(old.extract(X,ij,t) for t in [A,B,part([2,2,4,4]),part([3,5,7,9])])
def menus():
    v=table('ranking').validation.values
    ix=np.argsort(v,kind='stable')
    return {'original':np.arange(8),'physical':np.arange(4),'ten':np.arange(10),'expanded':np.arange(22),
        'learned':np.arange(5,22),'learned5':np.arange(5,10),**{'top'+str(j):np.sort(ix[:j]) for j in [2,3,5]}}
def split(d,v,mode):
    cp,ni=d['cp'],d['npid'];X,Y,ids=d['X'],d['Y'].astype(float),d['ids']
    people=np.unique(np.r_[cp,ni]);k=COUNT[ids];g=rand(mode,v,'half')

    if mode=='cal':
        sets={x:np.flatnonzero(cp==x) for x in np.unique(cp) if sum(cp==x)>=3}
        if len(sets)<3:return None
    else:
        if not len(cp):return None
        pe,gg=old.grid.scheduled(cp,d['ct']*2)
        grid,ok=old.grid.options(gg,[0,1,2])
    out=[]
    for rep in range(200):
        src=g.permutation(people)[:len(people)//2]
        keep=~np.isin(ni,src)
        if len(np.unique(k[keep]))<4:continue
        if mode=='cal':
            pool=[p for p in src if p in sets]
            if len(pool)<3:continue
            ij=np.array([g.choice(sets[x],3,replace=False) for x in g.choice(pool,3,replace=False)])
        else:
            if len(np.unique(k[~keep]))<4:continue
            good=ok&np.isin(pe,src)[None,:];opts=np.where(good.sum(1)>=3)[0]
            if not len(opts):continue
            start=g.choice(opts);ij=grid[start,g.choice(np.flatnonzero(good[start]),3,replace=False)]
        assert not np.isin(cp[ij],ni[keep]).any()
        out.append((ij,L.target(Y[keep],ids[keep])))
    if not out:return None
    ij,t=[np.stack(a) for a in zip(*out)]
    return arms(X,ij,rand(mode,v,'panels')),t
def calibration(write=True):
    val=table('validation').set_index('video');names=val.columns.tolist()
    rows=[];episodes=[];pol={}
    for v in val.index:
        d=L.read(CACHE/'scores'/(v+'.npz'));raw=L.get(v,'raw');m=raw['ids']
        d.update(cp=raw['pid'][m==0],npid=raw['pid'][m>0],ids=m[m>0])
        b=split(d,v,'cal')
        n=0 if b is None else len(b[1])
        rows.append(dict(video=v,trials=n))
        if n>=CFG['calibration_minimum']:
            a,y=b
            episodes.append((*a,val.drop(index=v).mean().values,y))
    if write:save(rows,'calibration')
    log('Calibration videos',len(episodes))
    assert episodes
    for label,j in menus().items():
        pol[label]=dc.fit_policy((tuple(z[...,j] for z in b) for b in episodes),penalty=CFG['regression_penalty'])
    if write:save([dict(menu=k,selected=dc.ACTIONS[p.fixed],**dict(zip(dc.ACTIONS,p.intercept))) for k,p in pol.items()],'policy_validation')
    return pol,val.mean().values
def actual(v):
    d=L.get(v);u=L.read(L.C/'deep'/(v+'.npz'));b=L.read(CACHE/'scores'/(v+'.npz'))
    refs=old.blocks('PP',v,d)
    reps,ij,w,orig=refs
    X=np.concatenate([d['X'],u['X'],b['X']],2)
    Y=np.column_stack([d['Y'],u['Y'],b['Y']]).astype(float)
    ids=d['ids'];cp=d['cp'];ni=d['npid'];pool=np.unique(np.r_[cp,ni])
    spl=old.grid.rng('PP/'+v+'/split')
    art=np.einsum('ijm,j->im',X,POOL)
    H=[];B=[];valid=[];A=art[ij].mean((1,2))
    for rep in range(200):
        src=spl.permutation(pool)[:len(pool)//2]
        if rep not in reps:continue
        assert np.isin(cp[ij[len(H)]],src).all()
        q=~np.isin(ni,src);c=~np.isin(cp,src)
        H.append(L.target(Y[q],ids[q]));B.append(art[c].mean(0) if c.any() else np.zeros(Y.shape[1]))
        valid.append(c.any())
    h=np.stack(H)
    np.testing.assert_allclose(h[:,:10],orig,rtol=1e-7)
    return X,ij,reps,arms(X,ij,L.rng('PP',v,'adaptive')),h,A,np.stack(B),np.array(valid)
def prefixes(X,ij,g):
    n=len(ij)

    ids={k:np.flatnonzero(COUNT==k) for k in range(1,5)}
    q={k:j[g.random((n,len(j))).argsort(axis=1)] for k,j in ids.items()}
    order=[]
    for level in range(70):
        valid=[k for k,j in ids.items() if len(j)>level]
        a=np.stack([q[k][:,level] for k in valid],1)
        order.append(np.take_along_axis(a,g.random(a.shape).argsort(1),1))
    ids=np.column_stack(order)
    np.testing.assert_array_equal(np.sort(ids,axis=1),np.tile(np.arange(1,163),(n,1)))
    for cost in CFG['costs'][1:]:
        j=ids[:,:cost//9];kk=COUNT[j];w=np.zeros_like(j,float)
        for k in range(1,5):
            here=kk==k;w+=here/(np.maximum(here.sum(1,keepdims=True),1)*min(cost//9,4))
        np.testing.assert_allclose(w.sum(1),1.)
        yield cost,old.extract(X,ij,(j,w)).mean((1,2))
def pp():
    policies,prior=calibration()
    a=pd.read_csv(OLD/'results/adaptive_video.csv').query('eligible and dataset=="PP" and menu=="all"').set_index('video')
    rows=[];paths=[];shifts=[];times=[];history=[];choices=[];ledger=[]
    for v,r in a.iterrows():
        X,ij,reps,arms0,H,A,B,valid=actual(v)
        timing=[(0,np.tile(prior,(len(ij),1)))]+list(prefixes(X,ij,rand('nested',v)))
        for menu,ix in menus().items():
            ref=prior[ix];p,q,u,h=[z[...,ix] for z in arms0];nat=H[:,ix];threshold=CFG['cost_for_large']*ref.min()
            d,c,s,mu,act=dc.apply(p,q,u,h,ref,policies[menu])
            tag=dict(video=v,cluster=r.group,menu=menu)
            if menu=='original':
                for j,k in [('variance','adaptive'),('balanced','fixed_permutation'),('default','default'),('stop','pilot'),('all_rivals','allchallengers')]:
                    np.testing.assert_allclose((d[j]*nat).sum(1).mean(),r[k],atol=2e-7)
                frame=pd.DataFrame(dict(video=v,cluster=r.group,rep=reps,action=np.array(dc.ACTIONS)[act],cost=c['adaptive'],**{j:(b*nat).sum(1) for j,b in d.items()}))
                ledger.append(frame)
            for z in dc.metrics(d,c,nat,threshold):rows.append(dict(**tag,n=len(p),**z))
            choices.append(dict(**tag,**{k:np.mean(act==j) for j,k in enumerate(dc.ACTIONS)}))
            if valid.any():
                for key,t in [('grid',A[:,ix]),('other',B[:,ix]),('measured',nat)]:
                    y=t[valid]
                    for method,b in d.items():
                        loss=(b[valid]*y).sum(1)
                        shifts.append(dict(**tag,n=len(y),target=key,method=method,loss=loss.mean(),regret=(loss-y.min(1)).mean()))
                    for z in dc.contraction(s[valid],mu[valid],y):paths.append(dict(**tag,target=key,n=len(y),**z))
            for cost,z in timing:
                select=z[:,ix].argmin(1);y=nat[np.arange(len(nat)),select];reg=y-nat.min(1)
                times.append(dict(**tag,cost=cost,loss=y.mean(),regret=reg.mean(),large=np.mean(reg>threshold),tail=dc.cvar(reg,np.ones(len(y))/len(y)),
                    exact=np.mean(reg<1e-9),changed=(select!=ref.argmin()).mean()))
            if menu=='original':
                for k0,z in [('variance',d['variance']),('balanced',d['balanced']),('adaptive',d['adaptive'])]:
                    history.append(dict(video=v,rule=k0,cutoff=threshold,ref_model=table('ranking').model.iloc[ref.argmin()],
                        **{'pick_'+name:val for name,val in zip(L.MENU,z.mean(0))}))
        log(v,len(ij),valid.sum())
    save(pd.concat(ledger,ignore_index=True),'pp_blocks')
    for name,data in [('pp',rows),('budgets',times),('targets',shifts),('precision',paths),('actions',choices)]:
        df=save(data,name+'_video');keys=[k for k in ['menu','target','method','cost','scale'] if k in df.columns and (k!='cost' or name=='budgets')]
        z=df.groupby(keys).mean(numeric_only=True);z['videos']=df.groupby(keys).size()
        save(z.reset_index(),name)
    save(history,'pp_selections')
    contrasts=[]
    for m,z in table('pp_video').groupby('menu'):
        b=z.pivot(index='video',columns='method',values='loss')
        unit=a.loc[b.index,'group']
        for j,k in [('adaptive','uniform'),('adaptive','default'),('adaptive','fixed'),('balanced','stop'),('equal_cells','stop'),
                    ('equal_cells','balanced'),('repeated_pilot','balanced'),('variance','balanced'),('forced','uniform'),('elimination','uniform'),
                    ('all_rivals','balanced'),('adaptive','stop'),('uniform','stop'),('adaptive','uniform_shrink')]:
            primary=m=='original' and ((j=='adaptive' and k in CFG['primary_methods']) or (j in ['balanced','equal_cells'] and k=='stop'))
            g=b[j]-b[k];loo=(g.sum()-g)/(len(g)-1)
            contrasts.append(dict(menu=m,contrast=j+'-'+k,primary=int(primary),loo_min=loo.min(),loo_max=loo.max(),
               **L.cluster_ci(g,unit,5 if primary else 1,CFG['bootstrap'] if primary else 5000)))
    log(save(contrasts,'pp_contrasts').query('primary==1').round(4).to_string(index=False))
if __name__=='__main__':pp()
