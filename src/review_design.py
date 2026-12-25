from common5 import *
import lab as L
import adapt as old
import pedestrian as pp
import decision as dc
import budgets
from scipy.stats import rankdata
from itertools import permutations
J=np.arange(8)
TARGET=table('validation').set_index('video')
PRIOR=TARGET.iloc[:,:8].mean().values
PANELS=None
def moments(X):

    A=L.POOL@X
    if len(A)<2:return np.nan,np.nan
    def vv(x,axis):
        z=x-x.mean(-1,keepdims=True)
        return z.var(axis,ddof=1).mean()*2*x.shape[-1]/(x.shape[-1]-1)
    return vv(A,0),np.mean([vv(X[:,L.COUNT==k].astype(float),1) for k in range(1,5)])
def choose(t,s):
    return t[np.arange(len(t)).reshape((-1,)+(1,)*(s.ndim-2)),s.argmin(-1)]
def det9(ids,rng):
    bins=[rng.permutation(np.flatnonzero(L.COUNT[ids]==k)) for k in range(1,5)]
    assert all(len(a) for a in bins) and len(ids)>=9
    idx=[]
    for level in range(9):
        idx.extend(rng.permutation([a[level] for a in bins if len(a)>level]))
        if len(idx)>=9:break
    return np.asarray(idx[:9])
def validation():
    items=[];refs=[];vm=[]
    for v in TARGET.index:
        a=L.get(v,'raw');ids=a['ids'];d=L.read(CACHE/'scores'/(v+'.npz'))
        X=d['X'][:,:,:8];Y=d['Y'][:,:8].astype(float);ids=ids[ids>0]
        np.testing.assert_allclose(L.target(Y,ids),TARGET.loc[v].values[:8],atol=1e-6)
        h,m=moments(X)
        refs.append(dict(video=v,H=h,M=m,full=len(X),det=len(Y)))
        if len(X)>=9 and len(Y)>=9 and len(np.unique(L.COUNT[ids]))==4:
            A=L.POOL@X;items.append((A,Y,ids));vm.append((A.mean(0),L.target(Y,ids)))
    a=save(refs,'review_calibration');ratio=a.M.mean()/a.H.mean()
    prior=np.mean(vm,axis=0)
    g=rand('validation-resampling')
    boot=TARGET.to_numpy()[g.integers(len(TARGET),size=(20000,len(TARGET)))].mean(1)[:,:8].argmin(1)
    save([dict(model=L.MENU[j],score=PRIOR[j],boot=np.mean(boot==j),art=prior[0,j],det=prior[1,j]) for j in J],'review_default')
    print('Validation',len(items),'ratio',ratio,flush=True)
    return items,prior,ratio
def X3(v,ij,reps,H,other,valid,items,prior):
    d=L.get(v);cp,ni=d['cp'],d['npid'];Y=d['Y'].astype(float)
    spl=old.grid.rng('PP/'+v+'/split');pool=np.unique(np.r_[cp,ni])
    rows=[];g=rand('two-targets',v)
    M=L.POOL@d['X']
    for rep in range(200):
        src=spl.permutation(pool)[:len(pool)//2]
        if rep not in reps:continue
        i=int(np.where(reps==rep)[0][0]);z=np.flatnonzero(np.isin(ni,src))
        if not valid[i] or len(z)<9:continue
        assert np.isin(cp[ij[i]],src).all()
        A,B,ids=items[g.integers(len(items))]
        picked=z[det9(d['ids'][z],g)]
        vd=det9(ids,g)
        options=[M[ij[i]].mean((0,1)),L.target(Y[picked],d['ids'][picked]),
            A[g.choice(len(A),9,replace=False)].mean(0),L.target(B[vd],ids[vd]),prior[0],prior[1],PRIOR]
        choice=np.argmin(options,axis=1)
        rows.append(np.stack([H[i,choice],other[i,choice]]))
    if not rows:return []
    return [dict(video=v,target=k,n=len(rows),nval=len(items),**dict(zip(['local_art','local_det','val_art','val_det','pool_art','pool_det','default'],r)))
        for k,r in zip(['detector','artificial'],np.mean(rows,axis=0))]
def families():
    ix=np.argsort(table('ranking').validation.to_numpy(),kind='stable')
    sets={'original':J,'learned':np.arange(5,22),'five':np.arange(5,10),'ten':np.arange(10),
          'no_hold':J[J!=3],'no_cv2':J[J!=1],'neither':J[~np.isin(J,[1,3])]}
    for n in [2,3,5,8,12,17,22]:sets['v'+str(n)]=np.sort(ix[:n])
    g=rand('eight-candidates')
    for j in range(80):sets['random%02d'%j]=np.sort(g.choice(22,8,replace=False))
    assert np.array_equal(sets['v17'],sets['learned'])
    assert len({tuple(a) for a in sets.values()})==len(sets)-1
    return sets
def get_scores(p,q,target,one,nine,prior,sets):
    a=p.mean((1,2));ps,qs=dc.trials(p),dc.trials(q)
    raw=(a[:,None]+2*qs)/3;corr=a[:,None]+(2/3)*(qs-ps);equal=a[:,None]+(2/7)*(qs-ps)
    rows=[]
    for name,ix in sets.items():
        t=target[:,ix];r=prior[ix];first,second=np.argsort(a[:,ix],kind='stable')[:,:2].T
        u=np.arange(len(a))
        d=ps[u,:,ix[first]]-ps[u,:,ix[second]]
        typ=np.column_stack([d[:,s].var(1) for s in dc.FAMILIES]).argmin(1)
        loss=choose(t,raw[:,:,ix])
        vloss=np.column_stack([loss[:,s].mean(1) for s in dc.FAMILIES])[u,typ].mean()
        cal=loss[:,6:].mean();hist=choose(t,equal[:,6:,ix]).mean()
        rec=dict(menu=name,models=' '.join(map(str,ix)),size=len(ix),sd=np.std(r),hold=int(3 in ix),cv2=int(1 in ix),
            call=cal,equal=hist,corrected=choose(t,corr[:,6:,ix]).mean(),pilot=choose(t,a[:,ix]).mean(),
            fixed=t[:,r.argmin()].mean(),var_rule=vloss,single=choose(t,one[:,:,ix]).mean(),
            nine=choose(t,nine[:,ix]).mean(),
            switch=np.mean(raw[:,6:,ix].argmin(-1)!=equal[:,6:,ix].argmin(-1)))
        rows.append(rec)
    return rows
def betas(p,q,t,ratio):
    a=p.mean((1,2));ps,qs=dc.trials(p)[:,6:],dc.trials(q)[:,6:]
    c=(a[:,None]+2*qs)/3;f=a[:,None]+(2/3)*(qs-ps)
    np.testing.assert_allclose(c.mean(1),f.mean(1),atol=1e-9)
    def marker(name,S,k=np.nan):
        w=S.argmin(-1);err=choose(t,S)
        delta=S-S.mean(1,keepdims=True)
        return dict(rule=name,k=k,loss=err.mean(),pairvar=(delta-delta.mean(-1,keepdims=True)).var(1).mean()*16/7,
            change=np.mean(w!=a.argmin(1)[:,None]))
    curves=[marker('family',a[:,None]+k*(qs-ps),k) for k in sorted([*np.arange(21)/20,2/7,2/3])]
    W=(1+ratio/6)/(1+ratio/42)

    optimal=(9*a[:,None]-3*ps+3*W*(ps+6*qs)/7)/(6+3*W)
    curves.extend([marker('precision',optimal),marker('calls',c)])
    rules=dc.inspect_pilot(p,PRIOR)
    ranks=rules[3]
    ordered=np.take_along_axis(dc.trials(q),ranks[:,None,:],axis=2)
    diff=ordered[:,:,1:]-ordered[:,:,:1]
    byfam=np.stack([diff[:,s].var(1) for s in dc.FAMILIES],axis=1)
    variances=[]
    for name,b in [('balanced',byfam[:,2]),('leaders',byfam[np.arange(len(p)),rules[1]]),('rivals',byfam[np.arange(len(p)),rules[2]])]:
        variances.append(dict(rule=name,**{'rank'+str(k+2):x for k,x in enumerate(b.mean(0))}))
    return curves,variances
def robust(p,q,t):
    pilots=p.reshape(-1,9,8);late=q.reshape(-1,9,8)
    rr=[]
    for j,perm in enumerate(dc.PERM):
        ix=3*np.arange(3)+perm;value=pilots.copy()
        value[:,ix]=(value[:,ix]+6*late[:,ix])/7
        for mode in ['equal','calls']:
            w=np.ones(9,int)
            if mode=='calls':w[ix]=7
            ranked=np.average(rankdata(value,axis=-1),1,weights=w)
            stack=np.sort(value.repeat(w,axis=1),axis=1)
            cut=len(stack[0])//9
            for k,A in [('mean',np.average(value,1,weights=w)),('median',np.median(stack,axis=1)),
                          ('rank',ranked),('trim',stack[:,cut:-cut].mean(1))]:
                rr.append(dict(weight=mode,rule=k,loss=choose(t,A).mean()))
    return pd.DataFrame(rr).groupby(['weight','rule']).mean().reset_index().to_dict('records')
def main(lstm=False):
    global PANELS
    PANELS=budgets.designs()['age18']
    if not lstm:items,prior,ratio=validation()
    menus=families()
    val=table('ranking').validation.values
    if lstm:val=np.r_[val[:8],table('lstm_validation').LSTM.mean()]
    records=[];curves=[];choices=[];vary=[];cal=[];ab=[];example=[];cache=[]
    for v,df in table('pp_blocks').groupby('video'):
        X,ij,reps,(p,q,u,h),H,_,other,valid=pp.actual(v)
        assert np.array_equal(df.rep,reps)
        n=len(ij)
        age=PANELS[rand('age-shared',v).integers(len(PANELS),size=n)]
        panel=(np.where(age>0)[1].reshape(n,18),np.sort(age)[:,-18:])
        panel=(panel[0],np.take_along_axis(age,panel[0],axis=1))
        if lstm:
            r=L.read(CACHE/'lstm'/(v+'.npz'))
            d=L.get(v);pool=np.unique(np.r_[d['cp'],d['npid']])
            g=old.grid.rng('PP/'+v+'/split');targets=[]
            for j in range(200):
                src=g.permutation(pool)[:len(pool)//2]
                if j in reps:
                    z=~np.isin(d['npid'],src)
                    targets.append(L.target(r['Y'][z],d['ids'][z]))
            H=np.column_stack([H[:,:8],targets])
            X=np.concatenate([X[:,:,:8],r['X'][:,:,None]],2)
            p,q,*_=pp.arms(X,ij,L.rng('PP',v,'adaptive'))
        one=(L.POOL@X)[ij].reshape(n,9,-1)
        nine=old.extract(X,ij,panel).mean((1,2))
        cluster=df.cluster.iloc[0]
        tag=dict(video=v,cluster=cluster,n=n)
        rec=get_scores(p,q,H,one,nine,val,menus if not lstm else {'lstm':np.arange(9)})
        records.extend(dict(**tag,**x) for x in rec)
        if lstm:continue
        for a,b in [('pilot','stop'),('equal','equal_cells'),('call','balanced'),('var_rule','variance')]:
            np.testing.assert_allclose(rec[0][a],df[b].mean(),atol=1e-7)
        choices.extend(X3(v,ij,reps,H,other,valid,items,prior))
        h0,m0=moments(X[:,:,:8])
        cal.append(dict(**tag,H=h0,M=m0,ratio=m0/h0))
        p,q,t=p[...,:8],q[...,:8],H[:,:8]
        curves0,variances=betas(p,q,t,ratio)
        curves.extend(dict(**tag,**z) for z in curves0)
        vary.extend(dict(**tag,**z) for z in variances)
        ab.extend(dict(**tag,**z) for z in robust(p,q,t))
        cache.append((np.full(n,v),reps,p,q,t))
        if not example:
            a=p.mean((1,2));b=dc.trials(p)[:,6:];c=dc.trials(q)[:,6:]
            raw=(a[:,None]+2*c)/3;corrected=a[:,None]+(2/3)*(c-b);eq=a[:,None]+(2/7)*(c-b)
            change=np.argwhere(raw.argmin(-1)!=corrected.argmin(-1))
            if len(change):
                i,j=change[0]
                for k,m in enumerate(L.MENU):
                    example.append(dict(video=v,rep=int(reps[i]),permutation=j,model=m,p=a[i,k],ps=b[i,j,k],qs=c[i,j,k],
                        call=raw[i,j,k],corrected=corrected[i,j,k],equal=eq[i,j,k],target=t[i,k]))
        if len(cal)%10==0:log(v,len(cal))
    if lstm:save(records,'review_lstm_video');return
    save(records,'review_menu_video');save(cal,'review_ratio')
    save(choices,'review_targets');save(curves,'review_curve');save(vary,'review_variances')
    save(example,'review_example');save(ab,'review_robust')
    names=['video','rep','pilot','late','target']
    arrays={k:np.concatenate(a) for k,a in zip(names,zip(*cache))}
    np.savez_compressed(OUT/'stages.npz',**arrays)
    log('Saved',len(arrays['target']),'matched blocks')
if __name__=='__main__':main('--lstm' in sys.argv)
