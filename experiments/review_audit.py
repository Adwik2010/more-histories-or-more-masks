import json
import argparse,subprocess,itertools,sys,hashlib,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from fractions import Fraction
R=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser()
a.add_argument('--results',type=Path,default=R/'results')
a.add_argument('--figures',action='store_true')
a.add_argument('--losses',type=Path,help='Optional compressed archive of per-mask ADE arrays')
args=a.parse_args();D=args.results.resolve()
def tab(n):return pd.read_csv(D/(n+'.csv'))
def check(x,y,tol=1e-8):np.testing.assert_allclose(x,y,rtol=tol,atol=tol)
def boot(values,groups):
    g=pd.DataFrame({'y':np.asarray(values),'group':groups}).groupby('group').y.agg(['size','sum'])
    indices=np.random.default_rng(122426).integers(len(g),size=(50000,len(g)))
    b=g['sum'].values[indices].sum(1)/g['size'].values[indices].sum(1)
    return np.quantile(b,[.025,.975,.0025,.9975])
def decide(p,q,perm):

    assert sorted(perm)==[0,1,2] and p.shape==q.shape and p.shape[:2]==(3,3)
    mask=np.zeros((3,3));mask[np.arange(3),list(perm)]=1
    e=mask[:,:,None]
    call=(6*p+36*e*q).sum((0,1))/162
    equal=((6*p+36*e*q)/(6+36*e)).mean((0,1))
    corr=call-(2/3)*((p*e).sum((0,1))/3-p.mean((0,1)))
    return call,equal,corr
def verify_losses(file,vv,reps,p,q,h):
    with zipfile.ZipFile(file) as z:
        def array(n):return np.load(io.BytesIO(z.read(n+'.npy')),allow_pickle=False)
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            digest,name=line.split(maxsplit=1);assert hashlib.sha256(z.read(name)).hexdigest()==digest
        count=(~array('valid_slots').astype(bool)).sum(1)
        for v in np.unique(vv):
            rows=vv==v
            def val(n):return array(v+'/'+n)
            X=val('X');Y=val('Y').astype(float);ix=val('grid');k=count[val('mask_code')]
            np.testing.assert_array_equal(val('rep'),reps[rows])
            x,y=val('pilot'),val('late')
            assert np.all(np.diff(np.sort(np.c_[x,y],axis=1))>0)
            for m,b in [(x,p),(y,q)]:
                total=0
                for j in range(1,5):
                    ii=m[count[m]==j].reshape(len(m),-1)
                    total=total+X[ix[:,:,:,None],ii[:,None,None,:]].mean(3,dtype=float)/4
                check(total,b[rows])
            check([np.mean([Y[t&(k==j)].mean(0) for j in range(1,5)],axis=0) for t in val('target')],h[rows])
    print('PASS all per-mask to stage and held-out reductions')
def run():
    recorded=json.loads((R/'experiments/manifest.json').read_text())['clean_sources']
    for row in (R/'docs/final_lock.txt').read_text().splitlines()[1:]:
        sha,name=row.split(maxsplit=1)
        if name in recorded:
            assert recorded[name]['original']==sha
            sha=recorded[name]['distributed']
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==sha,name
    assert Fraction(17,81)-Fraction(1,9)==14*(Fraction(15,14*81)-Fraction(1,162))
    with np.load(D/'stages.npz',allow_pickle=False) as z:
        vv,reps,p,q,h=[z[k] for k in ('video','rep','pilot','late','target')]
    assert len(vv)==7835 and len(np.unique(vv))==50 and np.isfinite(p).all() and np.isfinite(q).all()
    assert p.shape==q.shape==(7835,3,3,8) and h.shape==(7835,8)
    if args.losses:verify_losses(args.losses,vv,reps,p,q,h)
    d=tab('pp_blocks').set_index(['video','rep']).loc[list(zip(vv,reps))].reset_index()
    check(d.stop,h[np.arange(len(vv)),p.mean((1,2)).argmin(1)])
    snapshots=[];scores=[];raws=[]
    for perm in itertools.permutations(range(3)):
        mark=np.zeros((3,3));mark[np.arange(3),perm]=1
        m=mark[None,:,:,None]
        raw=(6*p+36*m*q).sum((1,2))/162
        fair=((6*p+36*m*q)/(6+36*m)).mean((1,2))
        linked=p.mean((1,2))+(2/9)*((q-p)*m).sum((1,2))
        check(np.stack([raw[0],fair[0],linked[0]]),np.stack(decide(p[0],q[0],perm)))
        pair=np.stack([raw,fair,linked])
        scores.append(pair)
        winner=pair.argmin(-1)
        snapshots.append(h[np.arange(len(vv)),winner])
        raws.append(winner[0]!=winner[1])
    scores=np.array(scores)
    check(scores[:,0].mean(0),scores[:,2].mean(0))
    a,b,c=np.mean(snapshots,axis=0)
    check(a,d.balanced);check(b,d.equal_cells)
    group=d.groupby('video').cluster.first()
    new=pd.DataFrame(dict(video=vv,correction=a-c,weight=a-b,continuation=a-d.stop,eq_vs_stop=b-d.stop,
                          switch=np.mean(raws,axis=0))).groupby('video').mean()
    data=tab('review_menu_video');base=data[data.menu=='original'].set_index('video').loc[new.index]
    new['precision_rule']=d.groupby('video').variance.mean()-base.call
    new['breadth']=base.single-base.nine
    s=tab('review_switches')
    learnt=s[s.menu=='learned'].set_index('video').loc[new.index]
    new['learned_weight']=learnt.net
    new['interaction']=new.weight-new.learned_weight
    check(new.switch,base.switch)
    check(new.weight,base.call-base.equal)
    check(new.correction,base.call-base.corrected)
    checks=[]
    for key,vec in [('original',s[s.menu=='original'].set_index('video').loc[new.index].switch),('learned',learnt.switch),('difference',learnt.switch-new.switch)]:
        lo,hi=boot(vec,group)[:2]
        checks.append([key,np.mean(vec),lo,hi])
    print('Switch proportion pointwise intervals',checks)
    labels=tab('review_coverage');x=labels.query('histories==9').pivot(index='video',columns='masks',values='loss')
    source=tab('review_targets').query('target=="detector"').set_index('video')
    assert len(source)==50 and source.n.sum()==7724
    assert len(labels)==33*30 and labels.groupby('video').n.first().sum()==4789
    for r in tab('review_family').itertuples():
        if r.metric=='source':vec=source.local_det-source.val_det;g=group.loc[vec.index]
        elif r.metric=='mask_density':vec=x[1]-x[162];g=labels.groupby('video').cluster.first().loc[vec.index]
        else:vec=new[r.metric];g=group
        check([r.mean,r.median],[vec.mean(),vec.median()])
        check([r.lo,r.hi,r.adjlo,r.adjhi],boot(vec,g))
    assert len(tab('review_family'))==10
    test=tab('heldout_recordings')
    assert len(test)==40 and test.video.is_unique and (test.starts>0).all() and (test.people>=4).all()
    assert set(test.video).isdisjoint(pd.read_csv(R/'prior/scieval-v4/prior/scieval-v3/results/external_inventory.csv').video)
    out=tab('heldout').iloc[0]
    check([out.lower,out.upper],boot(test.contrast,test.video)[:2])
    check([out['mean'],out.positive],[test.contrast.mean(),(test.contrast>0).sum()])
    print('PASS lock inventory and distributed file hashes, 47,010 score triples, ten joint and pointwise intervals, 40 new recordings')
    if args.figures:
        subprocess.run([sys.executable,str(R/'src/final_figures.py'),'--out',str(R/'replay/figures'),'--results',str(D)],check=True)
        print('PASS rebuilt Figures 1 to 4 in replay/figures')
if __name__=='__main__':run()
