from pathlib import Path
import argparse,itertools,sys,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];V=R/'prior/scieval-v4';U=V/'prior/scieval-v3'
sys.path.insert(0,str(R/'src'))
import decision as dc
from reassignment import compute
def near(x,y):
    np.testing.assert_allclose(x,y,atol=2e-7,rtol=1e-8)
def fixture():

    for m in (2,3,8,22):
        mean=np.arange(m,dtype=float)
        for i,j in itertools.combinations(range(m),2):
            h=mean.copy();h[i],h[j]=mean[j],mean[i]
            ray=(1+mean)/(m+1);ray[i]=-100;ray[j]=-100-4*(j-i)/3
            z=np.stack([ray,-1000*ray]);p=np.array([1000.,1])/1001
            near(p@z,0.)
            loss=lambda t:(mean+t*z).argmin(1)
            a,b=loss(.5),loss(1)
            assert a[0]==i and b[0]==j and a[1]==b[1] and p@h[a]>p@h[b]
            assert (mean[a]<=mean[b]).all()
    for v,p,y in [([-1,11/9],[.1,.9],4/9),([-.1,1.275],[.2,.8],.3025)]:
        near(np.dot(v,p),1.);near((np.array(v)-1)**2@p,y)

    x=np.arange(9,dtype=float)
    a=np.array(list(itertools.permutations(x)),dtype=np.int8).reshape(-1,3,3)
    pilot=a[:,:,0].astype(float);q=a[:,:,1:].mean(2)
    pilot-=pilot.mean(1,keepdims=True);q-=q.mean(1,keepdims=True)
    near(np.mean(pilot*q),0);near(np.mean((q-pilot)**2),3*np.mean(q**2))
    p=np.zeros((2,3,3,3));p[0,...,0]=[[1,1,1],[1,1,1],[0,0,0]]
    p[0,...,1]=2/3;p[0,...,2]=1
    assert dc.inspect_pilot(p,np.ones(3),True)[3][0,0]==0
    prior=np.array([.1,.3,.4])
    class Default:
        fixed=0
        def select(self,x):return np.zeros(len(x),int),np.full(len(x),3)
    q=np.ones_like(p)
    for u in [q,2*q,-q]:
        d,c,s,m,act=dc.apply(p,u,u,u,prior,Default(),True)
        near(d['adaptive'],d['default']);near(c['adaptive'],54.);near(c['fixed'],0.)
        near(s.mean(1),m)
    print('PASS proposition, lower-variance counterexample, disjoint partitions, tie and paid pilot checks')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=R/'results')
    D=parser.parse_args().results
    read=lambda f:pd.read_csv(D/(f+'.csv'))
    assert hashlib.sha256((R/'docs/plan.md').read_bytes()).hexdigest()==(R/'docs/plan.sha256').read_text('utf-8-sig').strip().lower()
    inv=pd.read_csv(U/'results/inventory.csv')
    assert inv.video.is_unique and inv.fold.value_counts().to_dict()==dict(fit=111,valid=27,test=98)
    p=read('pp_blocks')
    assert len(p)==7835 and not p.duplicated(['video','rep']).any()
    assert p.video.nunique()==50 and p.cluster.nunique()==46
    assert set(p.video)<=set(inv[inv.fold=='test'].video)
    assert set(read('validation').video)<=set(inv[inv.fold=='valid'].video)
    assert len(read('validation'))==24 and (read('calibration').trials>=10).sum()==19
    train=read('training')
    assert len(train)==36 and train.model.nunique()==12 and len(read('ranking'))==22
    near(train.loc[train.selected==1].set_index('model').sort_index().validation,train.groupby('model').validation.min())
    v=read('pp_video').query("menu=='original'");x=v.pivot(index='video',columns='method',values='loss')
    near(p.groupby('video')[x.columns].mean(),x)
    near(p.cost,np.where(p.action.isin(dc.ACTIONS[:3]),54,162))
    near(p.groupby('video').cost.mean().mean(),read('pp').query("menu=='original' and method=='adaptive'").cost.iloc[0])
    assert p.action.eq('default').sum()==1688
    v4=pd.read_csv(V/'results/adaptive_video.csv').query("dataset=='PP' and menu=='all' and eligible").set_index('video').loc[x.index]
    for a,b in [('variance','adaptive'),('balanced','fixed_permutation'),('default','default'),('stop','pilot'),('all_rivals','allchallengers')]:
        near(x[a],v4[b])
    y=read('pp_contrasts').query('primary==1')
    assert len(y)==5
    for row in y.itertuples():
        a,b=row.contrast.split('-');e=x[a]-x[b];grp=p.groupby('video').cluster.first()
        u=e.groupby(grp).agg(['size','sum'])
        boots=np.random.default_rng(122426).integers(46,size=(50000,46))
        sims=u['sum'].values[boots].sum(1)/u['size'].values[boots].sum(1)
        near([e.mean(),*np.quantile(sims,[.005,.995])],[row.mean,row.lower,row.upper])
        loo=(e.sum()-e)/49;near([loo.min(),loo.max()],[row.loo_min,row.loo_max])
    meta=pd.read_csv(U/'prior/scieval-v2/data/source_groups.csv').merge(inv,on='video')
    z=meta[meta.video.isin(x.index)];drop=z[z.cluster.isin(meta[meta.fold!='test'].cluster)].video
    assert len(z)==11 and len(drop)==6
    rest=x.drop(drop)
    print('PASS folds, checkpoints, costs, 7,835 paired blocks, v4 controls and 5 adjusted cluster intervals')
    for a,b in [('balanced','stop'),('adaptive','uniform'),('adaptive','fixed'),('adaptive','default')]:print('44 videos',a,b,(rest[a]-rest[b]).mean())
    for g,k in zip(compute(D),['reassignment_video','reassignment']):
        pd.testing.assert_frame_equal(g,read(k),check_exact=False,rtol=1e-8,atol=1e-8)
    for k in ['link_moments','paired_triples']:
        z=read(k)
        for name,c in [('var_raw',0),('var_linked',1),('var_fitted',z.clipped)]:
            near(z[name],4/9*(z.vq+c*c*z.vp-2*c*z['cov']))
        near(z.var_unlinked,4/9*(z.vq+z.vp))
    z=read('link').query("dataset=='PP' and menu=='original' and family=='balanced'").iloc[0]
    near(z.raw,x.balanced.mean());near(z.slope,z['cov']/z.vp)
    assert z.slope>.5
    for k in ['domain_contraction','precision_video']:
        z=read(k);assert z.source_change.max()<1e-7 and (z.loss_change-z.source_change-z.bound).max()<1e-6
    for name in ['grid','other','measured']:
        a=read('targets_video').query("menu=='original' and method=='uniform' and target==@name")
        assert a.n.sum()==7835
    print('PASS matched-cost reassignment, variance formulas, contraction bounds and matched targets')
    cov=read('domain_coverage');u=read('domain_triples')
    for n,groups in [('cifar',10),('mmlu',14),('mmlu_pro',8),('strict',4)]:
        a=cov[cov.benchmark==n]
        if n!='cifar':assert a.group.is_unique
        assert len(a[a.role=='test'])==groups
    near(u.item_labels,np.where(u.method=='elimination',270,u.cost))
    assert (u.loc[u.method=='adaptive','cost']>=54-1e-8).all()
    for v in read('domain_contrasts').itertuples():
        a,b=v.comparison.split('-')
        x=u[(u.dataset==v.dataset)&(u.menu==v.menu)].pivot(index='triple',columns='method',values='loss')
        r=x[a]-x[b];g=set('|'.join(x.index).split('|'))
        z=[r[[k not in s.split('|') for s in x.index]].mean() for k in g]
        near([r.mean(),min(z),max(z)],[v.mean,v.lo,v.hi])
    a=read('paired_coverage');assert a.n.sum()==6323 and a.query("role=='test'").n.sum()==4953
    q=read('paired_triples')
    for m,g in q.groupby('menu'):
        assert g.triple.nunique()==84 and len(g)==168
        v=g.pivot(index='triple',columns='arm',values='pilot');near(v.shared,v.distinct)
        for arm,b in g.groupby('arm'):
            r=read('paired').query("menu==@m and arm==@arm and omit=='none'").iloc[0]
            near([r.slope,r.ratio],[b['cov'].mean()/b.vp.mean(),b.var_linked.mean()/b.var_raw.mean()])
    print('PASS external triples and deletion ranges, paired panels, uniform and adaptive label counts')
    k=read('kitti_transfer');assert (k.source!=k.target).all() and not set([13,16,17,19])&set(k.source.tolist()+k.target.tolist())
    assert not read('kitti_grids').eligible.any()
    for r in read('kitti').itertuples():
        s=k[k.suite==r.suite]
        assert len(s)==r.pairs and s.source.nunique()==r.sources and s.target.nunique()==r.targets
        near((s.nine-s.one).groupby(s.target).mean().mean(),r.nine_one)
        if r.suite.endswith('_1'):
            vals=[s[(s.source!=v)&(s.target!=v)].groupby('target').nine_one.mean().mean() for v in set(s.source)|set(s.target)]
            near([min(vals),max(vals)],[r.lower,r.upper])
    print('PASS KITTI support, exclusions, distinct recordings, deletion bounds')
    fixture()
if __name__=='__main__':main()
