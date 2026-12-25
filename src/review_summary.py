from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1]
D=Path(sys.argv[1]) if len(sys.argv)>1 else R/'results'
def data(x):return pd.read_csv(D/(x+'.csv'))
def store(df,x):
    pd.DataFrame(df).to_csv(D/(x+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
def weights(groups,B=50000):
    ids,idx=np.unique(groups,return_inverse=True);n=len(ids)
    rng=np.random.default_rng(122426)
    draw=rng.integers(n,size=(B,n))
    W=np.zeros((B,n),np.int16)
    np.add.at(W,(np.arange(B)[:,None],draw),1)
    W=W[:,idx]
    return W/W.sum(1)[:,None]
def interval(x,W):
    d=np.array(x)
    lower,lo,hi,upper=np.quantile(W@d,[.0025,.025,.975,.9975])
    return dict(mean=d.mean(),lo=lo,hi=hi,adjlo=lower,adjhi=upper,n=len(d),median=np.median(d),
        positive=(d>1e-8).sum(),negative=(d< -1e-8).sum(),drop3=np.delete(d,np.argsort(abs(d))[-3:]).mean())
def run():
    allsets=pd.concat([data('review_menu_video'),data('review_lstm_video')])
    allsets['correction']=allsets.call-allsets.corrected
    allsets['weight']=allsets.call-allsets.equal
    allsets['continuation']=allsets.call-allsets.pilot
    allsets['eq_vs_stop']=allsets.equal-allsets.pilot
    allsets['precision_rule']=allsets.var_rule-allsets.call
    allsets['breadth']=allsets.single-allsets.nine
    grid=allsets[allsets.menu=='original'].set_index('video').sort_index()
    W=weights(grid.cluster)
    def sub(name):return allsets[allsets.menu==name].set_index('video').loc[grid.index]
    results=[]
    for name in allsets.menu.unique():
        s=sub(name)
        for c in ['weight','correction','precision_rule','breadth','continuation','eq_vs_stop','switch']:
            r=dict(menu=name,sd=s.sd.mean(),hold=s.hold.iloc[0],cv2=s.cv2.iloc[0],metric=c,**interval(s[c],W if not name.startswith('random') else W[:5000]))
            results.append(r)
    stats=pd.DataFrame(results)
    store(stats,'review_menus')
    small=stats[stats.menu.str.startswith('random')]
    grouped=small.groupby(['metric','cv2','hold'])['mean'].agg(['size','mean','median','min','max']).reset_index()
    store(grouped,'review_spread')
    reg=grid[['cluster','correction','weight','continuation','eq_vs_stop','precision_rule','breadth']].copy()
    reg['learned_weight']=sub('learned').weight
    reg['interaction']=grid.weight-reg.learned_weight
    info=pd.read_csv(R/'prior/scieval-v4/prior/scieval-v3/prior/scieval-v2/data/source_groups.csv').set_index('video').cluster
    X2=data('review_coverage')
    p=X2.query('histories==9').pivot(index='video',columns='masks',values='loss')
    X3=data('review_targets')
    det=X3[X3.target=='detector'].set_index('video')
    rows=[]
    for c in [*reg.columns[1:],'mask_density','source']:
        if c=='mask_density':d=p[1]-p[162]
        elif c=='source':d=det.local_det-det.val_det
        else:d=reg[c]
        g=np.array([info.get(v,v) for v in d.index])
        if c not in ('mask_density','source'):assert (g==reg.cluster).all()
        rows.append(dict(metric=c,groups=len(np.unique(g)),**interval(d,weights(g))))
    assert len(rows)==10
    store(rows,'review_family')
    store(reg.reset_index(),'review_primary_video')
    explore=[]
    def record(test,c):
        g=np.array([info.get(v,v) for v in c.index])
        a=interval(c,weights(g))
        for k in ['adjlo','adjhi']:del a[k]
        explore.append(dict(test=test,groups=len(np.unique(g)),**a))
    record('corrected_minus_stop',grid.corrected-grid.pilot)
    z=data('pp_video').query("menu=='original'").pivot(index='video',columns='method',values='loss')
    record('adaptive_minus_blend',z.adaptive-z.stop_shrink)
    record('adaptive_minus_default',z.adaptive-z.default)
    record('replay_minus_pilot',z.repeated_pilot-z.stop)
    record('all_rivals_minus_balanced',z.all_rivals-z.balanced)
    for target,b in X3.groupby('target'):
        a=b.set_index('video')
        for left,right in [('local_art','val_art'),('local_det','val_det'),('local_art','local_det'),('val_art','val_det'),('local_det','pool_det'),('local_art','pool_art'),('local_det','default'),('local_art','default')]:
            record(target+'_'+left+'-'+right,a[left]-a[right])
    x=X2.pivot(index='video',columns=['histories','masks'],values='loss')
    for left,right in [((9,2),(9,162)),((9,6),(9,162)),((1,162),(9,18)),((9,18),(81,2)),((9,18),(27,6)),((9,18),(9,162)),((27,6),(81,2))]:
        record(str(left)+'-'+str(right),x[left]-x[right])
    y=data('review_curve')
    for rule in ['precision','calls']:
        a=y.query("rule==@rule").set_index('video')
        record(rule+'_minus_equal',a.loss-grid.equal)
    record('no_hold_cv2_weight',sub('neither').weight)
    for k,r in data('review_robust').groupby('rule'):
        a=r.pivot(index='video',columns='weight',values='loss')
        record(k+'_weight',a.calls-a.equal)
    store(explore,'review_sensitivity')
    g=data('review_ratio').set_index('video').loc[grid.index]
    metric=spearmanr(g.ratio,grid.weight)
    v=data('review_calibration')
    ratio=v.M.mean()/v.H.mean()
    factor=(1+ratio/6)/(1+ratio/42)
    z=data('review_default')
    store([dict(var_ratio=ratio,prec=factor,med=g.ratio.median(),below=(g.ratio<14).sum(),rho=metric.statistic,
        default_mix=sum(np.mean(yt,axis=0)@z.boot.values for yt in blocks_by_video())/len(grid))],'review_mechanism')
    print(pd.DataFrame(rows)[['metric','n','groups','mean','lo','hi','adjlo','adjhi','median','positive','drop3']].round(4).to_string(index=False))
def blocks_by_video():
    with np.load(D/'stages.npz',allow_pickle=False) as d:
        v,t=d['video'],d['target']
        for x in np.unique(v):yield t[v==x]
if __name__=='__main__':run()
