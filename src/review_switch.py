from common5 import *
import pedestrian as pp
import lab as L
import decision as dc
def main():
    g=rand('paired candidate replacement')

    keys=list(range(22))
    pool=np.setdiff1d(keys,[1,3,9])
    cores=np.array([np.sort(g.choice(pool,7,replace=False)) for _ in range(80)])
    assert len(np.unique(cores,axis=0))==80
    out=[];paired=[];who=[]
    for v,s in table('pp_blocks').groupby('video'):
        _,_,rep,(p,q,*_),h,*_=pp.actual(v)
        a=p.mean((1,2))[:,None]
        ps=dc.trials(p)[:,6:];qs=dc.trials(q)[:,6:]
        C=(a+2*qs)/3;E=a+2*(qs-ps)/7
        tag=dict(video=v,cluster=s.cluster.iloc[0])
        rows=np.arange(len(p))[:,None]
        def switches(ix):
            i=ix[C[:,:,ix].argmin(-1)]
            j=ix[E[:,:,ix].argmin(-1)]
            return i,j,h[rows,i]-h[rows,j]
        for name,ix in [('original',np.arange(8)),('learned',np.arange(5,22)),('full',np.arange(22))]:
            i,j,d=switches(ix)
            out.append(dict(**tag,menu=name,switch=np.mean(i!=j),harm=np.maximum(d,0).mean(),benefit=-np.minimum(d,0).mean(),
                positive=np.mean(d>1e-9),negative=np.mean(d< -1e-9),net=d.mean(),gross=np.abs(d).mean()))
            if name=='original':
                for k in ix:
                    who.append(dict(**tag,model=L.MENU[k],entered=np.mean((i!=j)&(i==k)),exited=np.mean((i!=j)&(j==k)),
                        into=np.mean(d*(i==k)),away=np.mean(d*(j==k)),net=np.mean(d*((i==k)|(j==k)))))
        for j,core in enumerate(cores):
            values={L.NAMES[k]:switches(np.sort(np.append(core,k)))[-1].mean() for k in [1,3,9]}
            paired.append(dict(**tag,core=j,models=' '.join(map(str,core)),**values))
    z=save(out,'review_switches')
    u=save(who,'review_flows')
    r=save(paired,'review_substitution')
    y=z.groupby('menu')[['switch','positive','negative','harm','benefit','net','gross']].mean()
    y['signed_per_switch']=y.net/y.switch;y['abs_per_switch']=y.gross/y.switch
    log(save(y.reset_index(),'review_switch_summary').round(5).to_string(index=False))
    log(u.groupby('model').mean(numeric_only=True).round(5).to_string())
    by=r.groupby('core')[['CV2','Hold','Attention']].mean()
    log(by.describe().round(4).to_string())
    var=r.groupby('video').mean(numeric_only=True)
    gr=r.groupby('video').cluster.first()
    res=[]
    for j in ['CV2','Hold']:
        res.append(dict(vary=j,**L.cluster_ci(var[j]-var.Attention,gr,draws=50000)))
    log(save(res,'review_swaps').round(5).to_string(index=False))
if __name__=='__main__':main()
