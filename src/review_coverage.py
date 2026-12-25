from common5 import *
import lab as L
from scale import round_robin
def main():
    units=pd.read_csv(L.V/'prior/scieval-v2/data/source_groups.csv').set_index('video').cluster
    sizes=[1,3,9,27,81];widths=[1,2,6,18,54,162]
    rows=[]
    for v in L.VIDEOS:
        z=L.get(v)
        cp,ni,ids=z['cp'],z['npid'],z['ids']
        pool=np.unique(np.r_[cp,ni]);k=L.COUNT[ids]
        if len(cp)<81:continue
        orders=[];targets=[]
        g=rand('equal-label',v)
        for _ in range(200):
            src=g.permutation(pool)[:len(pool)//2]
            c=np.flatnonzero(np.isin(cp,src));n=np.isin(ni,src)
            if len(c)<81 or len(np.unique(k[n]))<4 or len(np.unique(k[~n]))<4:continue
            assert not np.isin(cp[c],ni[~n]).any()
            orders.append(round_robin(c,cp,g,81))
            targets.append(L.target(z['Y'][~n].astype(float),ids[~n]))
        if not orders:continue
        A,Y=np.stack(orders),np.stack(targets);N=len(Y)
        assert np.all(np.diff(np.sort(A,axis=1),axis=1)>0)
        masks=[np.flatnonzero(L.COUNT==j) for j in range(1,5)]
        maskqueue=[b[g.random((N,len(b))).argsort(1)] for b in masks]
        stack=[]
        for ix in range(70):
            a=np.stack([m[:,ix] for m in maskqueue if ix<m.shape[1]],1)
            stack.append(np.take_along_axis(a,g.random(a.shape).argsort(1),1))
        order=np.column_stack(stack)
        np.testing.assert_array_equal(np.sort(order,axis=1),np.tile(np.arange(1,163),(N,1)))
        W=np.zeros((N,len(widths),163))
        for b,width in enumerate(widths):
            mask=order[:,:width]
            for j in range(1,5):
                xi=L.COUNT[mask]==j
                W[np.arange(N)[:,None],b,mask]+=xi/(min(4,width)*np.maximum(1,xi.sum(1,keepdims=True)))
        np.testing.assert_allclose(W.sum(-1),1)
        np.testing.assert_allclose(W[:,-1],np.tile(L.POOL,(N,1)))
        X=z['X'];running=np.zeros((N,163,8));previous=0
        for nh in sizes:
            for j in range(previous,nh):running+=X[A[:,j]]
            previous=nh
            scores=W@(running/nh)
            choices=Y[np.arange(N)[:,None],np.argmin(scores,axis=-1)]
            npeople=np.mean([len(np.unique(cp[a[:nh]])) for a in A])
            for width,loss in zip(widths,choices.T):
                rows.append(dict(video=v,cluster=units.get(v,v),n=N,histories=nh,masks=width,calls=nh*width,
                                 people=npeople,loss=loss.mean(),default=Y[:,7].mean()))
    a=save(rows,'review_coverage')
    log(a.groupby(['histories','masks']).loss.mean().unstack().round(3))
    log('videos and splits',a.video.nunique(),a.groupby('video').n.first().sum())
if __name__=='__main__':main()
