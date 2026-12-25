from common5 import *
import lab as L
import forecasters as f
import learn
from lab import MASKS,COUNT
import torch
from torch import nn
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
spec=list(itertools.product(CFG['widths'],CFG['mixtures'],CFG['losses']))
def label(w,p,l):return 'W%d_%d_%s'%(w,100*p,l)
extra=[label(*s) for s in spec]
names=L.NAMES+extra
class Head(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.m=nn.Sequential(nn.Linear(43,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,96))
    def forward(self,z,d):
        return torch.bmm(self.m(z).reshape(-1,12,8),d)
def fit():
    tr,va=f.build('fit'),f.build('valid')
    x,t,y,ids=f.subset(va,va[3]>0);rows=[]
    for w,p,l in spec:
        tag=label(w,p,l)
        torch.manual_seed(CFG['seed']);g=rand('same',p)
        model=Head(w);steps=CFG['train_steps'];size=CFG['batch']
        optim=torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.0001)
        best=np.inf
        for start in range(0,steps,50):
            n=50*size
            batches=[f.balanced(tr,a,int(n*b),g) for a,b in [('art',1-p),('real',p)] if b>0]
            o=g.permutation(n);xx,tt,yy=[np.concatenate(a)[o] for a in zip(*batches)]
            z,d,anchor=f.net_input(xx,tt)
            ref=torch.Tensor(yy-anchor[:,None])
            for r in range(0,n,size):
                j=slice(r,r+size);pred=model(z[j],d[j])
                err=(pred-ref[j]).square().sum(-1)
                loss=(err+1).sqrt().mean() if l=='absolute' else err.mean()/100
                optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optim.step();sch.step()
            if (start+50)%CFG['check_every']==0:
                val=L.target(f.errors(f.network(x,t,model),y),ids)
                rows.append(dict(model=tag,width=w,real=p,loss=l,step=start+50,validation=val))
                if val<best:
                    best=val;win=start+50;torch.save(model.state_dict(),CACHE/'fit'/(tag+'.pt'))
        for v in rows:
            if v['model']==tag:v['selected']=int(v['step']==win)
        log(tag,win,round(best,4))
    save(rows,'training')
def nets():
    models=[]
    for tag,(w,_,_) in zip(extra,spec):
        m=Head(w);m.load_state_dict(torch.load(CACHE/'fit'/(tag+'.pt'),map_location='cpu',weights_only=True))
        models.append(m.eval())
    return models
def predict(x,t,n):
    z,d,a=f.net_input(x,t)
    with torch.no_grad():return torch.stack([m(z,d) for m in n],1).numpy()+a[:,None,None]
def score():
    models=nets();prev=f.load_models();new=learn.models();scores=[]
    vids=list(L.v3('defaults').video)
    assert not set(vids)&set(L.VIDEOS)
    for vi,v in enumerate(vids+L.VIDEOS):
        val=v in vids
        a=L.get(v,'raw');x,t,y,ids=[a[b] for b in ['x','t','y','ids']]
        c=np.flatnonzero(ids==0);m=np.flatnonzero(ids>0)
        ix=np.r_[np.repeat(c,163),m];mi=np.r_[np.tile(np.arange(163),len(c)),ids[m]]
        dest=np.empty((len(ix),len(extra)),dtype='f')
        for k in range(0,len(ix),2048):
            sl=slice(k,k+2048);jj=ix[sl]
            z=np.where(MASKS[mi[sl],:,None],x[jj],np.nan)
            pred=predict(z,t[jj],models)
            dest[sl]=f.errors(pred,y[jj,None])
        if len(c) and vi==0:
            b=np.tile(x[c[0]],(163,1,1));u=np.tile(t[c[0]],(163,1));b[~MASKS]=1e9
            np.testing.assert_allclose(predict(np.where(MASKS[:,:,None],b,np.nan),u,models),
                       predict(np.where(MASKS[:,:,None],np.tile(x[c[0]],(163,1,1)),np.nan),u,models))
        assert np.isfinite(dest).all()
        X=dest[:len(c)*163].reshape(len(c),163,-1) if len(c) else np.empty((0,163,len(extra)))
        Y=dest[len(c)*163:]
        if val:
            if len(c):old,obs=f.losses(x,t,y,ids,prev)
            else:old,obs=np.empty((0,163,8)),f.errors(f.safe(x[m],t[m],ids[m],prev),y[m,None])
            u,b=learn.newloss(x,t,y,ids,new)
            X=np.concatenate([old,u,X],-1);Y=np.column_stack([obs,b,Y])
            scores.append(dict(video=v,**dict(zip(names,L.target(Y.astype(float),ids[m])))))
        np.savez_compressed(CACHE/'scores'/(v+'.npz'),X=X,Y=Y)
        if vi%6==0:log('score',vi,v,len(c),len(m))
    d=save(scores,'validation')
    old=L.v3('defaults').set_index('video')
    np.testing.assert_allclose(d.set_index('video').loc[old.index,L.MENU],old[L.MENU],atol=5e-5,rtol=1e-5)
    log('PASS v3 validation parity')
    save([dict(model=k,validation=d[k].mean()) for k in names],'ranking')
if __name__=='__main__':
    if '--score-only' not in sys.argv:fit()
    score()
