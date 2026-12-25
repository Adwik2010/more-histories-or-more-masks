from common5 import *
import lab as L
import forecasters as f
import torch
from torch import nn
SEED=73247
where=CACHE/'lstm'
def inp(x):
    valid=np.isfinite(x[:,:,0])
    assert valid.any(1).all() and np.array_equal(valid,np.isfinite(x[:,:,1]))
    j=np.arange(8)
    left=np.maximum.accumulate(np.where(valid,j,-1),1)
    right=np.minimum.accumulate(np.where(valid,j,8)[:,::-1],1)[:,::-1]
    left=np.where(left<0,right,left);right=np.where(right==8,left,right)
    wt=((j-left)/np.maximum(right-left,1))[:,:,None]
    ix=np.arange(len(x))[:,None]
    dense=x[ix,left]*(1-wt)+x[ix,right]*wt
    assert np.isfinite(dense).all()
    d=np.diff(dense,axis=1)/10
    return torch.tensor(np.concatenate([np.zeros_like(d[:,:1]),d],1),dtype=torch.float32),dense[:,-1:]
class RelativeLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Linear(2,16);self.enc=nn.LSTM(16,32,batch_first=True)
        self.d=nn.Linear(2,16);self.dec=nn.LSTM(16,32,batch_first=True)
        self.xy=nn.Linear(32,2)
    def forward(self,d):
        _,(h,_)=self.enc(self.e(d))
        state=h,torch.zeros_like(h)
        u=d[:,-1:];out=[]
        for _ in range(12):
            v,state=self.dec(self.d(u),state)
            u=self.xy(v);out.append(u)
        return torch.cat(out,1).cumsum(1)*10
@torch.no_grad()
def score(m,x,y):
    d,off=inp(x)
    return f.errors(m(d).numpy()+off,y)
def fit():
    tr=f.build('fit');va=f.build('valid');x,t,y,i=f.subset(va,va[3]>0)
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    m=RelativeLSTM(); opt=torch.optim.Adam(m.parameters(),lr=.002)
    best=np.inf;logrows=[]
    for k in range(16):
        b,_,labels=f.balanced(tr,'real',12800,rng)
        vel,a=inp(b);target=torch.tensor(labels-a,dtype=torch.float32)
        for j in range(0,len(vel),128):
            err=m(vel[j:j+128])-target[j:j+128]
            loss=(err.square().sum(-1)+1.).sqrt().mean()
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),10.)
            opt.step()
        if (k+1)%4==0:
            e=L.target(score(m,x,y),i)
            log('step',(k+1)*100,e)
            logrows.append(dict(step=(k+1)*100,validation=e))
            if e<best:
                best=e;torch.save(m.state_dict(),where/'adapted.pt')
    save(logrows,'lstm_fit')
def run():
    where.mkdir(exist_ok=True,parents=True)
    if '--reuse' not in sys.argv:fit()
    m=RelativeLSTM()
    m.load_state_dict(torch.load(where/'adapted.pt',weights_only=True,map_location='cpu'));m.eval()
    videos=table('pp_blocks').video.unique()
    scores=[]
    for v in table('validation').video:
        raw=L.get(v,'raw');z=raw['ids']>0
        scores.append(dict(video=v,LSTM=L.target(score(m,raw['x'][z],raw['y'][z]),raw['ids'][z])))
    save(scores,'lstm_validation')
    for n,v in enumerate(videos):
        raw=L.get(v,'raw');ii=raw['ids'];x,y=raw['x'],raw['y']
        assert np.array_equal(raw['pid'][ii==0],L.get(v)['cp']) and np.array_equal(ii[ii>0],L.get(v)['ids'])
        index=np.repeat(np.flatnonzero(ii==0),163)
        out=np.empty(len(index),np.float32)
        for j in range(0,len(index),1024):
            rows=index[j:j+1024]
            valid=L.MASKS[np.arange(j,j+len(rows))%163,:,None]
            a=np.where(valid,x[rows],np.nan)
            out[j:j+len(rows)]=score(m,a,y[rows])
        target=score(m,x[ii>0],y[ii>0])
        np.savez_compressed(where/(v+'.npz'),X=out.reshape(-1,163),Y=target)
        if n%5==0:log(n,v)
if __name__=='__main__':run()
