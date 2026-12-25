import numpy as np,itertools
PERM=np.array(list(itertools.permutations(range(3))))
FAMILIES=[slice(0,3),slice(3,6),slice(6,12)]
ACTIONS=['default','stop','stop_shrink','uniform','uniform_shrink','balanced','row','column','variance','all_rivals','equal_cells']
def trials(a):
    assert a.ndim==4 and a.shape[1:3]==(3,3)
    return np.concatenate([a.mean(2),a.mean(1),a[:,np.arange(3),PERM].mean(2)],axis=1)
def probabilities(z,ties=False):
    if ties:
        mask=z<=z.min(-1,keepdims=True)+1e-11
        return mask/mask.sum(-1,keepdims=True)
    return np.eye(z.shape[-1])[z.argmin(-1)]
def family(p,j):
    w=np.stack([p[:,s].mean(1) for s in FAMILIES],1)
    return w[:,j] if np.isscalar(j) else w[np.arange(len(j)),j]
def inspect_pilot(p,prior,ties=False):

    n=len(p);i=np.arange(n);a=p.mean((1,2));m=a.shape[1]
    tie=lambda x:np.round(x,12) if ties else x
    ref=np.broadcast_to(prior,a.shape);b=tie(ref).argmin(1)
    order=np.argsort(tie(a),axis=1,kind='stable');lead,runner=order[:,0],order[:,1]
    t=trials(p);d=t-t[i,:,lead][:,:,None];delta=d[i,:,runner]
    var=np.column_stack([delta[:,s].var(1) for s in FAMILIES])
    multi=np.column_stack([d[:,s].var(1).sum(1) for s in FAMILIES])
    scale=np.maximum(ref.mean(1),1e-8)
    x=p.reshape(n,9,m);z=x-x[i,:,lead][:,:,None];margin=a[i,runner]-a[i,lead]
    dif=z[i,:,b];g=ref[i,lead]-ref[i,b]
    winner=tie(x).argmin(-1);margins=a-a.min(1,keepdims=True)
    feat=np.column_stack([a.min(1)/scale,a.mean(1)/scale,a.std(1)/scale,margin/scale,
        margins[i,b]/scale,g/scale,dif.std(1)/scale,z[i,:,runner].std(1)/scale,
        (winner==b[:,None]).mean(1),(winner==lead[:,None]).mean(1),
        (tie(t).argmin(-1)==lead[:,None]).mean(1),(tie(t).argmin(-1)==b[:,None]).mean(1),
        np.sqrt(var)/scale[:,None],np.sqrt(multi/m)/scale[:,None],
        np.sqrt((z.std(1)**2).mean(1))/scale,
        (margins<=.1*scale[:,None]).mean(1),lead==b,margin/(1e-8+z[i,:,runner].std(1))])
    return np.clip(feat,-10,10),tie(var).argmin(1),tie(multi).argmin(1),order
class RiskPolicy:

    def fit(self,features,action_values,weights,penalty=.2):
        w=np.asarray(weights,dtype=float);w=w/w.sum()
        self.center=w@features
        self.scale=np.sqrt(w@((features-self.center)**2)).clip(.05)
        z=(features-self.center)/self.scale
        a=action_values-action_values[:,[0]]
        self.intercept=w@a
        self.beta=np.linalg.solve((z.T*w)@z+penalty*np.eye(z.shape[1]),(z.T*w)@(a-self.intercept))
        self.fixed=int(self.intercept.argmin())
        return self
    def select(self,x):
        y=(x-self.center)/self.scale@self.beta+self.intercept
        return y.argmin(1),y[:,3:].argmin(1)+3
def views(p,q,u,h,prior,ties=False):

    n=len(p);i=np.arange(n);a=p.mean((1,2));ref=np.broadcast_to(prior,a.shape)
    f,rule,multi,rank=inspect_pilot(p,ref,ties)
    t=trials(q);orig=trials(p)
    s=(a[:,None]+2*t)/3
    center=(a+2*q.mean((1,2)))/3
    for part in FAMILIES:np.testing.assert_allclose(s[:,part].mean(1),center,atol=1e-9)

    fair=a[:,None]+(2/7)*(t-orig)
    uniform=(a+2*u.mean((1,2)))/3
    pr=lambda z:probabilities(z,ties)
    g=pr(s);default=np.eye(a.shape[1])[(ref.round(12) if ties else ref).argmin(1)]

    m=a.shape[1];k=m//2
    surv=np.zeros_like(a,dtype=bool);surv[i[:,None],rank[:,:k]]=True
    rr=(a+4*h.mean((1,2)))/5
    decisions=dict(default=default,stop=pr(a),stop_shrink=pr(a+ref),uniform=pr(uniform),uniform_shrink=pr(uniform+ref),
        balanced=family(g,2),row=family(g,0),column=family(g,1),variance=family(g,rule),
        all_rivals=family(g,multi),equal_cells=family(pr(fair),2),
        elimination=pr(np.where(surv,rr,np.inf)),
        repeated_pilot=family(pr((a[:,None]+2*orig)/3),2),equal_variance=family(pr(fair),rule),
        family_random=sum(family(g,j) for j in range(3))/3)
    return f,decisions,s,center
def stock(n,m):
    z={a:np.full(n,162.) for a in ACTIONS+['equal_variance','repeated_pilot','elimination','family_random']}
    z['default'][:]=0
    for k in ['stop','stop_shrink','repeated_pilot']:z[k][:]=54
    z['elimination'][:]=54+216*(m//2)/m
    return z
def fit_policy(units,ties=False,penalty=.2):
    data=[]
    for p,q,u,h,r,y in units:
        f,d,_,_=views(p,q,u,h,r,ties)
        val=np.column_stack([(d[a]*y).sum(1) for a in ACTIONS])
        data.append((f,val,np.full(len(p),1/len(p))))
    return RiskPolicy().fit(*[np.concatenate(a) for a in zip(*data)],penalty)
def apply(p,q,u,h,prior,policy,ties=False):

    x=inspect_pilot(p,prior,ties)[0];act,forced=policy.select(x)
    _,d,s,center=views(p,q,u,h,prior,ties)
    n,_,_,m=p.shape;cost=stock(n,m)
    i=np.arange(n);pool=np.stack([d[a] for a in ACTIONS],axis=1)
    c=np.column_stack([cost[a] for a in ACTIONS])
    for name,j in [('adaptive',act),('forced',forced),('fixed',np.full(n,policy.fixed))]:
        d[name]=pool[i,j]

        cost[name]=np.maximum(c[i,j],54.) if name!='fixed' else cost[ACTIONS[policy.fixed]]
    return d,cost,s,center,act
def cvar(a,w):

    ix=np.argsort(-a);z=w[ix];mass=np.minimum(z,np.maximum(0,.1-(np.cumsum(z)-z)))
    return (a[ix]@mass)/.1
def metrics(d,c,y,threshold):
    oracle=y.min(1,keepdims=True);excess=np.maximum(y-oracle,0)
    ref=(d['default']*y).sum(1,keepdims=True)
    rows=[]
    for method,prob in d.items():
        assert np.max(abs(prob.sum(1)-1))<1e-7
        j=prob>0;w=prob[j]/len(prob);reg=excess[j]
        rows.append(dict(method=method,loss=np.sum(prob*y)/len(y),regret=w@reg,
               exact=w@(reg<1e-9),large=w@(reg>threshold),tail=cvar(reg,w),
               avoidable=np.sum(prob*(y>ref+1e-9))/len(y),cost=c[method].mean(),
               source_cells=0 if (c[method]==0).all() else 9))
    return rows
def contraction(s,mu,h,ties=False):

    a=mu[:,None];u=h[:,None];out=[]
    p=probabilities(s,ties);orig=(p*u).sum(2);err=(p*a).sum(2)
    diam=np.ptp(h-mu,axis=1)[:,None]
    for t in [1,.75,.5,.25,0]:
        b=probabilities(a+t*(s-a),ties)
        change=((b-p)*u).sum(2);source=((b-p)*a).sum(2)
        tv=np.abs(b-p).sum(2)/2
        assert source.max()<1e-8 and (change-source-diam*tv).max()<1e-7
        out.append(dict(scale=t,loss=(orig+change).mean(),source=(err+source).mean(),loss_change=change.mean(),
            source_change=source.mean(),switch=tv.mean(),bound=(diam*tv).mean(),worse=(change>1e-9).mean()))
    return out
