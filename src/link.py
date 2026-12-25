from common5 import *
import decision as dc
def contrast(x):return x-x.mean(-1,keepdims=True)
def basis(p,q,family=2):
    p3=dc.trials(p)[:,dc.FAMILIES[family]]
    q3=dc.trials(q)[:,dc.FAMILIES[family]]
    x=p3-p3.mean(1,keepdims=True);y=q3-q3.mean(1,keepdims=True)
    c=(p.mean((1,2))[:,None]+2*q3)/3
    xx,yy=contrast(x),contrast(y)
    moments=np.array([(xx**2).mean(),(yy**2).mean(),(xx*yy).mean()])
    return x,y,c,moments
def beta(b,family=2):
    v=np.mean([basis(p,q,family)[3] for p,q,*tail in b],0)
    return v[2]/max(v[0],1e-15)
def evaluate(p,q,coef,ties=False,family=2):
    x,y,c,(vp,vq,cov)=basis(p,q,family);b=float(np.clip(coef,0,1));mu=c.mean(1,keepdims=True)
    def rule(score):
        np.testing.assert_allclose(score.mean(1),mu[:,0],rtol=1e-10,atol=1e-8)
        return dc.probabilities(score,ties).mean(1),np.mean(contrast(score-mu)**2)
    out={};stat=dict(beta=coef,clipped=b,vp=vp,vq=vq,cov=cov)
    for method,k in [('raw',0.),('linked',1.),('fitted',b)]:
        score=c-(2/3)*k*x
        z,v=rule(score);out[method]=z
        np.testing.assert_allclose(v,(4/9)*(vq+k*k*vp-2*k*cov),atol=1e-8)
        stat['var_'+method]=v
    z,v=rule((c[:,:,None,:]-(2/3)*x[:,None,:,:]).reshape(len(c),c.shape[1]**2,-1))
    np.testing.assert_allclose(v,(4/9)*(vq+vp),atol=1e-8)
    out['unlinked']=z;stat['var_unlinked']=v
    return out,stat
def run():
    import pedestrian as pp
    import lab as L
    import domains as dom
    data=[];stats=[];theory=[]
    def add(tag,unit,p,q,h,coef,ties):
        for j,fam in enumerate(['row','column','balanced']):
            d,s=evaluate(p,q,coef[j],ties,j)
            stats.append(dict(**tag,family=fam,unit=unit,**s))
            for k,b in d.items():
                data.append(dict(**tag,family=fam,unit=unit,method=k,loss=(b*h).sum(1).mean(),regret=((h-h.min(1,keepdims=True))*b).sum(1).mean()))
    val=table('validation').set_index('video')
    pairs=[]
    for v in val.index:
        d=L.read(CACHE/'scores'/(v+'.npz'));raw=L.get(v,'raw');m=raw['ids']
        d.update(cp=raw['pid'][m==0],npid=raw['pid'][m>0],ids=m[m>0])
        z=pp.split(d,v,'cal')
        if z and len(z[1])>=CFG['calibration_minimum']:pairs.append(z[0][:2])
    coef={k:[beta(((p[...,ix],q[...,ix]) for p,q in pairs),j) for j in range(3)] for k,ix in pp.menus().items()}
    a=pd.read_csv(OLD/'results/adaptive_video.csv').query('eligible and dataset=="PP" and menu=="all"')
    for v in a.video:
        _,_,_,(p,q,*_),H,A,B,valid=pp.actual(v)
        for k,ix in pp.menus().items():
            add(dict(dataset='PP',menu=k),v,p[...,ix],q[...,ix],H[:,ix],coef[k],False)
    for case,names,r,cal,test,shift,_ in dom.datasets():
        for menu,ix in [('top10',np.sort(np.argsort(r.round(12),kind='stable')[:10])),('full',np.arange(len(r)))]:
            v=r[ix];training='mmlu' if case=='mmlu_pro' else case
            b=[beta((t for k,t,_ in dom.bundles(training,'cal',cal,None,ix,v)),j) for j in range(3)]
            for keys,t,other in dom.bundles(case,'test',test,shift,ix,v):
                p,q,_,_,_,y=t
                add(dict(dataset=case,menu=menu),'|'.join(keys),p,q,y,b,True)
                if other is not None:add(dict(dataset='cifar10.1',menu=menu),'|'.join(keys),p,q,other,b,True)
    d=save(data,'link_outcomes');z=save(stats,'link_moments')
    summarize()
def summarize():
    d=table('link_outcomes');z=table('link_moments')
    import lab as L
    a=pd.read_csv(OLD/'results/adaptive_video.csv').query('eligible and dataset=="PP" and menu=="all"')
    summary=[];rows=[]
    for (dataset,menu,family),x in d.groupby(['dataset','menu','family']):
        v=x.pivot(index='unit',columns='method',values='loss')
        sub=z[(z.dataset==dataset)&(z.menu==menu)&(z.family==family)].set_index('unit').loc[v.index]
        sums=sub.mean(numeric_only=True);raw=sums.var_raw
        summary.append(dict(dataset=dataset,menu=menu,family=family,n=len(v),**sums.to_dict(),**v.mean().to_dict(),
           slope=sums['cov']/sums.vp,corr=sums['cov']/np.sqrt(sums.vp*sums.vq),
           var_change=sums.var_linked/raw-1,fitted_change=sums.var_fitted/raw-1,
           both=((sub.var_linked<sub.var_raw)&(v.linked<v.raw)).sum()))
        for j,k in [('linked','raw'),('fitted','raw'),('linked','unlinked'),('unlinked','raw')]:
            e=v[j]-v[k];meta=dict(dataset=dataset,menu=menu,family=family,contrast=j+'-'+k)
            if dataset=='PP':
                groups=a.set_index('video').loc[v.index,'group']
                rows.append(dict(**meta,**L.cluster_ci(e,groups)))
            else:
                g=sorted(set('|'.join(e.index).split('|')))
                drops=[e[[k0 not in r.split('|') for r in e.index]].mean() for k0 in g]
                rows.append(dict(**meta,n=len(e),groups=len(g),mean=e.mean(),drop_min=min(drops),drop_max=max(drops)))
        if dataset=='PP':comp=table('pp').query('menu==@menu and method==@family').loss
        else:comp=table('domains').query('dataset==@dataset and menu==@menu and method==@family').loss
        np.testing.assert_allclose(v.raw.mean(),float(comp.iloc[0]),atol=1e-7)
    save(rows,'link_contrasts')
    log(save(summary,'link').query('menu in ["original","top10"] and family=="balanced"').round(6).to_string(index=False))
if __name__=='__main__':
    if '--tables' in sys.argv:summarize()
    else:run()
