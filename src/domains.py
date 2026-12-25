from common5 import *
import decision as dc
import duckdb
def load_wild(strict=False):
    name=Path(os.environ.get('WILD_FILE',CACHE/'wild-responses.parquet'))
    assert hashfile(name)=='a05b82039576b994143f4fc2660dd2f2765099e0442315a18a84c3a945cd4aca'
    db=duckdb.connect();db.execute('SET threads=1')
    q=db.execute("""WITH sub AS (SELECT * FROM read_parquet(?) WHERE task in ('mmlu','mmlu_pro')),
    usable AS (select * from sub where (task='mmlu' and not ?) or item_id not in
      (select item_id from sub group by item_id having count(distinct task)>1)),
    ok AS (select item_id from usable group by item_id having count(*)=65 and count(distinct model)=65
    and count(distinct task)=1 and count(distinct subtask)=1)
    SELECT task,subtask,item_id,model, score from usable join ok using(item_id)
    ORDER BY task,subtask,item_id,model""",[str(name),strict]).df()
    assert q.score.isin([0,1]).all()
    a=q.pivot(index=['task','subtask','item_id'],columns='model',values='score')
    assert len(a.columns)==65 and not a.isna().any().any() and a.index.get_level_values(2).is_unique
    mats={d:{k:1-z.to_numpy(float) for k,z in t.groupby(level=1)} for d,t in a.groupby(level=0)}
    return list(a.columns),mats
def part(data,labels):
    names=sorted(data,key=key)
    rank=names[:12];ok=[k for k in names[12:] if len(data[k])>=180];n=max(3,len(ok)//3)
    train,test=ok[:n],ok[n:]
    assert len(test)>=3
    subset=lambda j:{k:data[k] for k in j}
    rows=[dict(benchmark='mmlu',group=k,size=len(data[k]),role='rank' if k in rank else 'calibrate' if k in train else 'test' if k in test else 'small') for k in names]
    return np.mean([data[k].mean(0) for k in rank],0),subset(train),subset(test),rows
def datasets():
    with np.load(CACHE/'vision0.npz') as x,np.load(CACHE/'vision1.npz') as y:
        assert np.array_equal(x['names'],y['names'])
        rank=[];cal={};test={};shift={};rows=[]
        for cls in range(10):
            k=str(cls);a=rand('cifar',k).permutation(x['loss'][x['target']==cls].astype(float))
            assert len(a)==1000
            rank.append(a[:200].mean(0));cal[k]=a[200:500];test[k]=a[500:];shift[k]=y['loss'][y['target']==cls].astype(float)
            for r,b in [('rank',a[:200]),('calibrate',cal[k]),('test',test[k]),('external',shift[k])]:
                rows.append(dict(benchmark='cifar',group=k,size=len(b),role=r))
        yield 'cifar',list(x['names']),np.mean(rank,0),cal,test,shift,rows
    names,t=load_wild();ref,cal,test,rows=part(t['mmlu'],names)
    pro={k:x for k,x in t['mmlu_pro'].items() if len(x)>=180}
    for k,u in t['mmlu_pro'].items():rows.append(dict(benchmark='mmlu_pro',group=k,role='test' if k in pro else 'small',size=len(u)))
    yield 'mmlu',names,ref,cal,test,None,rows
    yield 'mmlu_pro',names,ref,cal,pro,None,[]
    names,t=load_wild(True);a=t['mmlu'];order=sorted(a,key=key)
    v=np.mean([a[k].mean(0) for k in order[:12]],0)
    small=[k for k in order[12:] if len(a[k])<180]
    c={'block'+str(i):np.concatenate([a[k] for k in small[i::3]]) for i in range(3)}
    te={k:a[k] for k in order[12:] if len(a[k])>=180}
    info=[dict(benchmark='strict',group=k,size=len(a[k]),role='rank' if k in order[:12] else ('test' if k in te else 'calibrate')) for k in order]
    yield 'strict',names,v,c,te,None,info
def bundles(case,role,groups,shift,ix,prior):

    n=CFG['repeats'];pools={}
    for k,x in groups.items():
        x=x[:,ix];assert len(x)>=180
        pools[k]=x
    for keys in itertools.combinations(sorted(pools),3):
        g=rand(case,role,*keys)
        p=[];q=[];u=[];h=[];tar=[];alt=[]
        for k in keys:
            x=pools[k];idx=np.array([g.choice(len(x),126,replace=False) for i in range(n)])
            take=x[idx]
            held=(x.sum(0)-take.sum(1))/(len(x)-126)
            src=take.reshape(n,3,42,len(ix))
            p.append(src[:,:,:6].mean(2));q.append(src[:,:,6:].mean(2))
            u.append(src[:,:,6:18].mean(2));h.append(src[:,:,6:30].mean(2))
            tar.append(held)
            if shift is not None:alt.append(shift[k][:,ix].mean(0))
        y=np.mean(tar,axis=0);b=tuple(np.stack(j,1) for j in [p,q,u,h])+(prior,y)
        yield keys,b,np.broadcast_to(np.mean(alt,0),y.shape) if alt else None
def run():
    rows=[];ranking=[];inventory=[];policyinfo=[];theory=[]
    for case,names,v,cal,test,shift,info in datasets():
        inventory+=info
        if case!='mmlu_pro':
            for j in range(len(v)):ranking.append(dict(dataset=case,model=names[j],loss=v[j],top10=int(j in np.argsort(v.round(12),kind='stable')[:10])))
        for menu,ix in [('top10',np.sort(np.argsort(v.round(12),kind='stable')[:10])),('full',np.arange(len(v)))]:
            prior=v[ix];training='mmlu' if case=='mmlu_pro' else case
            learner=dc.fit_policy((b for _,b,_ in bundles(training,'cal',cal,None,ix,prior)),True,CFG['regression_penalty'])
            log(case,menu,len(test),'groups',dc.ACTIONS[learner.fixed])
            for keys,b,other in bundles(case,'test',test,shift,ix,prior):
                p,q,u,h,r,y=b
                d,c,s,mu,a=dc.apply(p,q,u,h,r,learner,True)
                tag=dict(menu=menu,triple='|'.join(keys))
                policyinfo.append(dict(dataset=case,**tag,fixed=dc.ACTIONS[learner.fixed],**{k:np.mean(a==j) for j,k in enumerate(dc.ACTIONS)}))
                _,top,_,order=dc.inspect_pilot(p,r,True)
                i=np.arange(len(p));t=dc.trials(q);gap=t[i,:,order[:,0]]-t[i,:,order[:,1]]
                vv=np.column_stack([gap[:,j].var(1) for j in dc.FAMILIES])
                for label,y0 in [(case,y)]+([('cifar10.1',other)] if other is not None else []):
                    for z in dc.metrics(d,c,y0,CFG['cost_for_large']*prior.min()):
                        rows.append(dict(dataset=label,**tag,**z,item_labels=270 if z['method']=='elimination' else z['cost'],adaptive_var=vv[i,top].mean(),balanced_var=vv[:,2].mean()))
                    if menu=='top10':
                        for z in dc.contraction(s,mu,y0,True):theory.append(dict(dataset=label,**tag,**z))
    save(inventory,'domain_coverage');save(ranking,'domain_ranks');save(policyinfo,'domain_policy')
    save(theory,'domain_contraction')
    t=save(rows,'domain_triples')
    agg=t.groupby(['dataset','menu','method']).mean(numeric_only=True).reset_index()
    save(agg,'domains')
    out=[]
    for (case,m),x in t.groupby(['dataset','menu']):
        x=x.pivot(index='triple',columns='method',values='loss')
        group=sorted(set('|'.join(x.index).split('|')))
        for a,b in [('adaptive','default'),('adaptive','uniform'),('adaptive','fixed'),('variance','balanced'),('balanced','stop'),('equal_cells','balanced'),('all_rivals','balanced'),('uniform','stop')]:
            e=x[a]-x[b]
            drops=[e[[j not in s.split('|') for s in e.index]].mean() for j in group]
            out.append(dict(dataset=case,menu=m,comparison=a+'-'+b,groups=len(group),triples=len(e),mean=e.mean(),lo=min(drops),hi=max(drops)))
    z=save(out,'domain_contrasts');log(z.query("menu=='top10' and comparison=='variance-balanced'").to_string(index=False))
if __name__=='__main__':run()
