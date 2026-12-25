from common5 import *
import decision as dc
import link,domains,duckdb
def data():
    names,strict=domains.load_wild(True)
    base=strict['mmlu'];prior=np.mean([base[k].mean(0) for k in sorted(base,key=key)[:12]],0)
    meta=pd.read_csv(ROOT/'data/language/inventory/key_coverage.csv',dtype={'item_id':str})
    z=meta.query("task in ['mmlu','mmlu_pro'] and models==65 and records==65 and keys_in_task==1")
    common=z[z.item_id.duplicated(False)&(z.task=='mmlu_pro')].sort_values(['subtask','item_id'])
    assert common.item_id.is_unique
    db=duckdb.connect();db.execute('set threads=1')
    t=db.execute("""SELECT task,item_id,model,score FROM read_parquet(?) WHERE task in ('mmlu','mmlu_pro')
                   and item_id in (select unnest(?))""",[str(Path(os.environ.get('WILD_FILE',CACHE/'wild-responses.parquet'))),common.item_id.tolist()]).df()
    pair=[t[t.task==k].pivot(index='item_id',columns='model',values='score').loc[common.item_id,names] for k in ['mmlu','mmlu_pro']]
    x=1-np.stack([a.to_numpy(float) for a in pair],axis=1)
    assert np.isin(x,[0.,1.]).all()
    d={k:x[common.subtask.to_numpy()==k] for k in sorted(common.subtask.unique(),key=key)}
    eligible=[k for k in d if len(d[k])>=90];cut=len(eligible)//3
    cal,test=eligible[:cut],eligible[cut:]
    save([dict(subject=k,n=len(a),role='test' if k in test else 'calibrate' if k in cal else 'small') for k,a in d.items()],'paired_coverage')
    return d,cal,test,prior
def sampled(d,groups,ix):
    n=CFG['repeats']
    for keys in itertools.combinations(sorted(groups),3):
        g=rand('paired',*keys)
        cells=[];ys=[]
        for k in keys:
            x=d[k][...,ix]
            ids=np.stack([g.choice(len(x),36,replace=False) for _ in range(n)])
            assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
            a=x[ids];ys.append((x[:,1].sum(0)-a[:,:,1].sum(1))/(len(x)-36))
            cells.append(a.reshape(n,2,3,6,2,len(ix)).mean(3))
        v=np.stack(cells,1)
        yield '|'.join(keys),v[:,:,0,:,0,:],v[:,:,0,:,1,:],v[:,:,1,:,1,:],np.mean(ys,0)
def run():
    d,cal,test,prior=data()
    rows=[]
    for menu,ix in [('top10',np.sort(np.argsort(prior.round(12),kind='stable')[:10])),('full',np.arange(len(prior)))]:
        for j,design in enumerate(['shared','distinct']):
            b=link.beta((s[1],s[2+j]) for s in sampled(d,cal,ix))
            for sub,p,q,r,y in sampled(d,test,ix):
                a=[q,r][j];tmp,st=link.evaluate(p,a,b,True)
                tmp['pilot']=dc.probabilities(p.mean((1,2)),True)
                tmp['pro_only']=dc.probabilities(dc.trials(a)[:,6:],True).mean(1)
                tmp['default']=np.broadcast_to(dc.probabilities(prior[ix].round(12)),y.shape)
                loss={k:(u*y).sum(1).mean() for k,u in tmp.items()}
                rows.append(dict(menu=menu,arm=design,triple=sub,**st,**loss))
    t=save(rows,'paired_triples')
    def stat(g):
        v=g.mean(numeric_only=True)
        return dict(**v.to_dict(),slope=v['cov']/v.vp,ratio=v.var_linked/v.var_raw,fit_ratio=v.var_fitted/v.var_raw,
                    full_gap=v.linked-v.raw,fit_gap=v.fitted-v.raw)
    summary=[]
    for (m,arm),g in t.groupby(['menu','arm']):
        for drop in ['none']+test:
            h=g if drop=='none' else g[[drop not in k.split('|') for k in g.triple]]
            summary.append(dict(menu=m,arm=arm,omit=drop,n=len(h),**stat(h)))
    s=save(summary,'paired')
    log(s.query("omit=='none'").round(6).to_string(index=False))
if __name__=='__main__':run()
