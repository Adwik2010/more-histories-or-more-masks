from pathlib import Path
import numpy as np, pandas as pd, itertools as it, hashlib
v5=Path(__file__).resolve().parents[1];v4=v5/'prior/scieval-v4';v3=v4/'prior/scieval-v3';v2=v3/'prior/scieval-v2'
def read(name,v=v5):return pd.read_csv(v/'results'/(name+'.csv'))
def seed(s,k):return np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:16],16)+k)
def ld(p):
 with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
import os
base=v5/'replay'
v3cache=Path(os.environ.get('WIN_WORK',base/'v3/cache'))
v5cache=Path(os.environ.get('V5_CACHE',base/'cache'))
kitdir=Path(os.environ.get('KITTI_DIR',v5cache/'kitti'))
wild=Path(os.environ.get('WILD_FILE',v5cache/'wild-responses.parquet')).resolve()

import duckdb
db=duckdb.connect();db.read_parquet(str(wild)).create_view('wild_table');db.execute("set threads=1;set memory_limit='1GB'")
u=db.execute("select task,subtask,item_id,model,score from wild_table where task in ('mmlu','mmlu_pro')").df()
def unique(d):
 f=d.groupby('item_id').agg(n=('item_id','size'),s=('subtask','nunique'),m=('model','nunique')).query('n==65 and s==1 and m==65').index
 return d[d.item_id.isin(f)]
a=unique(u[u.task=='mmlu']);b=unique(u[u.task=='mmlu_pro'])
match=np.intersect1d(a.item_id,b.item_id)
assert not set(match)&(set(a.item_id)-set(u[u.task=='mmlu_pro'].item_id))
s=b[b.item_id.isin(match)][['item_id','subtask']].drop_duplicates().sort_values(['subtask','item_id'])
m0=a[a.item_id.isin(match)].pivot(index='item_id',columns='model',values='score')
m1=b[b.item_id.isin(match)].pivot(index='item_id',columns='model',values='score')
assert (m0.columns==m1.columns).all()
prior=read('domain_ranks').query('dataset=="strict"').set_index('model').loc[m0.columns]
pairs={k:1-np.stack([x.loc[z.item_id].values for x in [m0,m1]],1) for k,z in s.groupby('subtask')}
g=sorted([k for k in pairs if len(pairs[k])>=90],key=lambda k:hashlib.sha256(k.encode()).digest())
cal,test=g[:len(g)//3],g[len(g)//3:]
print('paired',len(match),len(cal),len(test),sum(len(pairs[k]) for k in test))
def cases(which,menu):
 cols=np.arange(65) if menu=='full' else np.flatnonzero(prior.top10)
 for triple in it.combinations(sorted(which),3):
  g0=seed('paired/'+'/'.join(triple),501227)
  Y=[];P=[];Q=[];R=[]
  for k in triple:
   x=pairs[k][:,:,cols];j=np.array([g0.choice(len(x),36,False) for _ in range(24)])
   Y.append(np.array([x[np.setdiff1d(np.arange(len(x)),b),1].mean(0) for b in j]))
   P.append(x[j[:,:18],0].reshape(24,3,6,len(cols)).mean(2));Q.append(x[j[:,:18],1].reshape(24,3,6,len(cols)).mean(2));R.append(x[j[:,18:],1].reshape(24,3,6,len(cols)).mean(2))
  def arr(f):return np.stack([np.mean([f[i][:,p[i]] for i in range(3)],0) for p in it.permutations(range(3))],axis=1)
  yield '|'.join(triple),arr(P),arr(Q),arr(R),np.mean(Y,0)
def res(x):
 v=x-x.mean(1,keepdims=True);return v-v.mean(2,keepdims=True)
tr=read('paired_triples')
for menu in ['top10','full']:
 vals=[]
 for k,P,Q,R,Y in cases(cal,menu):
  vals.append([np.mean(res(P)*res(j)) for j in [P,Q,R]])
 a,b,c=np.mean(vals,0)
 for k,P,Q,R,Y in cases(test,menu):
  for arm,x,coef in [('shared',Q,b/a),('distinct',R,c/a)]:
   expected=tr[(tr.menu==menu)&(tr.arm==arm)&(tr.triple==k)].iloc[0]
   pm=P.mean(1,keepdims=True)
   def loss(z):
    choose=(z-z.min(2,keepdims=True)<1e-11)
    return ((Y[:,None]*choose).sum(2)/choose.sum(2)).mean()
   for name,amt in [('raw',0.),('linked',1.),('fitted',np.clip(coef,0,1))]:
    t=pm/3+2*(x-amt*(P-pm))/3
    np.testing.assert_allclose([loss(t),np.mean(res(t)**2),coef],[expected[name],expected['var_'+name],expected.beta],atol=1e-10)
 print('PASS paired',menu)
print(read('paired').query('omit=="none"')[['menu','arm','slope','ratio','full_gap','fit_gap']])
