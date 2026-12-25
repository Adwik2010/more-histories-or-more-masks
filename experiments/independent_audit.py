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


counts=np.repeat(np.arange(5),[1,8,28,56,70]); masks=np.array([[i not in bad for i in range(8)] for k in range(5) for bad in it.combinations(range(8),k)])
recs=read('pp_blocks');links=read('link_moments');ol=read('link_outcomes');grids=read('targets_video')
allb=[];allmeans=[];allraw=[];allfit=[]
for v,recs0 in recs.groupby('video'):
 R=ld(v3cache/'raw'/(v+'.npz'));L=ld(v3cache/'loss'/(v+'.npz'));g=seed('PP/'+v+'/split',251226);h=seed('PP/'+v+'/1',251226);m=seed('PP/'+v+'/adaptive',122426)
 c=R['ids']==0;k=R['ids']>0
 assert np.array_equal(L['ids'],R['ids'][k])
 assert np.array_equal(L['cp'],R['pid'][c]);assert np.array_equal(L['npid'],R['pid'][k])
 assert np.array_equal(masks[R['ids'][k]],np.isfinite(R['x'][k,:,0]))
 assert np.isfinite(R['x'][c]).all();assert np.all(np.diff(R['t'],axis=1)>0)
 people=np.union1d(L['cp'],L['npid']);slots={};valid={};blocks=[]
 for index,(pid,tm) in enumerate(zip(L['cp'],np.rint(L['ct']).astype(int))):slots[(pid,tm)]=index
 for pid,tm in slots:
  if (pid,tm+1) in slots and (pid,tm+2) in slots:valid.setdefault(tm,[]).append(pid)
 valid={tm:set(pids) for tm,pids in valid.items() if len(pids)>=3}
 M=counts[L['ids']];Y=L['Y'].astype('d');X=L['X'].astype('d')
 for rep in range(200):
  src=set(g.permutation(people)[:len(people)//2]);q=np.array([p not in src for p in L['npid']])
  if len(set(M[q]))<4 or len(set(M[~q]))<4:continue
  times=sorted(t for t,a in valid.items() if len(a&src)>=3)
  if not times:continue
  t=h.choice(times);p=h.choice(sorted(valid[t]&src),size=3,replace=False);h.integers(4000)
  i=[[slots[a,t+j] for j in range(3)] for a in p]
  y=np.mean([Y[q&(M==l)].mean(0) for l in range(1,5)],0)
  blocks.append((rep,i,y))
 reps,I,Y=np.array([b[0] for b in blocks]),np.array([b[1] for b in blocks]),np.stack([b[2] for b in blocks])
 assert np.array_equal(reps,recs0.rep)
 n=len(I);P=0;Q=0;U=0;A=0
 for j,(npil,nfol,nu) in enumerate(zip([1,1,2,2],[4,7,11,14],[2,2,4,4]),1):
  ids=np.where(counts==j)[0];ord=ids[np.argsort(m.random((n,len(ids))),axis=1)]
  def panel(p):return X[I[:,:,:,None],p[:,None,None,:]].mean(3)/4
  P+=panel(ord[:,:npil]);Q+=panel(ord[:,npil:npil+nfol]);U+=panel(ord[:,npil:npil+nu])
  A+=X[:,ids].mean(1)[I].mean((1,2))/4
 p=P.mean((1,2));u=U.mean((1,2));r=np.arange(n)
 def sets(f):return np.stack([np.mean([f[:,i,j] for i,j in enumerate(s)],axis=0) for s in it.permutations(range(3))],1)
 a,b=sets(P),sets(Q)
 scores={'stop':p[:,None],'uniform':(p+2*u)[:,None]/3,'balanced':(p[:,None]+2*b)/3,'equal_cells':p[:,None]+2*(b-a)/7,'linked':p[:,None]+2*(b-a)/3}
 for key,t in scores.items():
  winners=t.argmin(2);z=Y[r[:,None],winners]
  if key=='linked':
   out=ol[(ol.dataset=='PP')&(ol.menu=='original')&(ol.family=='balanced')&(ol.method=='linked')&(ol.unit==v)]
   np.testing.assert_allclose(z.mean(),out.loss.iloc[0]);allfit.append(z.mean())
  else:
   np.testing.assert_allclose(z.mean(1),recs0[key].values,atol=2e-8)
   t0=grids[(grids.video==v)&(grids.menu=='original')&(grids.target=='grid')&(grids.method==key)]
   np.testing.assert_allclose(A[r[:,None],winners].mean(),t0.loss.iloc[0])
  if key=='balanced':
   allraw.append(z.mean())
   regret=(z-Y.min(1)[:,None]).ravel()
   top=np.sort(regret)[::-1];h0=len(top)/10;k0=int(h0)
   tail=(top[:k0].sum()+(h0-k0)*top[k0])/h0
   allmeans.append([regret.mean(),tail,np.mean(regret<1e-9)])

 u,vv=np.triu_indices(8,1)
 def delta(t):
  y=t[:,:,u]-t[:,:,vv]
  return y-y.mean(1,keepdims=True)
 g1,g2=delta(a),delta(b)
 ref=links[(links.dataset=='PP')&(links.unit==v)&(links.menu=='original')&(links.family=='balanced')].iloc[0]
 truth=np.array([np.mean(g1**2),np.mean(g2**2),np.mean(g1*g2)])*7/16
 np.testing.assert_allclose(truth,[ref.vp,ref.vq,ref['cov']],atol=1e-8)
 allb.append(truth)
print('PASS PP',len(recs),len(allb),'balanced',np.mean(allraw),'linked',np.mean(allfit))
print('regret CVAR exact',np.mean(allmeans,0),'vp vq cov',np.mean(allb,0))


ks=np.repeat(np.arange(5),[1,8,28,56,70]);mom=[]
for v,n in read('calibration').itertuples(index=False):
 ids=ld(v3cache/'raw'/(v+'.npz'));cp=ids['pid'][ids['ids']==0];ni=ids['pid'][ids['ids']>0];k=ks[ids['ids'][ids['ids']>0]];allp=np.union1d(cp,ni)
 sets={p:np.flatnonzero(cp==p) for p in np.unique(cp) if sum(cp==p)>=3};indices=[]
 g=seed('cal/'+v+'/half',501227)
 for j in range(200):
  s=g.permutation(allp)[:len(allp)//2];q=~np.isin(ni,s)
  available=[p for p in s if p in sets]
  if len(available)<3 or len(set(k[q]))<4:continue
  indices.append([g.choice(sets[p],3,False) for p in g.choice(available,3,False)])
 assert n==len(indices)
 if n<10:continue
 idx=np.stack(indices);X=ld(v5cache/'scores'/(v+'.npz'))['X'][:,:,:8].astype(float)
 g=seed('cal/'+v+'/panels',501227);a=0;b=0
 for j,(n0,n1) in enumerate(zip([1,1,2,2],[4,7,11,14]),1):
  u=np.flatnonzero(ks==j);q=u[np.argsort(g.random((n,len(u))),axis=1)]
  a+=X[idx[:,:,:,None],q[:,None,None,:n0]].mean(3)/4
  b+=X[idx[:,:,:,None],q[:,None,None,n0:n0+n1]].mean(3)/4
 def projections(Z):
  z=np.stack([np.mean([Z[:,i,j] for i,j in enumerate(P)],0) for P in it.permutations(range(3))],1)
  z-=z.mean(1,keepdims=True)
  i,j=np.triu_indices(8,1)
  return z[:,:,i]-z[:,:,j]
 P,Q=projections(a),projections(b)
 mom.append([(P*P).mean(),(P*Q).mean()])
a,b=np.mean(mom,0)
print('calibration',len(mom),b/a)


r=read('pp_blocks');c=read('pp_contrasts').query('primary==1')
for z in c.itertuples():
 a,b=z.contrast.split('-')
 v=(r[a]-r[b]).groupby([r.cluster,r.video]).mean()
 size=v.groupby(level=0).size().to_numpy()
 sums=v.groupby(level=0).sum().to_numpy();G=len(size)
 ix=np.random.default_rng(122426).choice(G,size=(50000,G))
 m=sums[ix].sum(1)/size[ix].sum(1)
 np.testing.assert_allclose([v.mean(),*np.quantile(m,[.005,.995])],[z.mean,z.lower,z.upper],atol=1e-8)
 sd=((G/(G-1))*((sums-size*v.mean())**2).sum()/size.sum()**2)**.5
 print(z.contrast,v.mean(), 'se',sd, 'approx 80% normal sensitivity', 3.417*sd)
j=read('inventory',v3).merge(pd.read_csv(v2/'data/source_groups.csv'),how='left')
overlap=set(j.loc[j.fold!='test','cluster'].dropna())
names=j[(j.fold=='test')&j.cluster.isin(overlap)].video
x=read('pp_video').query('menu=="original"').pivot(index='video',columns='method',values='loss')
y=x[~x.index.isin(names)]
print('source overlap',len(x),len(y),[i for i in x.index if i in set(names)])
for key in ['adaptive-uniform','adaptive-fixed','adaptive-default','equal_cells-stop','balanced-stop']:
 a,b=key.split('-');print(key,(y[a]-y[b]).mean(),(x[a]-x[b]).mean())
m=read('link_outcomes').query('dataset=="PP" and menu=="original" and family=="balanced"').pivot(index='unit',columns='method',values='loss')
n=m[~m.index.isin(names)]
print('linked-raw',(m.linked-m.raw).mean(),(n.linked-n.raw).mean())
print('known source IDs',j[j.video.isin(x.index)].cluster.notna().sum())
d=read('domains');a=read('domain_policy')
for s in ['top10','full']:
 for case,g in a[a.menu==s].groupby('dataset'):
  val=(54+108*(1-g.default-g.stop-g.stop_shrink)).mean(); y=d[(d.menu==s)&(d.dataset==case)&(d.method=='adaptive')].iloc[0].cost
  np.testing.assert_allclose(val,y)
print('adaptive PP cost',r.cost.groupby(r.video).mean().mean());assert r.cost.min()==54
z=read('link_moments')
for a,q in [('raw',0),('linked',1),('fitted',z.clipped)]:
 print(a,'variance error',abs(z['var_'+a]-4/9*(z.vq+q*q*z.vp-2*q*z['cov'])).max())
print('unlinked variance error',abs(z.var_unlinked-4/9*(z.vq+z.vp)).max())
from zipfile import ZipFile
with ZipFile(kitdir/'data_tracking_oxts.zip') as z:
 rows={i:set(tuple(map(float,j.split())) for j in z.read(f'training/oxts/{i:04d}.txt').splitlines()) for i in range(21)}
 print('OXTS total',sum(map(len,rows.values())),'unique',len(set.union(*rows.values())))
 print('unique poses',len({r[:6] for f in rows for r in rows[f]}))


import duckdb
db=duckdb.connect();db.read_parquet(str(wild)).create_view('wild_table');db.execute("set threads=1;set memory_limit='1GB'")

items=db.execute("""select task,subtask,item_id,count(*) n,count(distinct model) k from wild_table where task in ('mmlu','mmlu_pro') group by task,subtask,item_id""").df()
dups=set(items[items.duplicated(['item_id'],keep=False)].item_id)
base=items[items.task=='mmlu'];over=set(base.item_id)&set(items[items.task=='mmlu_pro'].item_id)
p=base[(base.n==65)&(base.k==65)&~base.duplicated(['item_id'],keep=False)]
s=p[~p.item_id.isin(over)]
t=items[(items.task=='mmlu_pro')&(items.n==65)&(items.k==65)&~items.item_id.isin(dups)]
assert not set(t.item_id)&set(p.item_id)
scores=db.execute("select task,subtask,item_id,model,score from wild_table where task in ('mmlu','mmlu_pro')").df()
assert set(scores.score.unique())=={0,1}
cases={}
for case,valid in [('mmlu',p),('strict',s),('mmlu_pro',t)]:
 d=scores.merge(valid,on=['task','subtask','item_id']).pivot(index=['subtask','item_id'],columns='model',values='score')
 assert d.shape==(len(valid),65) and d.notna().all().all()
 cov=read('domain_coverage').query('benchmark==@case')
 known=cov.set_index('group')['size']
 assert (d.groupby(level=0).size()==known.sort_index()).all()
 cases[case]={g:1-z.values for g,z in d.groupby(level=0)}
 if case!='mmlu_pro':
  ranking=np.mean([cases[case][a].mean(0) for a in cov[cov.role=='rank'].group],0)
  np.testing.assert_allclose(ranking,read('domain_ranks').query('dataset==@case').set_index('model').loc[d.columns].loss)
 print('PASS',case,len(valid),len(d))
x=ld(v5cache/'vision0.npz');y=ld(v5cache/'vision1.npz')
v={str(c):seed('cifar/'+str(c),501227).permutation(x['loss'][x['target']==c]) for c in range(10)}
ranking=np.mean([g[:200].mean(0,dtype=float) for g in v.values()],0)
np.testing.assert_allclose(ranking,read('domain_ranks').query('dataset=="cifar"').set_index('model').loc[x['names']].loss)
cases['cifar']={k:f[500:] for k,f in v.items()}
links=read('link_outcomes').query('menu=="top10" and family=="balanced"')
for case in ['cifar','mmlu','strict','mmlu_pro']:
 rankname='mmlu' if case=='mmlu_pro' else case
 ranks=read('domain_ranks').query('dataset==@rankname')
 ix=np.flatnonzero(ranks.top10);assert len(ix)==10
 groupkeys=sorted(read('domain_coverage').query('benchmark==@case and role=="test"').group)
 changes=[];amt=[];ties=[];wins=[];vals=[];differences=[]
 for kk in it.combinations(groupkeys,3):
  g=seed(case+'/test/'+'/'.join(kk),501227);pp=[];qq=[];held=[]
  for k in kk:
   data=cases[case][k].astype(float)[:,ix]
   ids=np.array([g.choice(len(data),126,replace=False) for _ in range(24)])

   held.append(np.array([data[np.setdiff1d(np.arange(len(data)),row)].mean(0) for row in ids]))
   blocks=data[ids].reshape(24,3,42,10)
   pp.append(blocks[:,:,:6].mean(2));qq.append(blocks[:,:,6:].mean(2))
  P=np.stack(pp,1);Q=np.stack(qq,1);H=np.mean(held,0)
  paid=P.mean((1,2));allrows=paid*54
  old=np.argsort(paid,axis=1,kind='stable');new=np.argsort(np.rint(allrows),axis=1,kind='stable')
  changes.append(np.mean(old[:,0]!=new[:,0]));amt.append(np.mean((old[:,:2]!=new[:,:2]).any(1)))
  ties.append(np.mean((np.rint(allrows)==np.rint(allrows).min(1,keepdims=True)).sum(1)>1))
  def picks(F):return np.stack([np.mean([F[:,j,z] for j,z in enumerate(c)],0) for c in it.permutations(range(3))],1)
  p3=picks(P);q3=picks(Q)
  raw=paid[:,None]/3+2*q3/3
  linked=paid[:,None]+2*(q3-p3)/3
  def expected(a,h):
   mask=np.isclose(a,a.min(-1,keepdims=True),atol=1e-11,rtol=0)
   return np.mean((mask*h[:,None]).sum(-1)/mask.sum(-1))
  vals.append([expected(raw,H),expected(linked,H)])
  if case=='cifar':
   H1=np.mean([y['loss'][y['target']==int(k)][:,ix].mean(0,dtype=float) for k in kk],0)
   wins.append([expected(raw,np.tile(H1,(24,1))),expected(linked,np.tile(H1,(24,1)))])
 cmp=links[links.dataset==case].pivot(index='unit',columns='method',values='loss').sort_index()
 true=np.mean(vals,0)
 np.testing.assert_allclose(true,cmp[['raw','linked']].mean(axis=0),rtol=1e-8)
 print('PASS',case,true,'ties leader',np.mean(ties),'pre-fix naive float sorting disagrees with integer counts for leader, top pair',np.mean(changes),np.mean(amt))
 if case=='cifar':
  cmp=links[links.dataset=='cifar10.1'].pivot(index='unit',columns='method',values='loss').sort_index()
  np.testing.assert_allclose(np.mean(wins,0),cmp[['raw','linked']].mean(axis=0),rtol=1e-8)
  print('PASS cifar10.1',np.mean(wins,0))


import sys

import torch
torch.set_num_threads(1)
states={tag:torch.load(v5cache/'fit'/(tag+'.pt'),map_location='cpu',weights_only=True) for tag in read('ranking').model[10:]}
v='uid_vid_00113'
A=ld(v3cache/'raw'/(v+'.npz'));D=ld(v5cache/'scores'/(v+'.npz'));x,t,y,m=[A[k] for k in ('x','t','y','ids')]
masks=np.array([[i not in bad for i in range(8)] for k in range(5) for bad in it.combinations(range(8),k)])
def pred(j,hh,d):
 obs=x[j,hh];anchor=obs[-1]
 rel=np.zeros((8,2));rel[hh]=obs-anchor
 norms=np.sqrt((rel**2).sum(1));adj=np.linalg.norm(np.diff(rel,axis=0),axis=1)*(hh[1:]&hh[:-1])
 f=torch.tensor(np.r_[hh,t[j,:8]/3,np.log1p(norms/10),np.log1p(adj/10),t[j,8:]/5],dtype=torch.float)
 for a in [0,2,4]:
  f=d['m.'+str(a)+'.weight']@f+d['m.'+str(a)+'.bias']
  if a<4:f=torch.nn.functional.silu(f)
 z=f.reshape(12,8).numpy()@rel.astype('f')+anchor
 return np.linalg.norm(z-y[j],axis=-1).mean()
rows=[]
for j in [1,10,56,100,130]:
 for mask in [0,1,8,9,25,100,162]:
  ix=np.flatnonzero(m==0)[j]
  rows.extend([D['X'][j,mask,k]-pred(ix,masks[mask],d) for k,d in enumerate(states.values())])
for j in range(10):
 ix=np.flatnonzero(m>0)[j]
 rows.extend([D['Y'][j,k]-pred(ix,np.isfinite(x[ix,:,0]),d) for k,d in enumerate(states.values())])
print('network discrepancies',len(rows),np.max(np.abs(rows)))
q=read('training')
for k,d in q.groupby('model'):
 assert len(d[d.selected==1])==1 and d[d.selected==1].validation.iloc[0]==d.validation.min()
print('checkpoints',q.model.nunique())
print('top10 cut',read('domain_ranks').groupby('dataset').apply(lambda d:d.nsmallest(12,'loss').loss.iloc[8:].tolist()))
a=read('pp_blocks');print(a.groupby('action').cost.mean())


from zipfile import ZipFile
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
kroot=kitdir
coverage=read('kitti_coverage');supports=read('kitti_support')
ann=ZipFile(kroot/'data_tracking_label_2.zip')
meta=pd.read_csv(kroot/'frames.csv').query('mot15==0')
def rows(z,seq,name):
 data=defaultdict(list)
 for line in z.read(f'training/{name}_02/{seq:04d}.txt').splitlines():
  a=line.split()
  if a[2]!=b'Pedestrian': continue
  box=list(map(float,a[6:10]))
  if min(np.array(box[2:])-box[:2])>0:
   data[int(a[0])].append(box+[int(a[1]),float(a[-1])])
 return data
def center(b):return (b[:2]+b[2:4])/2
def predict(x,mask,u=np.arange(20)):
 p=x[mask];t=u[:8][mask];j=u[8:]
 A=np.column_stack([t,np.ones(len(t))]);B=np.column_stack([j,np.ones(len(j))])
 ols=B@np.linalg.lstsq(A,p,rcond=None)[0]
 cv2=p[-1]+(j-t[-1])[:,None]*(p[-1]-p[-2])/(t[-1]-t[-2])
 sen=np.median([(a-b)/(t[i]-t[l]) for i,a in enumerate(p) for l,b in enumerate(p) if i<l],axis=0)
 line=np.median(p-t[:,None]*sen,axis=0)+j[:,None]*sen
 return np.array([ols,cv2,line,np.tile(p[-1],(12,1))])
counts=np.repeat(np.arange(5),[1,8,28,56,70]); masks=np.array([[i not in bad for i in range(8)] for k in range(5) for bad in it.combinations(range(8),k)])
age=masks[:,::-1].argmax(1)
def loss(x,y,m):return np.linalg.norm(y-predict(x,m),axis=2).mean(1).astype('f')
def trials(needed,r,scheme):
 W=np.zeros((4000,163))
 for k,m in enumerate(needed,1):
  idx=np.where(counts==k)[0]
  if scheme=='block':idx=np.array([i for i in idx if np.ptp(np.where(~masks[i])[0])==k-1])
  pools=[idx] if scheme!='age' else [idx[age[idx]==a] for a in range(k+1)]
  sizes=np.array([len(p) for p in pools]);n=np.ones_like(sizes)
  for _ in range(m-len(n)):n[np.argmax(np.where(n<sizes,m*sizes/sum(sizes)-n,-np.inf))]+=1
  for j,q in zip(pools,n):
   which=j[np.argsort(r.random((4000,len(j))),axis=1)[:,:q]]
   W[np.arange(4000)[:,None],which]=.25*len(j)/len(idx)/q
 return W
r=np.random.default_rng(251226)
age18=trials([4,4,5,5],r,'age')
trials([4,4,5,5],r,'uniform');trials([4,4,5,5],r,'block')
age54=trials([6,11,16,21],r,'age')
full=np.array([0 if k==0 else .25/sum(counts==k) for k in counts])
for typ in ['regionlets','lsvm']:
 det=ZipFile(kroot/f'data_tracking_det_2_{typ}.zip')
 scores=[];sets={};moved=0;paired=0
 for row in meta.itertuples():
  gt=rows(ann,row.seq,'label');da=rows(det,row.seq,'det')
  obs={};tracked={}
  for f,z in gt.items():
   a=np.asarray(z);b=np.asarray(da[f])
   for box in a:tracked[box[4],f]=center(box)
   if not len(b):continue
   common=np.maximum(0,np.minimum(a[:,None,2:4],b[:,2:4])-np.maximum(a[:,None,:2],b[:,:2])).prod(-1)
   area=lambda r:np.prod(r[:,2:4]-r[:,:2],-1)
   iou=common/(area(a)[:,None]+area(b)-common)
   C=np.where(iou>=.5,-iou,1e5)
   i,j=linear_sum_assignment(C)
   for ii,jj in zip(i,j):
    if iou[ii,jj]>=.5:
     obs[a[ii,4],f]=center(b[jj]);scores.append(b[jj,5])
     valid=np.where(iou[ii]>=.5)[0]
     if len(valid)>1:paired+=1
     if b[jj,5]<b[valid,5].max():moved+=1
  for step in [1,4]:
   suite=typ+'_'+str(step)
   x=[];nwin=0;y=[]
   for pid,f in sorted(tracked):
    if f%5 or any((pid,f+step*j) not in tracked for j in range(20)):continue
    nwin+=1
    p=np.array([obs.get((pid,f+step*j),[np.nan,np.nan]) for j in range(8)])*1000/row.width
    truth=np.array([tracked[pid,f+step*j] for j in range(8,20)])*1000/row.width
    seen=np.isfinite(p[:,0])
    if np.sum(seen)==8:x.append((p,truth))
    elif np.sum(seen)>=4:y.append(loss(p,truth,seen))
   support=coverage[(coverage.suite==suite)&(coverage.video==row.seq)].iloc[0]
   assert (support.matches,support.windows,support.complete,support.gap)==(len(obs),nwin,len(x),len(y))
   if y:
    yy=np.mean(y,axis=0,dtype=float)
    norm=supports[(supports.suite==suite)&(supports.group==row.seq)].iloc[0]
    np.testing.assert_allclose(yy,[norm.OLS,norm.CV2,norm.Sen,norm.Hold],atol=1e-5)
   if len(x)>=9:
    X=np.array([[loss(p,t,mask) for mask in masks] for p,t in x])
    rg=seed(f'{suite}/{row.seq:04d}/transfer',122426)
    j=np.array([rg.choice(np.arange(len(x)),9,replace=False) for _ in range(200)])
    ix=rg.integers(4000,size=200)
    mat=np.stack([(X[j[:,0]]*full[:,None]).sum(1),(X[j[:,:3]].mean(1,dtype=float)*age54[ix,:,None]).sum(1),(X[j].mean(1,dtype=float)*age18[ix,:,None]).sum(1)])
    pred=mat.argmin(-1)
    vals=read('kitti_transfer').query('suite==@suite and source==@row.seq')
    for pair in vals.itertuples():
     a=supports[(supports.suite==suite)&(supports.group==pair.target)].iloc[0]
     q=np.array([a.OLS,a.CV2,a.Sen,a.Hold])
     np.testing.assert_allclose(q[pred].mean(1),[pair.one,pair.three,pair.nine],atol=2e-6)
 print('PASS',typ,'matched',len(scores),'candidate score<0',sum(v<0 for v in scores),'multi candidate pairs',paired,'chose lower score than best IoU-valid alternative',moved)
