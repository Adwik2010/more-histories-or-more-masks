from common5 import *
import lab as L
from base import mot
from other import classical,transfer,panels,local
import pedestrian as ped
import decision as dc
from zipfile import ZipFile
KIT=Path(os.environ.get('KITTI_DIR',CACHE/'kitti'))
def boxes(z,path):
    records=[]
    for line in z.read(path).decode().splitlines():
        a=line.split()
        if len(a) and a[2]=='Pedestrian':
            l,t,r,b=map(float,a[6:10])
            if r>l and b>t:records.append([int(a[0]),int(a[1]),l,t,r-l,b-t])
    return np.array(records,float).reshape(-1,6)
def evaluate(g,d,r,step):
    k=1000/r.width
    offset=np.arange(20)*step
    starts=np.arange(0,r.n-offset[-1],5)
    person,j=np.unique(g[:,1],return_inverse=True)
    idx=np.full((len(person),r.n),-1,int)
    idx[j,g[:,0].astype(int)]=np.arange(len(g));assert (idx>=0).sum()==len(g)
    slots=idx[:,starts[:,None]+offset]
    i,s=np.where((slots>=0).all(2));sel=slots[i,s]
    raw=np.full((len(g),2),np.nan)
    for t in np.unique(g[:,0]):
        ix=g[:,0]==t
        raw[ix]=mot.boxes(g[ix,2:],d[d[:,0]==t,2:],.50)
    x=raw[sel[:,:8]]*k;y=(g[sel[:,8:],2:4]+g[sel[:,8:],4:6]/2)*k
    t=np.tile((offset-offset[7])/10,(len(sel),1))
    ids=mot.mask_ids(np.isfinite(x[:,:,0]))
    X,Y=classical(x,t,y,ids)
    a=dict(X=X,Y=Y,cp=person[i[ids==0]],npid=person[i[ids>0]],ids=ids[ids>0],ct=starts[s[ids==0]]/10)
    return a,dict(gt=len(g),detections=len(d),matches=np.isfinite(raw[:,0]).sum(),windows=len(sel),complete=len(X),gap=len(Y),
              people=len(person),misscounts=len(np.unique(L.COUNT[ids[ids>0]])))
def run():
    meta=pd.read_csv(ROOT/'data/kitti/frames.csv',dtype={'seq':str}).query('mot15==0')
    assert len(meta)==17 and meta.n.sum()==6255
    assert set(meta.seq).isdisjoint({'0013','0016','0017','0019'})
    for r in pd.read_csv(ROOT/'data/kitti/sources.csv').itertuples():
        assert hashfile(KIT/r.filename)==r.sha256
    with ZipFile(KIT/'data_tracking_label_2.zip') as a:
        gt={r.seq:boxes(a,'training/label_02/'+r.seq+'.txt') for r in meta.itertuples()}
    pol,prior=ped.calibration(write=False);w=prior[:4]
    info=[];out=[];localrows=[];grid=[];pairs=[];support=[];omitted=[]
    for det,step in itertools.product(['regionlets','lsvm'],[1,4]):
        suite=det+'_'+str(step);sets={}
        with ZipFile(KIT/('data_tracking_det_2_'+det+'.zip')) as f:
            for r in meta.itertuples():
                v=r.seq;d=boxes(f,'training/det_02/'+v+'.txt')
                b,a=evaluate(gt[v],d,r,step)
                X,Y=b['X'],b['Y']
                sets[v]=(X,Y.mean(0,dtype=float) if len(Y) else None,{v})
                g=None
                if len(X)>=9 and len(Y):
                    localrows+=local(suite,v,X,Y,b['cp'],b['npid'],b['ids'])
                    g=ped.split(b,suite+v,'strict')
                info.append(dict(suite=suite,video=v,day=r.day,n_grids=0 if g is None else len(g[1]),**a))
                if g is not None:
                    arms,t=g;pick,c,_,_,act=dc.apply(*arms,w,pol['physical'])
                    for z in dc.metrics(pick,c,t,w.min()*.1):
                        grid.append(dict(suite=suite,video=v,n=len(t),eligible=len(t)>=20,**z))
        pair,sp=transfer(suite,sets,'detector')
        support+=sp;pairs+=pair
        if not pair:
            log('No qualifying transfer',suite);continue
        x=pd.DataFrame(pair)
        x['ols']=x.target.map({k:y[0] for k,(_,y,_) in sets.items() if y is not None})
        def means(x):return x.groupby('target')[['one','three','nine','nine_one','ols','oracle','changed']].mean().mean()
        z=means(x);drops=[]
        for k in sorted(set(x.target)|set(x.source)):
            t=means(x[(x.source!=k)&(x.target!=k)])
            omitted.append(dict(suite=suite,omitted=k,**t));drops.append(t.nine_one)
        out.append(dict(suite=suite,sources=x.source.nunique(),targets=x.target.nunique(),pairs=len(x),**z,
           lower=min((v for v in drops if np.isfinite(v)),default=np.nan),upper=max((v for v in drops if np.isfinite(v)),default=np.nan),benefit=(x.groupby('target').nine_one.mean()<0).sum()))
    for name,rows in [('coverage',info),('support',support),('transfer',pairs),('omit',omitted),('local',localrows),('grids',grid)]:
        if rows:save(rows,'kitti_'+name)
    log(save(out,'kitti').to_string(index=False))
if __name__=='__main__':run()
