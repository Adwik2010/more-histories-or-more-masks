from common5 import *
import lab as L
import adapt as old
import forecasters as f
import duckdb,urllib.request
def inputs():
    cache=Path(os.environ.get('EXTDATA',CACHE/'dance'))
    cache.mkdir(exist_ok=True,parents=True)
    paths={}
    for name,(url,digest) in json.loads((ROOT/'data/final/dance.json').read_text()).items():
        path=cache/name
        if not path.exists():
            with urllib.request.urlopen(url,timeout=100) as rr:b=rr.read()
            assert hashlib.sha256(b).hexdigest()==digest
            path.write_bytes(b)
        assert hashfile(path)==digest
        paths[name]=path
    names=paths['train_seqmap.txt'].read_text().splitlines()[1:]
    a=duckdb.read_parquet(str(paths['sequences.parquet'])).df()
    g=duckdb.read_parquet(str(paths['boxes.parquet'])).df()
    assert len(set(names))==40 and set(names)==(set(g.sequence)&set(a[a.source_split=='train'].sequence))
    assert set(names).isdisjoint(set(L.v3('external_inventory').video))
    for row in a[a.sequence.isin(names)].sort_values('sequence').itertuples():
        assert row.fps==20
        b=g[(g.sequence==row.sequence)&(~g.ignore)&(g.category=='person')&(g.w>0)&(g.h>0)]
        b=b.sort_values(['frame','track_id'])
        assert not b.duplicated(['frame','track_id']).any()
        pos=(b[['x','y']].values+b[['w','h']].values/2)*(1000./row.width)
        ids,idx=np.unique(b.track_id,return_inverse=True)
        lut=np.full((row.num_frames,len(ids)),-1,dtype=int)
        lut[b.frame.to_numpy(int),idx]=np.arange(len(b))
        ticks=np.arange(20)*8
        starts=np.arange(0,row.num_frames-ticks[-1],20)
        grid=lut[starts[:,None]+ticks].transpose(0,2,1)
        i,j=np.where((grid>=0).all(2))
        seq=pos[grid[i,j]]
        yield row.sequence,seq[:,:8],np.tile((ticks-ticks[7])/20,(len(i),1)),seq[:,8:],ids[j],i
def run():
    models=f.load_models();rows=[]
    assert np.isclose(L.POOL.sum(),1) and L.POOL[0]==0
    for v,x,t,y,cp,ct in inputs():
        rec=dict(video=v,people=len(np.unique(cp)),windows=len(cp),starts=0,contrast=np.nan)
        rows.append(rec)
        if len(cp)==0 or len(np.unique(cp))<4:continue
        people,grid=old.grid.scheduled(cp,ct)
        ix,ok=old.grid.options(grid,[0,1,2])
        good=np.flatnonzero(ok.sum(1)>=3);rec['starts']=len(good)
        if len(good)==0:continue
        X,_=f.losses(x,t,y,np.zeros(len(x),int),models)
        assert X.shape==(len(x),163,8)
        means=L.POOL@X.astype(float)
        g=rand('new-records',v)
        blocks=[];targets=[]
        for _ in range(200):
            k=g.choice(good);sel=g.choice(np.flatnonzero(ok[k]),3,replace=False)
            b=ix[k,sel]
            new=~np.isin(cp,people[sel])
            assert new.any() and not np.isin(cp[b],cp[new]).any()
            targets.append(means[new].mean(0));blocks.append(b)
        blocks=np.array(blocks);Y=np.array(targets)
        A,B=old.draw(g,len(Y))
        P=old.extract(X,blocks,A);Q=old.extract(X,blocks,B)
        all_changes=[]
        for perm in itertools.permutations(range(3)):
            ps=P[:,np.arange(3),list(perm)].mean(1)
            qs=Q[:,np.arange(3),list(perm)].mean(1)
            raw=(P.mean((1,2))+2*qs)/3
            corrected=P.mean((1,2))+(2/3)*(qs-ps)
            all_changes.append(Y[np.arange(len(Y)),raw.argmin(1)]-Y[np.arange(len(Y)),corrected.argmin(1)])
        rec['contrast']=np.mean(all_changes)
    a=save(rows,'heldout_recordings')
    effects=a.contrast.dropna().to_numpy()
    assert len(a)==40
    ci=L.cluster_ci(effects,draws=50000)
    log(save([ci],'heldout').to_string(index=False))
if __name__=='__main__':run()
