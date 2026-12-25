from common5 import *
from concurrent.futures import ThreadPoolExecutor
import urllib.request as url,io
import duckdb
commit='d9982abb0bfc4846b8d13a11e66b887d946205d0'
r='https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/'+commit+'/'
HF='https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet'
def pull(args):
    p,u=args;q=CACHE/'vision'/p;q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():
        for t in range(4):
            try:
                b=url.urlopen(url.Request(u,headers={'User-Agent':'Python study'}),timeout=90).read()
                q.write_bytes(b)
                break
            except OSError:
                if t==3:raise
                time.sleep(2**t)
    return dict(file=p,url=u,sha256=hashfile(q),size=q.stat().st_size)
def main():
    manifest=ROOT/'data/vision.json'
    if manifest.exists():
        prev=json.loads(manifest.read_text());items=[(j['file'],j['url']) for j in prev]
    else:
        tree=json.load(url.urlopen('https://api.github.com/repos/modestyachts/CIFAR-10.1/git/trees/'+commit+'?recursive=1'))['tree']
        items=[('test.parquet',HF),('v6.npy',r+'datasets/cifar10.1_v6_labels.npy')]
        for x in tree:
            p=x['path']
            if p.endswith('_predictions.json') and p.split('/')[1] in ['original_predictions','v6_predictions']:items.append((p,r+p))
    with ThreadPoolExecutor(4) as ex:refs=list(ex.map(pull,items))
    if manifest.exists():assert prev==refs
    (CACHE/'vision.json').write_text(json.dumps(refs,indent=2))
    d=CACHE/'vision';db=duckdb.connect();db.execute('set threads=1')
    col=db.execute('select * from read_parquet(?) limit 0',[str(d/'test.parquet')]).description
    lab=next(c[0] for c in col if c[0] in ['label','labels'])
    a=db.execute('select '+lab+' from read_parquet(?)',[str(d/'test.parquet')]).fetchnumpy()[lab]
    b=np.load(d/'v6.npy',allow_pickle=False).reshape(-1)
    assert tuple(a[:10])==(3,8,8,0,6,6,1,6,3,1) and len(a)==10000 and len(b)==2000
    def data(name):
        return {f.name.split('_predictions.json')[0]:np.array(json.loads(f.read_text())) for f in sorted((d/'model_predictions'/name).glob('*.json'))}
    u,v=data('original_predictions'),data('v6_predictions')
    names=sorted(u.keys()&v.keys())
    print(len(u),len(v),len(names),np.bincount(a),np.bincount(b))
    for i,(x,y) in enumerate([(u,a),(v,b)]):
        z=np.stack([x[k].ravel() for k in names],1)
        assert z.shape==(len(y),len(names)) and np.isin(z,np.arange(10)).all()
        np.savez_compressed(CACHE/('vision%d.npz'%i),target=y,names=np.array(names),loss=(z!=y[:,None]).astype('f'))
if __name__=='__main__':main()
