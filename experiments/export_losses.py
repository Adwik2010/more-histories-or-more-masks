import sys,zipfile,io,json,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
import common5 as c
import lab as L
import adapt as old
import numpy as np
def main():
    out=Path(sys.argv[1]);manifest=[]
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def put(name,payload):
            f=zipfile.ZipInfo(name,(2026,12,24,0,0,0));f.external_attr=0o644<<16
            z.writestr(f,payload,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
            manifest.append(hashlib.sha256(payload).hexdigest()+'  '+name)
        def arr(name,d):
            b=io.BytesIO();np.save(b,d,allow_pickle=False);put(name+'.npy',b.getvalue())
        put('README.txt',b"""PersonPath22, Shuai et al. (ECCV 2022), Amazon, CC BY-NC 4.0.
https://amazon-science.github.io/tracking-dataset/personpath22.html
https://creativecommons.org/licenses/by-nc/4.0/
Changes by the authors. Derived errors and panel indices for noncommercial research.
No frames or person identifiers. Do not attempt identification. No endorsement implied.

Read each .npy with numpy.load(file,allow_pickle=False). Errors are ADE in
thousandths of image width. One folder per supported grid video. X has axes
complete history x mask x candidate. Y holds detector-gap outcomes by
history x candidate. mask_code indexes masks for Y. valid_slots is True at
visible slots. Mask 0 is complete. Candidate order is OLS, CV2, Sen, Hold,
Kalman, Ridge, NetArt, NetReal. For each split, grid indexes X and target
selects rows of Y. Average within each count then across counts to form
the target. pilot and late are shared mask indices. Each count gets 1/4
within a stage. See the companion supplement for replay and provenance.
""")
        arr('valid_slots',L.MASKS)
        with np.load(c.OUT/'stages.npz',allow_pickle=False) as z0:
            videos=z0['video'];p,q,h=[z0[k] for k in ('pilot','late','target')]
        for v in np.unique(videos):
            d=L.get(v);idx=videos==v
            reps,ij,_,gt=old.blocks('PP',v,d)
            masks=old.draw(L.rng('PP',v,'adaptive'),len(ij))
            for t,ref in zip(masks,[p,q]):np.testing.assert_allclose(old.extract(d['X'],ij,t),ref[idx],atol=1e-5)
            spl=old.grid.rng('PP/'+v+'/split')
            ids=np.unique(np.r_[d['cp'],d['npid']]);targets=[]
            for j in range(200):
                sub=spl.permutation(ids)[:len(ids)//2]
                if j in reps:targets.append(~np.isin(d['npid'],sub))
            np.testing.assert_allclose([L.target(d['Y'][s].astype(float),d['ids'][s]) for s in targets],h[idx],atol=1e-6)
            for key,a in [('X',d['X']),('Y',d['Y']),('mask_code',d['ids']),('grid',ij),('rep',reps),('pilot',masks[0][0]),('late',masks[1][0]),('target',targets)]:arr(v+'/'+key,np.asarray(a))
        put('SHA256SUMS.txt',('\n'.join(manifest)+'\n').encode())
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    print(out.name,'bytes',out.stat().st_size,'files',len(manifest),'verified all stage means and targets')
if __name__=='__main__':main()
