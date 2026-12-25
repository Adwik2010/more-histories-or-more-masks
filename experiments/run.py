import argparse,sys,os,shutil,subprocess,time,json
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
V=R/'prior/scieval-v4'
steps=['base','inputs','vision','fit','pp','domains','kitti','link','paired','reassignment','review']
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    for s in ['v3-cache','v4-cache','pp-archives','vision-cache','wild','kitti']:p.add_argument('--'+s,type=Path)
    p.add_argument('--stages',choices=steps,nargs='+')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if out==R or any(out.is_relative_to(R/x) for x in ['results','prior','data','paper','src']):p.error('Choose a new output folder')
    t=out/'results';c=out/'cache'
    for d in [c,t]:d.mkdir(parents=True,exist_ok=True)
    v3=(a.v3_cache or out/'v3/cache').resolve();v4=(a.v4_cache or out/'v4/cache').resolve()
    k=(a.kitti or c/'kitti').resolve();w=(a.wild or c/'wild-responses.parquet').resolve()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',WIN_WORK=str(v3),WIN_PP=str(v3/'pp'),WIN_MOT=str(v3/'mot'),
        V4_CACHE=str(v4),V4_OUT=str(out/'v4/results'),V5_CACHE=str(c),V5_OUT=str(t),WILD_FILE=str(w),KITTI_DIR=str(k))
    def call(stage,*args):
        st=time.perf_counter();print('Running',stage,flush=True)
        log=t/(stage+'.log')
        with log.open('w',encoding='utf8') as f:
            pr=subprocess.run([sys.executable,'-u',*args],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
        if pr.returncode:print(log.read_text(encoding='utf8')[-1800:]);pr.check_returncode()
        print('PASS',stage,round(time.perf_counter()-st,2),'s',flush=True)
    for s in ([] if a.verify_only else a.stages or steps):
        if s=='base':
            if not a.v3_cache:call('base3',V/'prior/scieval-v3/experiments/run.py','--out',out/'v3','--stages','base','forecasters',*(['--pp-cache',a.pp_archives.resolve()] if a.pp_archives else []))
            if not a.v4_cache:call('base4',V/'experiments/run.py','--out',out/'v4','--stages','learn','--v3-cache',v3)
            assert (v3/'loss').is_dir() and (v4/'deep').is_dir()
        elif s=='inputs':
            call('language','data/language/acquire.py','--output',w,*(['--offline'] if a.wild else []))
            call('tracking','data/kitti/fetch.py','--out',k,*(['--offline'] if a.kitti else []))
            for name in ['frames.csv','sources.csv']:assert (k/name).read_bytes()==(R/'data/kitti'/name).read_bytes()
            if a.vision_cache and a.vision_cache.resolve()!=c/'vision':shutil.copytree(a.vision_cache.resolve(),c/'vision',dirs_exist_ok=True)
        elif s=='review':
            call('heldout','src/external_frozen.py')
            call('final_coverage','src/review_coverage.py')
            call('final_design','src/review_design.py')
            call('final_switch','src/review_switch.py')
            call('lstm','src/review_lstm.py')
            call('final_extra','src/review_design.py','--lstm')
            call('final_summary','src/review_summary.py',t)
            call('final_audit','experiments/review_audit.py','--results',t)
        elif s=='reassignment':call(s,'src/reassignment.py','--results',t)
        else:call(s,'src/'+('pedestrian' if s=='pp' else s)+'.py')
    if not a.stages or a.verify_only:
        done=[]
        for f in sorted((R/'results').glob('*.csv')):
            if f.stem.startswith('check_'):continue
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(t/f.name),check_dtype=False,
                                          check_exact=False,rtol=1e-5,atol=1e-6,obj=f.name)
            done.append(f.name)
        (out/'verified.json').write_text(json.dumps(done,indent=2))
        print('PASS',len(done),'reference tables')
if __name__=='__main__':run()
