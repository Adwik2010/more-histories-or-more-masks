import argparse,hashlib
from pathlib import Path
top=Path(__file__).resolve().parents[1]/'results'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('results',type=Path,nargs='+')
args=p.parse_args()
files=sorted(top.glob('*.csv'))
for path in files:
    h=digest(path)
    for d in args.results:assert digest(d/path.name)==h,(path.name,d)
    print(h,'',path.name)
print('PASS',len(files),'files matched byte for byte in',len(args.results),'replay(s)')
