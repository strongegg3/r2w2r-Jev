"""Schedule independent native-time isosurfaces in CPU workers and verify the requested range."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('tracks');p.add_argument('out');p.add_argument('--first',type=int,default=4)
    p.add_argument('--last',type=int,default=116);p.add_argument('--sub-first',type=int,default=24);p.add_argument('--sub-last',type=int,default=112)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--quiet');a=p.parse_args()
    ticks=sorted(set(range(a.first,a.last+1,4))|set(range(a.sub_first,a.sub_last+1)))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    missing=[t for t in ticks if not (out/'metrics'/f'tick_{t:04d}.json').is_file()]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(j):
        subset=missing[j::a.workers]
        if not subset:return
        cmd=[sys.executable,str(HERE/'water_optics.py'),a.case,a.tracks,a.out,','.join(map(str,subset))]
        if a.quiet:cmd+=['--quiet',a.quiet]
        with (out/f'cpu-{j}.log').open('w') as log:subprocess.run(cmd,check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,range(a.workers)))
    for t in ticks:assert (out/'metrics'/f'tick_{t:04d}.json').is_file()
    print('Published',len(ticks),'distinct source steps',flush=True)

if __name__=='__main__':main()
