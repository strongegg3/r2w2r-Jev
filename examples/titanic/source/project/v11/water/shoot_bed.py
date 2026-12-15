"""Photograph the revised contact take in the approved water-stage lighting."""
import argparse
import json
from pathlib import Path
import sys

import bpy

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v9/water'))
import shoot_take


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',required=True);p.add_argument('--width',type=int,default=1080)
    p.add_argument('--height',type=int,default=1350);p.add_argument('--samples',type=int,default=84)
    p.add_argument('--cpu',action='store_true');p.add_argument('--optics-test',default='final')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    rows=json.loads(a.plan.read_text())['records']
    # The production negative from which this departs last rebuilt the distant
    # refracting surface at 561. Register every render worker to that exposure.
    anchor=(1108+next(v['tick480'] for v in rows if v['frame']==561))/480
    original=shoot_take.expanded_surface
    shoot_take.expanded_surface=lambda mesh,level,clock,wet:original(mesh,level,anchor,wet)
    original_water=shoot_take.exterior.stage.water
    def ocean(level):
        update=original_water(level)
        return lambda clock:update(anchor)
    shoot_take.exterior.stage.water=ocean
    def photographic_samples(scene,*_):
        frame=int(Path(scene.render.filepath).name.split('_')[-1].split('.')[0])
        gain=min(1,max(0,(frame-564)/12))
        scene.cycles.use_animated_seed=False
        scene.cycles.seed=417
        scene.cycles.samples=round(48+gain*(a.samples-48))
        scene.cycles.adaptive_threshold=.033+gain*(.016-.033)
        scene.cycles.adaptive_min_samples=round(8+20*gain)
    bpy.app.handlers.render_pre.append(photographic_samples)
    shoot_take.main(a)


if __name__=='__main__':
    main()
