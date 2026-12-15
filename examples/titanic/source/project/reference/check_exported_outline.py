"""Run with background Blender on the shipped USD, without starting a renderer."""
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


source = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
ref = json.loads(Path(__file__).with_name('visual_targets.json').read_text(encoding='utf8'))['archive_reference']
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=str(source))
objects = [o for o in bpy.context.scene.objects if o.type == 'MESH' and any(
    token in (o.name + '/' + o.data.name).lower() for token in ('solitaire','shield_heart','shield heart'))]
if len(objects) != 1:
    raise RuntimeError('Unique solitaire mesh expected; found ' + str([o.name for o in objects]))
v = np.array([tuple(p.co) for p in objects[0].data.vertices])
# The front of the girdle is authored at 0.79 mm toward the camera, with 32 vertices.
p = v[np.isclose(v[:, 1], -.00079, atol=1e-7)][:,[0,2]]
if len(p) != 32:
    raise RuntimeError('Girdle mesh changed; y-levels: '+str(np.unique(v[:,1], return_counts=True)))
p = p[np.argsort(np.arctan2(p[:,1]-p[:,1].mean(),p[:,0]-p[:,0].mean()))]
p = np.concatenate((p,p[:1]))
w,h = p.max(axis=0)-p.min(axis=0)
widths = []
for fraction in ref['relative_heights_from_top']:
    y = p[:,1].max()-fraction*h
    crossings=[]
    for (x0,y0),(x1,y1) in zip(p,p[1:]):
        if min(y0,y1)<=y<max(y0,y1):
            crossings.append(x0+(x1-x0)*(y-y0)/(y1-y0))
    widths.append(round((max(crossings)-min(crossings))/w,3))
report = dict(scope='Front orthographic projection of the shipped USD solitaire girdle vs. the dark-stone mask on a single Disney Archives photograph. Shape was fitted to that same reference.',
              source_asset=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              front_girdle_vertices=len(p)-1,model_width_over_height=round(w/h,3),archive_width_over_height=ref['width_over_height'],
              relative_heights_from_top=ref['relative_heights_from_top'],model_relative_widths=widths,archive_relative_widths=ref['relative_widths'],
              mean_absolute_width_difference=round(float(np.mean(np.abs(np.array(widths)-ref['relative_widths']))),4))
Path(__file__).with_name('outline_check.json').write_text(json.dumps(report,indent=2), encoding='utf8')
print('OUTLINE '+json.dumps(report))
