"""One perspective move from the existing receiving camera to first contact."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H = 1080, 1350


def keyed(frames, values, speeds, t):
    return float(CubicHermiteSpline(frames, values, speeds)(t))


def unit(v):
    return v / np.linalg.norm(v)


def project(xyz, pose, focal):
    local = (xyz - pose[:3, 3]) @ pose[:3, :3]
    return np.column_stack((W/2 - W*focal/36*local[:, 0]/local[:, 2],
                            H/2 + W*focal/36*local[:, 1]/local[:, 2]))


def build():
    air = np.load(ROOT/'v6/physics/palm-inward-hero/air-motion.npz')
    plan = json.loads((ROOT/'v6/photo/entry_bridge_plan.json').read_text())['records'][:73]
    start = np.array(plan[0]['air_camera_matrix_world'])
    start_focal = plan[0]['lens_mm']
    z = start[:3, 2]
    theta, phi = np.degrees([np.arctan2(z[1],z[0]),np.arcsin(z[2])])
    start_px = project(air['xyz_m'][0, :1], start, start_focal)[0]
    start_scope = (start[:3,3] - air['xyz_m'][0,0]) @ z * 36 / start_focal
    records = []
    for f, row in enumerate(plan):
        tick = row['source_tick480']
        pos = air['xyz_m'][tick]
        angle = keyed([0, 23, 52, 72],[theta, 57., 42., 34.],
                      [0, -.51, -.43, -.32], f)
        elev = keyed([0,32,52,72],[phi, 9.5, 10.5, 12.],[0, .03, .08, .06],f)
        # A monotonic dolly keeps the screen direction through the release.
        span = np.exp(keyed([0, 22, 43, 57, 72],np.log([start_scope,.91,.43,.324,.275]),
                            [0,-.028,-.029,-.012,-.008],f))
        # Keep the two finger pads and the held link inside the picture until
        # the native attachment opens. The wet camera's last six keys stay exact.
        span += keyed([0,26,39,50,55,62,66,72],[0,0,.052,.126,.121,.040,0,0],
                      [0,0,.007,.003,-.005,-.013,0,0],f)
        lens = keyed([0,28,52,72],[start_focal,50.,52.,48.],[0,.22,0,-.16],f)
        px = keyed([0,35,54,72],[start_px[0],535,545,560],[0,0,.9,.55],f)
        py = keyed([0,32,52,72],[start_px[1],784,795,850],[0,0,1.4,3.15],f)
        az,el = np.radians([angle,elev])
        back = np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        right = unit(np.cross([0,0,1],back))
        up = np.cross(back,right)
        basis = np.column_stack((right,up,back))
        depth = span*lens/36
        local = np.array([(px-W/2)*span/W,(H/2-py)*span/W,-depth])
        eye = pos[0]-basis@local
        pose = np.eye(4)
        pose[:3,:3],pose[:3,3] = basis,eye
        if f == 0:assert np.max(abs(pose-start)) < 1e-6
        bodies = project(pos,pose,lens)
        records.append(dict(output=f,full_frame=276+f,source_tick480=tick,
                            camera_matrix_world=pose.tolist(),lens_mm=lens,sensor_mm=36.,
                            scope_at_gem_m=span,azimuth_deg=angle,elevation_deg=elev,
                            gem_px=bodies[0].tolist(),bodies_xy_px=bodies.tolist()))
    result=dict(width=W,height=H,fps=24,world='palm-inward-hero registered world, metres, Z up',
                scene='marine_stage.daylight; water at z=-0.018232202157; Cycles AgX',
                records=records)
    (HERE/'camera.json').write_text(json.dumps(result,separators=(',',':')))
    (HERE/'water-entry.json').write_text(json.dumps({**result,'records':records[-6:]},indent=2))
    print('Entry eye',records[-1]['camera_matrix_world'][2][3],'end px',records[-1]['gem_px'])


if __name__=='__main__':
    build()
