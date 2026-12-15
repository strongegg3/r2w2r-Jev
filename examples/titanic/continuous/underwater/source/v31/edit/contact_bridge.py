"""Match both underwater sets through a common photographic gate at first contact."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'v29/ending'))
from plan import lens_basis

SIZE = np.array([1080., 1350.])
CENTRE = SIZE / 2


def projection(points, eye, focal, width, perspective):
    p = (points - eye[:3, 3]) @ eye[:3, :3]
    if perspective:
        gain = 30*focal / -p[..., 2:3]
    else:
        gain = SIZE[0]/width
    return CENTRE + p[..., :2]*[1,-1]*gain


def build(wide_dir, macro_dir, studio_file, retime_file, out):
    wide = np.load(wide_dir/'descent-take.npz')
    rows = json.loads((wide_dir/'descent-take.json').read_text())['records']
    s = np.load(studio_file)
    registration = json.loads((macro_dir/'camera.json').read_text())
    rot = Rotation.from_euler('z',-registration['azimuth_deg'],degrees=True)
    m = np.load(ROOT/'v29/bed-physics/bank-a/motion.npz')
    ref = np.load(ROOT/'v3/physics/sealed-center-wet/motion.npz')
    shift = ref['xyz_m'][-1,0].astype(float) - rot.apply(m['xyz_m'][-1,0])
    shift[2] = float(ref['floor_z_m']) - float(m['floor_z_m'])
    reg = np.eye(4)
    reg[:3,:3], reg[:3,3] = rot.as_matrix(), shift
    allframes = s['frames']
    start, end = 535, 562
    frames = np.arange(start, end+1)
    clock = dict((int(f), float(t)) for f,_,t in json.loads(retime_file.read_text())['old_and_new_time_s'])
    native = np.array([clock.get(int(f),wide['tick480'][f-allframes[0]]/480) for f in frames])
    raw_eyes = np.array([row['camera_matrix_world'] for row in rows])
    focal = np.array([row['lens_mm'] for row in rows])
    widepos, widequat = wide['xyz_m'],wide['quat_xyzw']
    wide_depth = -np.einsum('fi,fi->f',widepos[:,0]-raw_eyes[:,:3,3],raw_eyes[:,:3,2])
    wscale = 30*focal/wide_depth
    uv1 = np.array([r['gem_px'] for r in rows])
    axes = np.stack([lens_basis(*angle) for angle in s['angles']])
    suv = np.einsum('fi,fij->fj',s['xyz_m'][:,0]-s['aim'],axes[:,:,:2])*[1,-1]
    sscale = 1080/s['width']
    uv2 = CENTRE + suv*sscale[:,None]
    la, lb = start-allframes[0], end-allframes[0]
    def path(a,b):
        return CubicHermiteSpline([start,end],np.stack([a[la],b[lb]]),
            np.stack([a[la]-a[la-1],b[lb+1]-b[lb]]))(frames)

    target = path(uv1,uv2)
    scale = np.exp(path(np.log(wscale),np.log(sscale)))
    # The macro take uses a horizontal basis whose azimuth is measured from -Y.
    yaw1 = np.degrees(np.arctan2(raw_eyes[:,1,2],raw_eyes[:,0,2]))
    pitch1 = np.degrees(np.arcsin(raw_eyes[:,2,2]))
    angle = path(yaw1, s['angles'][:,0] + registration['azimuth_deg']-90)
    pitch = path(pitch1, s['angles'][:,1])
    roll = path(np.zeros_like(pitch1), s['angles'][:,2])
    eye_to_gem = path(wide_depth,.58/np.cos(np.radians(s['angles'][:,1])))
    # Interpolate inverse distance, the parameter responsible for parallax.
    # At its orthographic limit keep the photographed slab of the water volume
    # fixed, instead of traversing metres of extra water to simulate a long lens.
    inv_depth = path(1/wide_depth,np.zeros_like(wide_depth)).clip(min=0)
    xyz, quat, mxyz, mquat, cameras, mcameras = [], [], [], [], [], []
    persp, lens, widths, clips = [], [], [], []
    spatial = np.load(ROOT/'v2/physics/material_geometry.npz')
    templates = spatial['template_per_body']
    points = []
    for k in np.unique(templates):
        v = spatial[f'tri_{k}'].reshape(-1,3)
        points.append(list(itertools.product(*zip(v.min(0),v.max(0)))))
    mesh_corners = np.array(points)[templates]
    margins, centers, representation_errors = [], [], []
    for i,f in enumerate(frames):
        t = f-allframes[0]
        if f < 547:
            pos, q = widepos[t].astype(float), widequat[t].astype(float)
            sp = rot.apply(pos) + shift
            sq = (rot * Rotation.from_quat(q)).as_quat()
        else:
            sp, sq = s['xyz_m'][t].astype(float), s['quat_xyzw'][t].astype(float)
            pos = rot.inv().apply(sp-shift)
            q = (rot.inv()*Rotation.from_quat(sq)).as_quat()
        b = lens_basis(angle[i]+90,pitch[i],roll[i])
        ispers = inv_depth[i]>1/30
        d = 1/inv_depth[i] if ispers else eye_to_gem[i]
        l = scale[i]*d/30 if ispers else 50.
        w = SIZE[0]/scale[i]
        c = np.eye(4);c[:3,:3]=b
        local = np.r_[(target[i]-CENTRE)*[1,-1]/scale[i], -d]
        c[:3,3]=pos[0]-b@local
        sc = reg@c
        if f==start:
            c=raw_eyes[t].copy();sc=reg@c
        if f==end:
            sc[:3,:3]=axes[t];sc[:3,3]=s['aim'][t]+axes[t,:,2]*(.58/np.cos(np.radians(pitch[i])))
            c=np.linalg.inv(reg)@sc
        # Clipping just upstream of the original physical eye keeps the entering
        # rays local to the tank even when the virtual pinhole is far outside it.
        clip = max(.002,d-eye_to_gem[i]+.002) if ispers else .001
        corners = mesh_corners @ Rotation.from_quat(q).as_matrix().transpose(0,2,1) + pos[:,None,:]
        coords = projection(corners,c,l,w,ispers)
        xy = projection(pos,c,l,w,ispers)
        margin = np.minimum(coords.min((0,1)),SIZE-coords.max((0,1)))
        equiv = projection(sp,sc,l,w,ispers)
        differences=abs(xy-equiv).max()
        xyz.append(pos);quat.append(q);mxyz.append(sp);mquat.append(sq);cameras.append(c);mcameras.append(sc)
        persp.append(ispers);lens.append(l);widths.append(w);clips.append(clip)
        margins.append(margin);centers.append(xy);representation_errors.append(differences)
    if np.min(margins)<35 or max(representation_errors)>0.01:
        raise ValueError((np.min(margins,axis=0),max(representation_errors)))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'bridge.npz',frames=frames,native_seconds=native,xyz_m=xyz,quat_xyzw=quat,
        studio_xyz_m=mxyz,studio_quat_xyzw=mquat,marine_camera=cameras,studio_camera=mcameras,
        perspective=persp,lens_mm=lens,ortho_width_m=widths,clip_start_m=clips,
        shift_x=np.zeros(len(frames)),shift_y=np.zeros(len(frames)),native_to_studio=reg,names=m['names'])
    i = np.searchsorted(frames,546)
    steps = np.linalg.norm(np.diff(centers,axis=0),axis=2)
    audit = dict(start_original_frame=start, end_original_frame=end, min_CAD_gate_margins_px=np.min(margins,axis=0).tolist(),
        native_positions_sha256=hashlib.sha256((ROOT/'v29/bed-physics/bank-a/motion.npz').read_bytes()).hexdigest(),
        two_stage_projection_max_px=max(representation_errors),orthographic_from=int(frames[np.flatnonzero(~np.asarray(persp))[0]]),
        seam_546_547_body_pixels={'median':float(np.median(steps[i])),'max':float(steps[i].max())},
        original_missing_seam={'median_body_px':88.2702,'max_body_px':109.7705},
        seam_546_547_gem_pixels=float(steps[i,0]), corrected_scale_px_m=scale.tolist(),
        max_lens_mm=float(np.max(lens)), max_apparent_eye_distance_m=float(eye_to_gem.max()))
    (out/'bridge.json').write_text(json.dumps(audit,indent=2))
    print(audit)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('wide','macro','studio','retime','out'):p.add_argument(field,type=Path)
    a=p.parse_args()
    build(a.wide,a.macro,a.studio,a.retime,a.out)
