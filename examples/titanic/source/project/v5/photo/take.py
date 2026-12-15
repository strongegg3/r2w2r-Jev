"""Expose the selected native water, pendant and necklace through an event-driven camera."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import zipfile

import bpy
import numpy as np
from mathutils import Vector


here=Path(__file__).resolve();root=here.parents[2];sys.path.insert(0,str(here.parent))
import camera as framing
loader=importlib.util.spec_from_file_location('impact_optics',root/'v4/photo/photograph.py')
optics=importlib.util.module_from_spec(loader);loader.loader.exec_module(optics)
film=optics.film


def read(path):
    with np.load(path) as f:return dict(f)


def read_water(path,max_wait):
    deadline=time.monotonic()+max_wait
    while True:
        try:return read(path)
        except (FileNotFoundError,EOFError,zipfile.BadZipFile) as error:
            if time.monotonic()>=deadline:raise TimeoutError(f'Waiting for source water {path}') from error
            time.sleep(.75)


def write_doc(path,data):
    pending=path.with_suffix('.partial.json');pending.write_text(json.dumps(data,indent=2),encoding='utf8');pending.replace(path)


def substeps(motion,sub):
    if not np.array_equal(motion['names'],sub['names']):raise ValueError('Different rigid body identities')
    ticks=np.rint(sub['time_s']*480).astype(int);common=np.flatnonzero((ticks%4==0)&(ticks//4<len(motion['time_s'])))
    old=ticks[common]//4
    d=np.linalg.norm(sub['xyz_m'][common]-motion['xyz_m'][old],axis=-1).max()
    q=abs(np.sum(framing.unit(sub['quat_xyzw'][common])*framing.unit(motion['quat_xyzw'][old]),axis=-1)).min()
    if d>2e-6 or q<1-2e-6:raise ValueError(('Substep rigid motion differs from same-run full motion',d,q))
    return {int(t):(p,v) for t,p,v in zip(ticks,sub['xyz_m'],sub['quat_xyzw'])}


def first_entry(time,xyz,quat,cad,wl):
    xyz=xyz[:,0];q=framing.unit(quat[:,0])
    template=int(cad['template_per_body'][0]);local=np.unique(cad[f'tri_{template}'].reshape(-1,3),axis=0)
    for s,(p,rotation) in enumerate(zip(xyz,q)):
        vector=rotation[:3];twice=2*np.cross(vector,local)
        verts=local+rotation[3]*twice+np.cross(vector,twice)+p
        z=verts[:,2];ll=float(z.min())
        if ll<=wl:
            tip=verts[z<=ll+.0015].mean(0)
            return int(round(time[s]*480)),np.r_[tip[:2],wl]
    raise ValueError('CAD does not reach the measured static waterline')


def near_lights(scene,motion,args,impact):
    mats,air=optics.lighting(scene,motion,args)
    shift=np.r_[impact[:2]-optics.WAVE_XY,0.]
    for light in scene.objects:
        if light.type=='LIGHT' and not light.hide_render:light.location+=Vector(shift)
    # Two gradated outside strips reflect a bright rim and leave the liquid core clear.
    for side in (-1,1):
        aim=impact+[0,0,.014]
        eye=impact+[side*.31,.24,.115]
        light=film.base.panel_light(f'Exterior drop rim {side}',eye,aim,.115,.027,.036,(1.,.977,.94))
        light.data.shape='ELLIPSE';light.data.spread=np.radians(13)
    return mats,air


def orthographic_rows(motion,gas,cad,kind,bed,stable,preceding,last_frame):
    count=len(motion['time_s']);clock=motion['time_s'];kbed=np.searchsorted(clock,bed)
    wl=float(motion['water_z_m']);cc,gen=film.boxes(motion,cad)
    if kind=='descent':
        lo=max(0,int(preceding));end=max(lo+1,kbed-7)
        frames=np.unique(np.rint(np.linspace(lo,end,min(89,end-lo+1))).astype(int));angle=0.;elev=5.
        right,up,toward=framing.axes(angle,elev);directions=np.array([right,up]);objects=cc
        middle=objects@directions.T;radii=np.abs(np.einsum('ij,tbjk->tbik',directions,gen)).sum(3)
        lower=(middle-radii).min(1);upper=(middle+radii).max(1)
        center=.5*(lower+upper);depth=(objects@toward).mean(1)
        aims=framing.smooth(center[:,0,None]*right+center[:,1,None]*up+depth[:,None]*toward,5)
        delta=np.maximum(abs(aims@directions.T-lower),abs(upper-aims@directions.T))
        scopes=np.maximum(.105,2.12*np.max(delta*[1.,.8],axis=1))
        scale=framing.smooth(scopes[:,None],6)[:,0];scale=np.maximum(scale,scopes)
    elif kind=='ending':
        if stable is None or clock[-1]-stable<.98:raise ValueError('No final stable native posture')
        first=max(int(np.searchsorted(clock,stable)),last_frame-190)
        frames=np.unique(np.r_[np.arange(first,last_frame+1,5),last_frame])
        c=cc[first:last_frame+1];extent=gen[first:last_frame+1];jewel=np.median(c[:,0],axis=0)
        chain=np.median(c[:,1:].reshape(-1,3),axis=0);heading=np.degrees(np.arctan2(*(jewel-chain)[[1,0]]))
        angle=float(heading-40.);elev=49.;right,up,toward=framing.axes(angle,elev);dirs=np.array([right,up])
        mid=c@dirs.T;rad=np.abs(np.einsum('ij,tbjk->tbik',dirs,extent)).sum(3)
        lo=(mid-rad).min(axis=(0,1));hi=(mid+rad).max(axis=(0,1))
        width=max(.065,1.40*(hi[0]-lo[0]),1.63*.8*(hi[1]-lo[1]))
        middle=.5*(lo+hi);focus=middle[0]*right+(middle[1]+.035*width)*up+(c@toward).mean()*toward
        aims=np.tile(focus,(count,1));scale=np.full(count,width)
    else:
        if stable is None or clock[-1]-stable<.98:raise ValueError('No final one-second stable native tail')
        lo=max(0,kbed-17)
        tight_until=min(count-1,kbed+24);slow=np.arange(lo,tight_until+1)
        fast=np.arange(tight_until+2,int(np.searchsorted(clock,stable)),2)
        first_tail=max(int(np.searchsorted(clock,stable)),tight_until+1)
        tail=np.arange(first_tail,last_frame+1,5)
        frames=np.unique(np.r_[slow,fast,tail,last_frame]);angle=42.;elev=27.
        right,up,toward=framing.axes(angle,elev);directions=np.array([right,up])
        # At impact contain the pendant. Once the whole chain reaches the bed,
        # frame its entire footprint through the last measured resting pose.
        high=cc[:,:,2]+abs(gen[:,:,2,:]).sum(2)
        landed=np.flatnonzero(np.max(high,axis=1)<float(motion['floor_z_m'])+.025)
        whole=int(landed[0]) if len(landed) else first_tail
        early=cc[lo:whole+1,0];mc=np.concatenate((early,cc[max(lo,whole):last_frame+1].reshape(-1,3)))
        span=np.concatenate((gen[lo:whole+1,0],gen[max(lo,whole):last_frame+1].reshape(-1,3,3)))
        mids=mc@directions.T;r=np.abs(np.einsum('ij,bjk->bik',directions,span)).sum(2)
        lower=(mids-r).min(0);upper=(mids+r).max(0);center=.5*(lower+upper)
        focus=center[0]*right+center[1]*up+(mc@toward).mean()*toward
        width=max(.078,1.13*(upper[0]-lower[0]),1.15*.8*(upper[1]-lower[1]))
        aims=np.tile(focus,(count,1));scale=np.full(count,width)
    rows=[]
    for i,k in enumerate(frames):
        aim=aims[k];eye=aim+.84*toward
        rows.append(dict(output_frame=i,source_tick480=int(k*4),source_time_s=float(k/120),eye_xyz_m=eye.tolist(),
           aim_xyz_m=aim.tolist(),scope_m=float(scale[k]),azimuth_deg=angle,orbit_phase_deg=0.,tracked_liquid_drops=[]))
    scene_track=(scale,aims[:,0],aims[:,1],aims[:,2],np.full(count,np.radians(elev)))
    return rows,scene_track


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('motion','water','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--gas',type=Path);p.add_argument('--water-only-pilot',action='store_true',help='Lighting test from the actual native surface and rig before secondary gas is available')
    p.add_argument('--submotion',type=Path);p.add_argument('--drops',type=Path);p.add_argument('--events',type=Path,
      help='Same-run audited contact points and times, with case and source motion SHA-256');p.add_argument('--case',required=True)
    p.add_argument('--kind',choices=('entry','orbit','descent','bed','ending'),required=True);p.add_argument('--first-bed',type=float)
    p.add_argument('--stable-from',type=float);p.add_argument('--preceding',type=int);p.add_argument('--last-frame',type=int);p.add_argument('--water-hz',type=int,choices=(120,480),required=True)
    p.add_argument('--width',type=int,default=1080);p.add_argument('--height',type=int,default=1350);p.add_argument('--samples',type=int,default=64)
    p.add_argument('--await-water',type=float,default=0.,help='Seconds available for the matching native interface to arrive per exposure')
    p.add_argument('--selected',help='Render these zero-based camera output indices only');p.add_argument('--cpu',action='store_true');p.add_argument('--plan-only',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True);motion=read(a.motion)
    cad=read(root/'v2/physics/material_geometry.npz');near=a.kind in ('entry','orbit');wl=float(motion['water_z_m']);scene=bpy.context.scene
    sub=read(a.submotion) if a.submotion else None
    poses=substeps(motion,sub) if sub else {4*i:(p,q) for i,(p,q) in enumerate(zip(motion['xyz_m'],motion['quat_xyzw']))}
    if a.gas:gas=read(a.gas)
    elif a.water_only_pilot and a.selected and near:
        actual=np.asarray(sorted(poses))/480.;gas=dict(time_s=actual,offsets=np.zeros(len(actual)+1,int))
    else:raise ValueError('A final camera requires the actual matching gas cache')
    measured=sub or motion;cad_touch,cad_tip=first_entry(measured['time_s'],measured['xyz_m'],measured['quat_xyzw'],cad,wl);case=a.case
    touch,impact=cad_touch,cad_tip
    if a.events:
        events=json.loads(a.events.read_text())
        if events['case']!=case or events['motion_sha256']!=optics.sha(a.motion):raise ValueError('Event audit is associated with another native trajectory')
        contact=events['first_water_contact'];touch=int(contact['tick480']);impact=np.r_[np.asarray(contact['world_xyz_m'])[:2],wl]
        if 'first_floor_contact_s' in events:a.first_bed=events['first_floor_contact_s']
        if 'rest_from_s' in events:a.stable_from=events['rest_from_s']
    tracks=[];track_scene=None
    if near:
        doc=json.loads(a.drops.read_text());tracks=framing.select_flights(doc)
        available=sorted(set(poses).intersection(np.rint(gas['time_s']*480).astype(int)))
        if a.water_hz==120:available=[int(t) for t in available if t%4==0]
        ticks=framing.sampling(tracks,available,touch,a.kind)
        rows=framing.compose(tracks,ticks,impact,wl,a.kind,{t:poses[t][0][0] for t in poses},touch)
    else:
        if a.first_bed is None:raise ValueError('The measured first native floor contact is required')
        preceding=a.preceding if a.preceding is not None else max(0,int(touch/4))
        last=a.last_frame if a.last_frame is not None else len(motion['time_s'])-1
        rows,track_scene=orthographic_rows(motion,gas,cad,a.kind,a.first_bed,a.stable_from,preceding,last)
    inputs=dict(motion=a.motion,gas=a.gas,submotion=a.submotion,drops=a.drops,events=a.events)
    doc=dict(case=case,shot=a.kind,water_directory=str(a.water.resolve()),source_water_hz=a.water_hz,water_only_pilot=a.water_only_pilot,inputs={k:dict(path=str(v.resolve()),sha256=optics.sha(v)) for k,v in inputs.items() if v},
        camera_code_sha256=optics.sha(Path(framing.__file__)),render_code_sha256=optics.sha(here),project_asset_sha256=optics.sha(Path(bpy.data.filepath)),
        first_cad_static_waterline_tick480=cad_touch,first_physical_contact_tick480=touch if a.events else None,
        physical_contact_world_xyz_m=contact['world_xyz_m'] if a.events else None,framing_waterline_target_m=impact.tolist(),selected_liquid_track_ids=[t['track_id'] for t in tracks],
        liquid_geometry='closed interfaces reconstructed from native particles; tracked drops are not instantiated separately',width=a.width,height=a.height,samples=a.samples,fps=24,records=rows)
    write_doc(a.out/'camera-plan.json',doc)
    if a.plan_only:return
    sel=list(range(len(rows))) if a.selected is None else sorted(set(map(int,a.selected.split(','))))
    if near:mats,air=near_lights(scene,motion,a,impact)
    else:
        mats,air=film.optical_stage(scene,motion,False,a.samples,a.cpu,a.width,a.height)
        if a.kind in ('bed','ending'):
            panel=bpy.data.objects['Fixed diffused backlight'];panel.visible_camera=False;panel.visible_shadow=False
        else:film.rear_graduations(motion,track_scene)
    for obj in scene.objects:
        if obj.animation_data:obj.animation_data_clear()
    bodies=[bpy.data.objects[str(n)] for n in motion['names']];water=film.base.water_object('Native water including air-water interfaces and detached liquid')
    bubbles=film.base.water_object('Physical subgrid gas');verts,faces=film.sphere_template()
    cam=scene.camera;cam.rotation_mode='XYZ';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.clip_start=.001;cam.data.clip_end=6.;cam.data.dof.use_dof=False
    cam.data.type='PERSP' if near else 'ORTHO'
    for j in sel:
        r=rows[j];tick=r['source_tick480'];idx=tick if a.water_hz==480 else tick//4
        if a.water_hz==120 and tick%4:raise ValueError('Unrepresented fractional water state')
        path=a.water/f'frame_{idx:04d}.npz';mesh=read_water(path,a.await_water)
        if abs(float(mesh['time_s'])-tick/480)>3.e-6:raise ValueError('Fluid clock mismatch')
        v,t,g=mesh['xyz_m'],mesh['tri'],mesh['material_group'];g=film.matched_corner_interfaces(v,t,g,motion)
        v,g=film.base.optical_boundaries(v,t,g)
        if near:v,t,g=film.curved_interface(v,t,g)
        film.base.replace_mesh(water,v,t,mats,g);gj,s=optics.gas_slice(gas,tick/480);r['gas_count']=s.stop-s.start;bubbles.hide_render=not r['gas_count']
        if r['gas_count']:
            pts=film.rotated_shells(verts,gas['axes_m'][s],gas['axis_dir_xyz'][s])+gas['xyz_m'][s,None,:]
            tt=(np.arange(r['gas_count'])[:,None,None]*len(verts)+faces).reshape(-1,3);film.base.replace_mesh(bubbles,pts.reshape(-1,3),tt,[air])
        film.base.position_jewellery(bodies,*poses[tick]);cam.location=r['eye_xyz_m'];film.base.aim(cam,r['aim_xyz_m'])
        if near:cam.data.lens=r['lens_mm']
        else:cam.data.ortho_scale=r['scope_m']
        bpy.context.view_layer.update();r['camera_matrix_world']=np.asarray(cam.matrix_world).tolist();r.update(mesh_sha256=optics.sha(path),gas_sample_index=gj)
        name=a.out/f'frame_{j:04d}.png';tmp=name.with_suffix('.partial.png');scene.render.filepath=str(tmp.resolve());bpy.ops.render.render(write_still=True);tmp.replace(name)
        print('EXPOSED',j,tick,flush=True)
    doc['exposed']=sel;write_doc(a.out/'camera.json',doc)


if __name__=='__main__':main()
