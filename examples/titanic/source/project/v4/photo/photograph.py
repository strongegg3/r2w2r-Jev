"""Photograph the impact, bubble release and advancing 360-degree shot at their physical sample times."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Quaternion,Vector


here=Path(__file__).resolve();project_root=here.parents[2]
spec=importlib.util.spec_from_file_location('prior_studio',project_root/'v3/photo/orbit_freeze.py')
studio=importlib.util.module_from_spec(spec);spec.loader.exec_module(studio);film=studio.f
WAVE_XY=np.array([-.038,-.127])


def sha(p):
    with Path(p).open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()


def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-15)


def source_pose(motion,tick):
    if int(tick) in motion.get('subposes',{}):return motion['subposes'][int(tick)]
    u=tick/4;lo=int(np.floor(u));hi=int(np.ceil(u));w=u-lo
    if lo==hi:return motion['xyz_m'][lo],motion['quat_xyzw'][lo]
    xyz=(1.-w)*motion['xyz_m'][lo]+w*motion['xyz_m'][hi]
    a=unit(motion['quat_xyzw'][lo]);b=unit(motion['quat_xyzw'][hi]);dot=np.sum(a*b,axis=1)
    b=np.where((dot<0.)[:,None],-b,b);theta=np.arccos(np.clip(abs(dot),0,1));den=np.sin(theta)
    aa=np.divide(np.sin((1.-w)*theta),den,out=np.full_like(den,1.-w),where=den>1e-6)
    bb=np.divide(np.sin(w*theta),den,out=np.full_like(den,w),where=den>1e-6)
    return xyz,unit(aa[:,None]*a+bb[:,None]*b)


def lighting(scene,motion,args):
    mats,air=film.optical_stage(scene,motion,True,args.samples,args.cpu,args.width,args.height)
    studio.sweep()
    # A real studio sweep around the tank: graphite above the meniscus, pale
    # blue below. Both remain fixed in world coordinates as the lens moves.
    tr=bpy.data.materials['Fixed surrounding teal photographic sweep'].node_tree
    em=next(n for n in tr.nodes if n.type=='EMISSION');old=em.inputs['Color'].links[0].from_socket
    pos=tr.nodes.new('ShaderNodeNewGeometry');sep=tr.nodes.new('ShaderNodeSeparateXYZ');tr.links.new(pos.outputs['Position'],sep.inputs[0]);
    remap=tr.nodes.new('ShaderNodeMapRange');wl=float(motion['water_z_m']);remap.inputs['From Min'].default_value=wl-.18;remap.inputs['From Max'].default_value=wl+.11;tr.links.new(sep.outputs['Z'],remap.inputs['Value'])
    colors=tr.nodes.new('ShaderNodeValToRGB');colors.color_ramp.interpolation='B_SPLINE'
    # Vertical fields remain broad on the backing itself (1.65 m from the scene).
    for i,(u,color) in enumerate([(0.,(.36,.56,.57)),(.36,(.68,.82,.78)),(.54,(.34,.55,.57)),(.66,(.055,.13,.15)),(.82,(.019,.042,.052)),(1.,(.040,.081,.089))]):
        stop=colors.color_ramp.elements[i] if i<2 else colors.color_ramp.elements.new(u);stop.position=u;stop.color=(*color,1.)
    tr.links.new(remap.outputs['Result'],colors.inputs[0]);mix=tr.nodes.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.19
    tr.links.new(colors.outputs[0],mix.inputs[1]);tr.links.new(old,mix.inputs[2]);tr.links.new(mix.outputs[0],em.inputs['Color']);em.inputs['Strength'].default_value=.93
    for ob in scene.objects:
        if ob.type=='LIGHT':ob.hide_render=True
    target=(-.038,-.117,wl-.063)
    setup=[('Soft sky',(.045,-.52,wl+.34),(-.04,-.11,wl),.53,.37,1.20,105.),
        ('Underwater left silk',(-.32,-.14,wl-.051),target,.27,.10,.33,23.),('Underwater right silk',(.32,.016,wl-.051),target,.25,.08,.34,23.),
        ('Backlit water lip',(-.026,.348,wl+.055),(-.038,-.126,wl+.006),.075,.034,.020,9.),
        ('Left crest edge',(-.31,-.178,wl+.067),(-.038,-.126,wl+.006),.069,.029,.019,10.),
        ('Right crest edge',(.31,-.065,wl+.059),(-.038,-.126,wl+.006),.071,.030,.017,10.)]
    for name,eye,aim,w,h,power,spread in setup:
        light=film.base.panel_light(name,eye,aim,w,h,power,(.93,.98,1.));light.data.shape='ELLIPSE';light.data.spread=math.radians(spread)
    scene.cycles.seed=417;scene.cycles.use_animated_seed=False;return mats,air


def gas_slice(gas,t):
    j=int(np.argmin(abs(gas['time_s']-t)))
    if abs(gas['time_s'][j]-t)>3.e-6:raise ValueError(f'Missing gas sample at {t}')
    a,b=gas['offsets'][j:j+2];return j,slice(int(a),int(b))


def point_for(k,gas,q,motion,kind):
    water=float(motion['water_z_m']);p,_=source_pose(motion,k);pendant=p[0];pts=gas['xyz_m'][q];r=gas['r_m'][q]
    lip=np.r_[WAVE_XY,water];native=k/4
    if kind=='surface':return lip+np.array([0.,-.001,.0015])
    if len(r):
        # Keep the moving center independent of unresolved single outliers.
        wt=np.minimum(r,np.quantile(r,.82))**2
        cluster=np.average(pts,axis=0,weights=wt)
    else:cluster=pendant+np.array([0.,-.002,.013])
    if kind=='macro':
        mix=np.clip((native-26)/18.,0,1);mix=mix*mix*(3-2*mix)
        return (1-mix)*(.7*pendant+.3*cluster+np.array([0.,0.,.013]))+mix*cluster
    n=np.clip((native-26.)/14.,0,1.);weight=.13+.41*np.sin(np.pi*n)**2
    clipped=np.clip(cluster-lip,[-.030,-.032,-.077],[.030,.060,-.011])
    return lip+weight*clipped+np.array([0.,0.,-.005])


def macro_yaw(gas,items):
    # Select a side that separates real branches along the horizontal screen
    # axis, using resistant radial weights and scores from multiple source times.
    scores={}
    for deg in range(-80,91,10):
        a=np.deg2rad(deg);u=np.array([np.cos(a),np.sin(a)]);steps=[]
        for tick,q in items:
            pts=gas['xyz_m'][q];r=gas['r_m'][q]
            if not 29<=tick/4<=64 or len(r)<5:continue
            x=pts[:,:2]@u;steps.append(float(np.quantile(x,.91)-np.quantile(x,.09)))
        scores[deg]=float(np.median(steps)) if steps else 0.
    winner=max(scores,key=scores.get);return float(winner),scores


def rolling(points):
    weight=np.array([1.,2.,3.,2.,1.]);weight/=weight.sum();a=np.pad(points,((2,2),(0,0)),mode='edge')
    return np.column_stack([np.convolve(a[:,j],weight,mode='valid') for j in range(points.shape[1])])


def interpolate_curve(x,knots,vals):
    j=min(max(np.searchsorted(knots,x,side='right')-1,0),len(knots)-2)
    u=np.clip((x-knots[j])/(knots[j+1]-knots[j]),0,1);u=.5-.5*np.cos(np.pi*u)
    return float((1-u)*vals[j]+u*vals[j+1])


def frame_optical_subjects(rows,motion,gas,slices,kind):
    """Fit the real water lip and the entire refracting gas population at a stable focal length."""
    wl=float(motion['water_z_m']);sets=[];adjust=[]
    for row,q in zip(rows,slices):
        k=row['source_tick480'];centers=list(gas['xyz_m'][q]);radii=list(np.max(gas['axes_m'][q],axis=1))
        if kind=='orbit':
            # The visible impact lip is contained inside this measured neighbourhood.
            for x,y in ((-.016,0),(.016,0),(0,-.015),(0,.015)):
                centers.append([WAVE_XY[0]+x,WAVE_XY[1]+y,wl+.006]);radii.append(.008)
        if (kind=='orbit' and k<=112) or (kind=='macro' and k<=126):
            pendant=source_pose(motion,k)[0][0];centers.append(pendant);radii.append(.020)
        centers=np.asarray(centers);radii=np.asarray(radii);sets.append((centers,radii))
        eye=np.array(row['eye_xyz_m']);aim=np.array(row['aim_xyz_m']);f=unit(aim-eye);right=unit(np.cross(f,[0.,0.,1.]));up=np.cross(right,f)
        depth=(centers-eye)@f;ratios=[]
        for axis in (right,up):
            tangent=(centers-eye)@axis/depth;ratios.append(((tangent-radii/depth).min()+(tangent+radii/depth).max())*.5)
        adjust.append((right*ratios[0]+up*ratios[1])*np.linalg.norm(aim-eye))
    adjustment=rolling(rolling(np.array(adjust)));scopes=[]
    for j,(row,(centers,radii),delta) in enumerate(zip(rows,sets,adjustment)):
        old_eye=np.array(row['eye_xyz_m']);old_aim=np.array(row['aim_xyz_m']);aim=old_aim+delta
        eye=old_eye+delta if kind=='macro' else old_eye
        row['aim_xyz_m']=aim.tolist();row['eye_xyz_m']=eye.tolist();row['height_above_still_water_m']=float(eye[2]-wl)
        f=unit(aim-eye);right=unit(np.cross(f,[0.,0.,1.]));up=np.cross(right,f);d=centers-eye;z=d@f
        scopes.append(1.055*2*max(np.max((abs(d@right)+radii)/z),.8*np.max((abs(d@up)+radii)/z)))
    if kind=='orbit':
        for row in rows:row['lens_mm']=36./max(max(scopes),.073/.53)
    else:
        # A bounded physical lens pull follows the plume past the initial wider
        # release without reducing the per-frame envelope of any real bubble.
        ids=np.arange(len(rows));needed=np.maximum(scopes,.061/.58)
        envelope=np.max(needed[None,:]*np.exp(-.017*abs(ids[:,None]-ids[None,:])),axis=1)
        padded=np.pad(envelope,(3,3),mode='edge');lens_scale=np.maximum(needed,np.convolve(padded,np.array([1,2,3,4,3,2,1])/16.,mode='valid'))
        for row,value in zip(rows,lens_scale):row['lens_mm']=36./value


def plan(motion,gas,ticks,kind,variant):
    wl=float(motion['water_z_m']);pivot=np.r_[WAVE_XY,wl+.001]
    slices=[gas_slice(gas,k/480.)[1] for k in ticks]
    center=rolling(np.asarray([point_for(k,gas,q,motion,kind) for k,q in zip(ticks,slices)]))
    sweep=studio.softened_circle(len(ticks)) if kind=='orbit' else np.zeros(len(ticks))
    yaw,scores=macro_yaw(gas,list(zip(ticks,slices))) if kind=='macro' else (0.,{})
    if kind=='macro' and variant=='side':yaw+=35.
    rows=[]
    for j,(k,aim,az,q) in enumerate(zip(ticks,center,sweep,slices)):
        if kind=='orbit':
            ang=az+(12. if variant=='default' else -16.);elev=interpolate_curve(az,[0,55,110,160,215,255,295,330,360],[.65,1.5,.4,-3.,-10.,-5.,-.30,1.2,.65]);radius=.53;eye_center=pivot;scope=.073
        elif kind=='surface':
            ang,elev=(-6.5,.55) if variant=='default' else (24.,1.8);radius=.60;eye_center=aim;scope=.062
        else:
            ang,elev=yaw,-1.6;radius=.58;eye_center=aim;scope=.067
        phi,theta=np.radians([ang,elev]);normal=np.array([np.sin(phi)*np.cos(theta),-np.cos(phi)*np.cos(theta),np.sin(theta)])
        eye=eye_center+radius*normal
        if kind=='orbit' and j==len(ticks)-1:eye=np.array(rows[0]['eye_xyz_m'])
        rows.append(dict(output_frame=j,source_tick480=int(k),native_float_index=k/4.,source_time_s=k/480.,
                         orbit_phase_deg=float(az),azimuth_deg=float(ang),height_above_still_water_m=float(eye[2]-wl),
                         eye_xyz_m=eye.tolist(),aim_xyz_m=aim.tolist(),lens_mm=36.*radius/scope,gas_count=q.stop-q.start))
    if kind in ('macro','orbit'):frame_optical_subjects(rows,motion,gas,slices,kind)
    return rows,scores


def project(points,eye,aim,lens,w,h):
    forward=unit(aim-eye);right=unit(np.cross(forward,[0,0,1.]));up=np.cross(right,forward)
    d=points-eye;depth=d@forward
    return np.column_stack((w*(.5+lens/36.*(d@right)/depth),h*.5-w*lens/36.*(d@up)/depth))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('motion','water','gas','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--kind',required=True,choices=('surface','macro','orbit'));p.add_argument('--variant',default='default',choices=('default','side'))
    p.add_argument('--lookdev',action='store_true',help='Use nearest available integer 120 Hz samples for preliminary angle checks only')
    p.add_argument('--camera-only',action='store_true',help='Export the lens/aim plan without rendering images')
    p.add_argument('--selected',help='Comma-separated output indices, for camera review')
    p.add_argument('--submotion',type=Path,help='Synchronized native 480 Hz rigid states for the entry window')
    p.add_argument('--reference-camera',type=Path,help='Keep every physical camera parameter identical to an existing optical control')
    p.add_argument('--cpu',action='store_true');p.add_argument('--samples',default=56,type=int);p.add_argument('--width',type=int,default=1080);p.add_argument('--height',type=int,default=1350)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True)
    with np.load(a.motion) as data:motion={k:data[k] for k in ('time_s','names','xyz_m','quat_xyzw','water_z_m','floor_z_m','tank_half_xy_m')}
    with np.load(a.gas) as data:gas={k:data[k] for k in ('time_s','offsets','id','xyz_m','r_m','axes_m','axis_dir_xyz')}
    if a.submotion:
        with np.load(a.submotion) as sub:
            if not np.array_equal(sub['names'].astype(str),motion['names'].astype(str)):raise ValueError('Body identity differs in substep export')
            tt=np.rint(sub['time_s']*480).astype(int);xyz=sub['xyz_m'];quat=sub['quat_xyzw'];m=np.flatnonzero(tt%4==0)
            if len(set(tt.tolist()))!=len(tt) or np.max(abs(sub['time_s']-tt/480.))>2e-6:raise ValueError('Invalid rigid clock')
            native=tt[m]//4;delta=np.linalg.norm(xyz[m]-motion['xyz_m'][native],axis=-1).max()
            dot=np.abs(np.sum(unit(quat[m])*unit(motion['quat_xyzw'][native]),axis=-1)).min()
            if delta>2e-6 or dot<1-2e-6:raise ValueError(f'Rigid replay does not match native samples: {delta}, {dot}')
            motion['subposes']={int(x):(p,q) for x,p,q in zip(tt,xyz,quat)}
    if a.kind=='orbit':ticks=np.arange(104,161)
    elif a.kind=='surface':ticks=np.arange(16,45)*4
    else:ticks=np.arange(23,76)*4
    if a.lookdev and a.kind=='orbit':ticks=np.rint(ticks/4).astype(int)*4
    rows,scores=plan(motion,gas,ticks,a.kind,a.variant);sel=range(len(rows)) if not a.selected else [int(x) for x in a.selected.split(',')]
    if a.reference_camera:
        template=json.loads(a.reference_camera.read_text());assert template['shot']==a.kind and len(template['records'])==len(rows)
        for j,row in enumerate(rows):
            other=template['records'][j]
            for k in ('eye_xyz_m','aim_xyz_m','lens_mm','orbit_phase_deg','azimuth_deg','height_above_still_water_m'):row[k]=other[k]
    is_sub=a.kind=='orbit' and not a.lookdev
    if a.submotion and is_sub and any(int(t) not in motion['subposes'] for t in ticks):raise ValueError('Rigid substeps incomplete')
    if is_sub and len(np.unique(ticks))!=len(ticks):raise ValueError('Orbit physics clock stalled')
    if a.camera_only:
        (a.out/'camera.json').write_text(json.dumps(dict(shot=a.kind,records=rows),indent=2),encoding='utf8')
        return
    scene=bpy.context.scene;mats,air=lighting(scene,motion,a)
    for ob in scene.objects:
        if ob.animation_data:ob.animation_data_clear()
    bodies=[bpy.data.objects[str(n)] for n in motion['names']];water=film.base.water_object('Chronological liquid and open cavity');foam=film.base.water_object('Measured release of sub-grid air')
    camera=scene.camera;camera.rotation_mode='QUATERNION';camera.data.type='PERSP';camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=36.;camera.data.clip_end=6.;camera.data.clip_start=.002;camera.data.dof.use_dof=False
    vertices,faces=film.sphere_template();wl=float(motion['water_z_m'])
    for j in sel:
        row=rows[j];tick=int(ticks[j]);index=tick if is_sub else tick//4;mesh=a.water/f'frame_{index:04d}.npz'
        with np.load(mesh) as d:
            if abs(float(d['time_s'])-tick/480.)>3e-6:raise ValueError(f'Water clock mismatch {mesh}')
            v,t,g=d['xyz_m'],d['tri'],d['material_group']
        region=(np.linalg.norm(v[:,:2]-WAVE_XY,axis=1)<.038)&(v[:,2]<wl+.10)&(v[:,2]>wl-.008)
        crest=v[np.flatnonzero(region)[np.argmax(v[region,2])]] if np.any(region) else np.r_[WAVE_XY,wl]
        g=film.matched_corner_interfaces(v,t,g,motion);v,g=film.base.optical_boundaries(v,t,g);v,t,g=film.curved_interface(v,t,g)
        film.base.replace_mesh(water,v,t,mats,g);gj,q=gas_slice(gas,tick/480.);r=gas['r_m'][q];pts=gas['xyz_m'][q];foam.hide_render=not len(r)
        if len(r):
            shell=film.rotated_shells(vertices,gas['axes_m'][q],gas['axis_dir_xyz'][q])+pts[:,None,:]
            tri=(np.arange(len(r))[:,None,None]*len(vertices)+faces).reshape(-1,3);film.base.replace_mesh(foam,shell.reshape(-1,3),tri,[air])
        pos,quat=source_pose(motion,tick);film.base.position_jewellery(bodies,pos,quat)
        eye=np.asarray(row['eye_xyz_m']);aim=np.asarray(row['aim_xyz_m']);lens=row['lens_mm'];camera.location=eye;camera.rotation_quaternion=(Vector(aim)-camera.location).to_track_quat('-Z','Y');camera.data.lens=lens
        bpy.context.view_layer.update();row['camera_matrix_world']=np.asarray(camera.matrix_world).tolist();row['mesh_sha256']=sha(mesh);row['gas_sample_index']=gj
        uv=project(np.array([crest,[*crest[:2],wl]]),eye,aim,lens,a.width,a.height)
        row.update(crest_world_m=crest.tolist(),crest_height_over_still_mm=float(1000*(crest[2]-wl)),crest_uv_px=uv[0].tolist(),crest_vertical_span_px=float(abs(uv[0,1]-uv[1,1])))
        if len(r):
            uv=project(pts,eye,aim,lens,a.width,a.height);vis=(uv[:,0]>=0)&(uv[:,0]<a.width)&(uv[:,1]>=0)&(uv[:,1]<a.height)
            row.update(visible_gas_centers=int(vis.sum()),visible_gas_volume_fraction=float(np.sum(r[vis]**3)/np.sum(r**3)))
        name=a.out/f'frame_{j:04d}.png';pending=name.with_suffix('.partial.png')
        scene.render.filepath=str(pending.resolve());bpy.ops.render.render(write_still=True);pending.replace(name)
        print('EXPOSED',a.kind,j,'native frame',index,'clock',tick,flush=True)
    doc=dict(shot=a.kind,lookdev=a.lookdev,variant=a.variant,source_motion=str(a.motion.resolve()),source_gas=str(a.gas.resolve()),source_surface=str(a.water.resolve()),
             motion_sha256=sha(a.motion),gas_sha256=sha(a.gas),source_program_sha256=sha(here),dependency_sha256={str(p.relative_to(project_root)):sha(p) for p in (project_root/'v3/photo/orbit_freeze.py',project_root/'v3/photo/film.py',project_root/'v2/photo/film.py')},
             source_water_hz=480 if is_sub else 120,source_gas_sample_hz=int(round(1./np.median(np.diff(gas['time_s'])))),
             rigid_pose_method=('Native 480 Hz rigid substeps, verified against all common 120 Hz samples' if a.submotion else ('Native integer 120 Hz saved poses' if not any(t%4 for t in ticks) else 'Native 120 Hz poses; linear translation and shortest-arc SLERP between saved poses')),
             native_submotion_sha256=sha(a.submotion) if a.submotion else None,reference_camera_sha256=sha(a.reference_camera) if a.reference_camera else None,
             authored_asset_sha256=sha(Path(bpy.data.filepath)),sampler_seed=417,animated_sampler_seed=False,
             width=a.width,height=a.height,device='CPU' if a.cpu else 'OPTIX',samples=a.samples,fps=24,
             indices=[float(k/4) for k in ticks],ticks480=ticks.tolist(),times_s=[float(k/480) for k in ticks],records=rows,exposed=list(sel),macro_yaw_scores_m=scores)
    (a.out/'camera.json').write_text(json.dumps(doc,indent=2),encoding='utf8')


if __name__=='__main__':main()
