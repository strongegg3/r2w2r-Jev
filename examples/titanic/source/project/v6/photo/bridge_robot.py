"""Expose the Vega 1P and its Sharpa Wave hands and the original 85-body necklace above water in Cycles."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

here=Path(__file__).resolve()
root=here.parents[2]
sys.path.insert(0,str(here.parent))
import marine_stage as stage
sys.path.insert(0,str(root/'v2/photo'))
import film


def integers(s): return list(map(int,s.split(',')))
def robot_assets(asset=None):
    if asset is None:
        default = root/'v6/asset/vega_1p_sharpa/sharpa_visual.usdc'
        asset = Path(os.environ.get('R2S2R_ROBOT_VISUAL', default))
    if not asset.is_file():
        raise FileNotFoundError(f"Run v6/asset/prepare_visual.py or set R2S2R_ROBOT_VISUAL: {asset}")
    before=set(bpy.data.objects)
    bpy.ops.wm.usd_import(filepath=str(asset),relative_path=False,import_cameras=False,import_lights=False,
                          support_scene_instancing=False,merge_parent_xform=False,import_subdiv=False,
                          import_proxy=False,import_guide=False,import_render=True,create_collection=False)
    objs=[o for o in bpy.data.objects if o not in before]
    head=next(o for o in objs if o.name=='vega_1p_head_l3')
    body_parent=head.parent
    links={o.name:o for o in objs if o.parent==body_parent}
    if 'right_thumb_fingertip' not in links or 'right_index_fingertip' not in links:raise ValueError('Sharpa Wave fingertip transforms are missing')
    pad,_=stage.principled('Sharpa Wave | graphite elastomer, product appearance',(.057,.068,.077),.67,.015)
    for body_name,body in links.items():
        if body_name.endswith('_elastomer'):
            for o in body.children_recursive:
                if o.type=='MESH':
                    if not o.data.materials:o.data.materials.append(pad)
                    else:
                        for i in range(len(o.data.materials)):o.data.materials[i]=pad
    for obj in objs:
        lineage=[obj];cur=obj
        while cur.parent:
            cur=cur.parent;lineage.append(cur)
        if any('collision' in p.name.lower() or p.name=='joints' for p in lineage):obj.hide_render=True
    return links
def pilot(links,world,b):
    shift=Matrix.Translation(Vector(world));rest={k:shift @ v.matrix_world for k,v in links.items()}
    anchor=np.array(rest['right_index_fingertip'].translation)*.5+np.array(rest['right_thumb_fingertip'].translation)*.5
    p=b['xyz_m'][0].copy();p+=anchor-p[np.argmax(p[:,2])]
    return dict(time_s=np.array([0.,.6,1.,1.25]),link_names=np.array(list(rest)),link_world_m=np.repeat(np.array([[np.asarray(m) for m in rest.values()]]),4,axis=0),
                jewelry_names=b['names'],xyz_m=np.repeat(p[None],4,axis=0),quat_xyzw=np.repeat(b['quat_xyzw'][0:1],4,axis=0))
def smooth(t):t=np.clip(t,0.,1.);return t*t*(3.-2.*t)
def nearest(clock,t):return int(np.abs(clock-t).argmin())
def make_plan(clock,release,junction):
    start=clock[0];cut=max(start+.45,release-.50)
    group=[]
    def emit(start,end,speed,shot):
        count=max(1,round((end-start)*24/speed))
        for t in np.linspace(start,end,count,endpoint=False): group.append(dict(t=float(t),shot=shot))
    emit(start,cut,1.03,'establish')
    emit(cut,release,.70,'release')
    emit(release,junction,.52,'release')
    return group

def release_camera_centres(clock,xyz,held_index,release,join,wrist=None):
    # Ease the camera from the known grasped link toward the falling gem.
    gem=xyz[:,0]
    midpoint=.52*xyz[:,held_index]+.48*gem+[0.,0.,.009]
    if wrist is not None:
        midpoint=.41*wrist+.11*xyz[:,held_index]+.48*gem+[0.,0.,.006]
    phase=smooth((clock-release)/max(join-release,.01))[:,None]
    aim=(1.-phase)*midpoint+phase*(gem+[0.,0.,-.012])
    if len(clock)<10:
        return aim
    # Filter only camera translation at the native sampling rate.
    sigma=.033/float(np.median(np.diff(clock)))
    radius=int(np.ceil(3*sigma))
    weights=np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    weights/=weights.sum()
    padded=np.pad(aim,((radius,radius),(0,0)),mode='edge')
    return np.column_stack([np.convolve(col,weights,mode='valid') for col in padded.T])

def camera_pose(cam,row,release_centre,links,base,release,join,first,cut,registration,wrist_azimuth=None):
    # Keep the lens on its rehearsed side of the pier when the complete take is registered to the water.
    rotation,offset=registration[:3,:3],registration[:3,3]
    def original(points): return (np.asarray(points)-offset)@rotation
    t=row['t'];base=original(base)
    head=original(links['vega_1p_head_l3'].matrix_world.translation)
    finger=original(np.mean([np.array(links[n].matrix_world.translation) for n in ('right_index_fingertip','right_thumb_fingertip')],axis=0))
    if row['shot']=='establish':
        v=smooth((t-first)/max(cut-first,.02))
        centre=base+np.array([.12,-.025,0.])
        centre[:2]+=(finger[:2]-base[:2])*.15
        centre[2]=(.54*head[2]+.46*base[2])+.015
        axis=np.array([.86-.17*v,-.55-.18*v,.135+.015*v]);lens=45.+2*v
        if wrist_azimuth is not None:
            # From the robot's right flank the wrist clears the torso in projection.
            axis=np.array([.54-.12*v,-.84-.06*v,.14])
        width=max(1.26,(head[2]-base[2]+.34)*.84)*(1.01-.065*v)
    else:
        fall=smooth((t-release)/max(.04,join-release))
        centre=original(release_centre)
        # Use a level, fixed heading and a single deliberate tilt after release.
        azimuth=np.deg2rad(-133.8 if wrist_azimuth is None else wrist_azimuth)
        elevation=np.deg2rad(-6.+13.*fall)
        axis=np.array([np.cos(azimuth)*np.cos(elevation),np.sin(azimuth)*np.cos(elevation),np.sin(elevation)])
        lens=57.
        if wrist_azimuth is not None:
            # As the camera descends past the pier, shorten the lens and dolly
            # toward open water to stay in front of the mobile base.
            lens-=31.*smooth((t-release)/max(.04,.52*(join-release)))
        hold_width=.321 if wrist_azimuth is None else .386
        width=hold_width+(.195-hold_width)*fall
    axis/=np.linalg.norm(axis);dist=width*lens/36.
    eye=centre+dist*axis
    eye[2]=max(eye[2],.018)
    eye=rotation@eye+offset;centre=rotation@centre+offset
    cam.location=eye;film.aim(cam,centre);cam.data.lens=lens
    return dict(eye_xyz_m=eye.tolist(),aim_xyz_m=centre.tolist(),scope_m=width,lens_mm=lens)

def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,default=root/'v6/asset/vega_1p_sharpa/sharpa_visual.usdc');p.add_argument('--deck',type=float);p.add_argument('--cache',type=Path);p.add_argument('--release',type=float);p.add_argument('--join',type=float)
    p.add_argument('--width',type=int,default=1080);p.add_argument('--height',type=int,default=1350);p.add_argument('--samples',type=int,default=32);p.add_argument('--frames')
    p.add_argument('--wrist-azimuth',type=float,help='Include the wrist seam in the close shot, at a fixed viewing azimuth in robot coordinates.')
    p.add_argument('--robot',type=Path,default=root/'v6/physics/sharpa_robot.npz');p.add_argument('--pose-study',action='store_true');p.add_argument('--out',type=Path,required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--cpu',action='store_true');p.add_argument('--detail',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True)
    with np.load(root/'v5/physics/trial-b/submotion.npz') as f:b={k:f[k] for k in ['names','xyz_m','quat_xyzw']}
    scene=bpy.context.scene;scene.render.fps=24
    named=[bpy.data.objects[str(n)] for n in b['names']];keep=set(named)
    for o in named:keep.update(o.children_recursive)
    for o in list(scene.objects):
        if o.animation_data:o.animation_data_clear()
        o.hide_render=o not in keep
    links=robot_assets(a.asset)
    if a.pilot:
        data=pilot(links,[-.62,.16,.095],b);release=.91;join=1.25
    else:
        with np.load(a.robot) as f:ro={k:f[k] for k in ('time_s','link_names','link_world_m','pinch_xyz_m','release_tick480','scenario_shift_m') if k in f}
        release=float(ro['release_tick480'])/480
        if a.pose_study:
            data=ro.copy();data['jewelry_names']=b['names']
            drape=b['xyz_m'][0]-b['xyz_m'][0,list(b['names']).index('Link_041')]
            data['xyz_m']=drape[None]+ro['pinch_xyz_m'][:,None]
            data['quat_xyzw']=np.broadcast_to(b['quat_xyzw'][0],(len(data['time_s']),85,4))
            join=2.3
        else:
            with np.load(a.cache) as f:data={k:f[k] for k in f.files}
            count=len(data['time_s'])
            if count>len(ro['time_s']) or not np.allclose(data['time_s'],ro['time_s'][:count],atol=1.e-6):raise ValueError('The hand and necklace do not share a physics clock')
            if int(data['release_tick480'])!=int(ro['release_tick480']):raise ValueError('The hand and necklace do not share the release event')
            data['link_world_m']=ro['link_world_m'][:count].copy()
            data['link_names']=ro['link_names']
            if 'scenario_shift_m' not in ro:
                data['link_world_m'][:,:,:3,3]+=data.get('scenario_shift_m',np.zeros(3))
            join=float(data['b_zero_tick480'])/480
        if a.release is not None:release=a.release
        if a.join is not None:join=a.join
    clock=data['time_s'];world=data['link_world_m']
    joints=[links[str(n)] for n in data['link_names']];order=[list(map(str,b['names'])).index(str(n)) for n in data['jewelry_names']]
    bodies=[named[i] for i in order]
    if len(bodies)!=85 or len(joints)<30:raise ValueError('Incomplete physical input')
    i=list(map(str,data['link_names'])).index('vega_1p_base');base=np.asarray(world[0,i,:3,3],dtype=float)
    film.configure(scene,a);scene.cycles.max_bounces=10;scene.cycles.transmission_bounces=8;scene.cycles.glossy_bounces=5;scene.cycles.adaptive_threshold=.035
    update=stage.water(-.018232202157);stage.daylight(scene)
    for ob,m in zip(joints,world[0]):ob.matrix_world=Matrix(m.tolist())
    bpy.context.view_layer.update()
    # Place the dock at the measured lowest point of the mobile base visual.
    bb=[o for name,body in links.items() if 'wheel_l2' in name for o in body.children_recursive if o.type=='MESH' and not o.hide_render]
    deck_z=a.deck if a.deck is not None else min((ob.matrix_world@Vector(c)).z for ob in bb for c in ob.bound_box)
    registration=data.get('registered_from_native_world',np.eye(4))
    native_base=(base-registration[:3,3])@registration[:3,:3]
    edge=min(native_base[0]+.35,-.095)
    prior_objects=set(scene.objects)
    stage.deck(edge,native_base[1]+.04,deck_z)
    for o in set(scene.objects)-prior_objects:
        o.matrix_world=Matrix(registration.tolist())@o.matrix_world
    if deck_z < -.015:
        raise ValueError(f'Vega wheels are below sea level, incompatible pier: {deck_z}')
    cam_data=bpy.data.cameras.new('Dexmate portrait camera');cam=bpy.data.objects.new(cam_data.name,cam_data)
    scene.collection.objects.link(cam);scene.camera=cam;cam_data.type='PERSP';cam_data.sensor_fit='HORIZONTAL';cam_data.sensor_width=36.;cam_data.clip_start=.004;cam_data.clip_end=1700.;cam_data.dof.use_dof=False
    rows=make_plan(clock,release,join);cut=next(r['t'] for r in rows if r['shot']=='release')
    held_index=list(map(str,data['jewelry_names'])).index('Link_041')
    wrist_index=list(map(str,data['link_names'])).index('right_hand_C_MC')
    wrist=world[:,wrist_index,:3,3] if a.wrist_azimuth is not None else None
    release_centres=release_camera_centres(clock,data['xyz_m'],held_index,release,join,wrist=wrist)
    selected=integers(a.frames) if a.frames else list(range(len(rows)))
    meta=dict(vega_1p_sharpa_usd=str(a.asset),physics_robot=str(a.robot),study_only=bool(a.pose_study or a.pilot),cache=str(a.cache),samples=a.samples,width=a.width,height=a.height,
              physics_release_s=release,physics_join_s=join,release_frame=next(i for i,r in enumerate(rows) if r['t']>=release-1.e-8),
              deck_top_m=deck_z,deck_edge_x=edge,static_water_m=-.018232202157,wrist_azimuth_deg=a.wrist_azimuth,records=rows)
    for j,r in enumerate(rows):
        step=nearest(clock,r['t']);t=clock[step];r.update(frame=j,native_sample=step,native_s=float(t))
        for ob,m in zip(joints,world[step]):ob.matrix_world=Matrix(m.tolist())
        film.position_jewellery(bodies,data['xyz_m'][step],data['quat_xyzw'][step])
        bpy.context.view_layer.update()
        r.update(camera_pose(cam,r,release_centres[step],links,base,release,join,float(clock[0]),cut,registration,a.wrist_azimuth))
        if j not in selected:continue
        final=a.out/f'frame_{j:04d}.png'
        if final.exists():continue
        update(t);bpy.context.view_layer.update()
        tmp=final.with_suffix('.partial.png');scene.render.filepath=str(tmp.resolve());bpy.ops.render.render(write_still=True);tmp.replace(final)
        print('DEXMATE EXPOSURE',j,t,r['shot'],flush=True)
    (a.out/'camera.json').write_text(json.dumps(meta,indent=2))
    if a.detail:print(meta)
if __name__ == '__main__':
    main()
