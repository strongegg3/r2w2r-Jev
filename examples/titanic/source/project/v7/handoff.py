"""Photograph the Rose to Sharpa transfer, including the two simultaneous supports."""
import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(here))
import character
import handoff_motion as motion
sys.path.insert(0,str(root/'v6/photo'))
import marine_stage
import bridge_robot as robot_take
film=robot_take.film


def normalized(v):
    return np.asarray(v)/np.linalg.norm(v)


def rod(name,p,q,radius,material):
    axis=Vector(q)-Vector(p)
    bpy.ops.mesh.primitive_cylinder_add(vertices=16,radius=radius,depth=axis.length,location=(Vector(p)+Vector(q))*.5)
    o=bpy.context.object;o.name=name;o.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
    o.data.materials.append(material)
    for poly in o.data.polygons:poly.use_smooth=True
    return o


def lamp(name,pos,target,energy,color,size):
    data=bpy.data.lights.new(name,'AREA'); data.energy=energy;data.color=color;data.shape='DISK';data.size=size
    ob=bpy.data.objects.new(name,data);bpy.context.scene.collection.objects.link(ob)
    ob.location=pos;film.aim(ob,target);return data


def scenery(scene,air,robot):
    # Use the physical deck datum, jewel registration and late-shot daylight of the following scene.
    marine_stage.daylight(scene)
    update_water=marine_stage.water(-.0182322)
    sea=bpy.data.objects['Sea | small wind ripples']
    for frame,z in ((1,-11.),(62,-11.),(75,-4.2),(84,0.)):
        sea.location.z=z;sea.keyframe_insert('location',frame=frame)
    update_water(0)
    sea.shape_key_add(name='Basis')
    for f in (25,54,83):
        update_water(f/24)
        key=sea.shape_key_add(name=f'Swell {f:02d}')
        co=np.empty(len(sea.data.vertices)*3,dtype='f4')
        sea.data.vertices.foreach_get('co',co);key.data.foreach_set('co',co)
        for k,w in [(0,0.),(25,float(f==25)),(54,float(f==54)),(83,float(f==83))]:
            key.value=w;key.keyframe_insert('value',frame=k+1)
    update_water(0)
    reg=air['registered_from_native_world'];base=robot['link_world_m'][0,list(robot['link_names']).index('vega_1p_base'),:3,3]
    native=(base-reg[:3,3])@reg[:3,:3]
    before=set(scene.objects)
    marine_stage.deck(min(native[0]+.35,-.095),native[1]+.04,.0810266)
    for o in set(scene.objects)-before:o.matrix_world=Matrix(reg.tolist())@o.matrix_world
    # A reverse-angle deck insert: enamel stanchions, turnbuckles and varnished timber cap.
    enamel,_=marine_stage.principled('Period deck | warm enamel',(.70,.67,.57),.37,.12)
    bronze,_=marine_stage.principled('Period deck | manganese bronze',(.35,.17,.061),.28,.75)
    teak,_=marine_stage.principled('Period deck | oiled teak cap',(.245,.098,.032),.31)
    first_insert=set(scene.objects)
    for x in (-2.8,):
        for y in np.arange(-9,9.1,1.52):
            rod('Deck | turned white stanchion',(x,y,.08),(x,y,1.12),.019,enamel)
            rod('Deck | bronze collar',(x,y,1.04),(x,y,1.092),.027,bronze)
        for z in (.34,.66,1.01):rod('Deck | white rail',(x,-9,z),(x,9,z),.013,enamel)
        rod('Deck | rounded teak cap',(x,-9,1.125),(x,9,1.125),.032,teak)
    # The expansive timber insert ends in front of the sky-side rail. It sits
    # below the original camera's deck, never coplanar with the existing planks.
    marine_stage.box('Deck | forward promenade',(-1.95,-.25,-.005),(2.6,13,.15),teak,.003)
    for k in range(20):
        x=-.67-.132*k
        rod('Deck | dark caulk',(x,-6,.071),(x,6,.071),.0009,bronze)
    for m in (enamel,bronze,teak):
        tree=m.node_tree;surface=tree.nodes.get('Material Output').inputs['Surface']
        shader=surface.links[0].from_socket
        tree.links.remove(surface.links[0]);mix=tree.nodes.new('ShaderNodeMixShader')
        clear=tree.nodes.new('ShaderNodeBsdfTransparent')
        tree.links.new(shader,mix.inputs[1]);tree.links.new(clear.outputs[0],mix.inputs[2]);tree.links.new(mix.outputs[0],surface)
        for f,val in ((0,0.),(62,0.),(73,.35),(81,1.)):
            mix.inputs[0].default_value=val;mix.inputs[0].keyframe_insert('default_value',frame=f+1)
    for ob in set(scene.objects)-first_insert:
        ob.hide_render=False;ob.keyframe_insert('hide_render',frame=1);ob.keyframe_insert('hide_render',frame=81)
        ob.hide_render=True;ob.keyframe_insert('hide_render',frame=82)
    nt=scene.world.node_tree;bg=nt.nodes.get('Background')
    env=bg.inputs['Color'].links[0].from_socket
    nt.links.remove(bg.inputs['Color'].links[0])
    # The same HDR plate supplies reflected sky. Warm sunset light yields to
    # the existing daylight look as the camera rounds the receiving shoulder.
    tint=nt.nodes.new('ShaderNodeMixRGB');tint.blend_type='MIX'
    tint.inputs[0].default_value=1.
    dusk=nt.nodes.new('ShaderNodeTexEnvironment')
    dusk.image=bpy.data.images.load(str(root.parent/'scenes/Ship/textures/north_atlantic_dusk.hdr'),check_existing=True)
    mapping=nt.nodes.new('ShaderNodeMapping');mapping.inputs['Rotation'].default_value[2]=-1.31
    coord=nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(coord.outputs['Generated'],mapping.inputs['Vector']);nt.links.new(mapping.outputs['Vector'],dusk.inputs['Vector'])
    nt.links.new(env,tint.inputs[1]);nt.links.new(dusk.outputs['Color'],tint.inputs[2]);nt.links.new(tint.outputs[0],bg.inputs['Color'])
    sun=lamp('Sunset | silk from the bow',(-1.2,.35,2.45),(0,0,1.1),138,(1,.44,.19),1.15)
    bounce=lamp('Sunset | cream portrait fill',(1.02,-.55,1.94),(.12,.10,1.30),21,(1,.79,.61),.90)
    rim=lamp('Sky slit | jewel edge',(.05,.32,1.42),(.12,-.13,.80),8,(.75,.89,1),.35)
    day_lights=[(bpy.data.lights[n],level) for n,level in
        (('High overcast sun',.24),('Soft open-sky face',.43),('Warm sea-side rim',.63))]
    day_lights=[(d,d.energy,k) for d,k in day_lights]
    for f,u in ((0,1.),(59,1.),(74,.35),(83,0.)):
        tint.inputs[0].default_value=u;tint.inputs[0].keyframe_insert('default_value',frame=f+1)
        bg.inputs['Strength'].default_value=.5+.27*u;bg.inputs['Strength'].keyframe_insert('default_value',frame=f+1)
        for light,power in ((sun,138),(bounce,21),(rim,8)):
            light.energy=u*power;light.keyframe_insert('energy',frame=f+1)
        for light,power,level in day_lights:
            light.energy=power*(1-u+u*level);light.keyframe_insert('energy',frame=f+1)


def align(old,new):
    return np.asarray(Vector(normalized(old)).rotation_difference(Vector(normalized(new))).to_matrix())


def solve_robot(r,physics,frame):
    names=list(r['link_names']);j=motion.arm_tick(frame);k=motion.finger_tick(frame)
    if frame>motion.RELEASE:k=int(round(k*(1-motion.ease(frame,motion.RELEASE,75))))
    poses=r['link_world_m'][j].astype(float).copy()
    hand=names.index('right_hand_C_MC')
    transform=poses[hand]@np.linalg.inv(r['link_world_m'][k,hand])
    for n,name in enumerate(names):
        if str(name).startswith('right_'):poses[n]=transform@r['link_world_m'][k,n]
    pads=r['pad_points_xyz_m'][k]@transform[:3,:3].T+transform[:3,3]
    # Native open-hand offsets approach the native rigid-body target, then a
    # two-bone correction leaves the wrist rigidly lined up with the chain link.
    target=physics['robot_pin'][frame]
    delta=(target-pads.mean(0))*motion.ease(frame,motion.TOUCH-12,motion.TOUCH)
    shoulder=poses[names.index('R_arm_l2'),:3,3].copy()
    elbow=poses[names.index('R_arm_l4'),:3,3].copy()
    wrist=poses[names.index('R_arm_l8'),:3,3].copy()
    a,b=np.linalg.norm(elbow-shoulder),np.linalg.norm(wrist-elbow)
    end=wrist+delta;v=end-shoulder;d=np.linalg.norm(v);v=v/d
    direction=elbow-shoulder;pole=normalized(direction-v*np.dot(direction,v))
    side=(a*a-b*b+d*d)/(2*d);new_elbow=shoulder+v*side+pole*np.sqrt(max(1e-12,a*a-side*side))
    ru=align(elbow-shoulder,new_elbow-shoulder);rf=align(wrist-elbow,end-new_elbow)
    for name in ('R_arm_l2','R_arm_l3'):
        mat=poses[names.index(name)];mat[:3,3]=shoulder+ru@(mat[:3,3]-shoulder);mat[:3,:3]=ru@mat[:3,:3]
    for name in ('R_arm_l4','R_arm_l5','vega_1p_R_arm_l6','R_arm_l7'):
        mat=poses[names.index(name)];mat[:3,3]=new_elbow+rf@(mat[:3,3]-elbow);mat[:3,:3]=rf@mat[:3,:3]
    for n,name in enumerate(names):
        if name in ('R_arm_l8','R_ee') or str(name).startswith('right_'):poses[n,:3,3]+=delta
    return poses,pads+delta


def shoot(cam,scene,frame,stone,pin,hero):
    wide=scene.render.resolution_x>scene.render.resolution_y
    if frame<25:
        u=motion.ease(frame,0,25)
        aim=np.array([.11,-.08,1.22])+.015*u*np.array([0.,-.8,-.6])
        az=math.radians(-149.+7.*u);axis=normalized([math.cos(az),math.sin(az),.078]);lens=49.+2*u
        field=(2.12-.075*u) if wide else (1.53-.04*u)
        eye=aim+axis*field*lens/36.
    else:
        u=motion.ease(frame,25,59);final=motion.ease(frame,61,83)
        near=np.asarray(stone)*.56+np.asarray(pin)*.44+[0,0,.005]
        lens=(62. if wide else 61.)+3.*u
        field=(.692-.070*u) if wide else (.397-.024*u)
        aim=near*(1-final)+np.asarray(hero['aim_xyz_m'])*final
        last_vec=np.array(hero['eye_xyz_m'])-np.array(hero['aim_xyz_m'])
        end_az=math.atan2(last_vec[1],last_vec[0]);end_elev=math.asin(last_vec[2]/np.linalg.norm(last_vec))
        close_az=math.radians(210.+8.*u);az=close_az*(1-final)+end_az*final
        elev=math.radians(5.)*(1-final)+end_elev*final
        axis=np.array([math.cos(az)*math.cos(elev),math.sin(az)*math.cos(elev),math.sin(elev)])
        dist=(field*lens/36.)*(1-final)+np.linalg.norm(last_vec)*(1.55 if wide else 1.)*final
        eye=aim+axis*dist
        lens=lens*(1-final)+hero['lens_mm']*final
    cam.location=eye;film.aim(cam,aim);cam.data.lens=lens
    cam.data.dof.use_dof=True
    # The face in the two-shot and the pendant in the insert receive a modest
    # depth-of-field cut. Deep focus matches the approved robot camera at the end.
    focus=aim if frame<25 else (np.array(stone)*.40+np.array(pin)*.60)
    cam.data.dof.focus_distance=np.linalg.norm(eye-focus)
    cam.data.dof.aperture_fstop=11. if frame<25 else 10.+70*motion.ease(frame,60,83)
    for k in ('location','rotation_euler'):cam.keyframe_insert(k,frame=frame+1)
    for k in ('lens','dof.focus_distance','dof.aperture_fstop'):cam.data.keyframe_insert(k,frame=frame+1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--width',type=int,default=1152);p.add_argument('--height',type=int,default=648)
    p.add_argument('--samples',type=int,default=36);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames');p.add_argument('--save-blend',type=Path);p.add_argument('--cpu',action='store_true')
    p.add_argument('--robot-visual',type=Path)
    p.add_argument('--motion',type=Path,default=here/'physics-96/handoff.npz')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True)
    air=np.load(root/'v6/physics/palm-inward-hero/air-motion.npz')
    robot=np.load(root/'v6/physics/palm-inward-hero/sharpa_robot_integrated.npz')
    with np.load(a.motion) as archive:phy=dict(archive)
    original=json.loads((root/'v6/photo/palm-inward-final/camera.json').read_text())
    scene=bpy.context.scene;named=[bpy.data.objects[str(n)] for n in phy['names']]
    keep=set(named)
    for o in named:keep.update(o.children_recursive)
    for o in list(scene.objects):
        if o.animation_data:o.animation_data_clear()
        o.hide_render=o not in keep
    links=robot_take.robot_assets(a.robot_visual)
    joints=[links[str(n)] for n in robot['link_names']]
    rose=character.make_actor('Rose',location=(.27,.225,.081),yaw=-.57)
    film.configure(scene,a);scene.cycles.max_bounces=10;scene.cycles.transmission_bounces=8
    scene.cycles.adaptive_threshold=.025;scene.cycles.seed=317;scene.render.fps=24;scene.frame_start=1;scene.frame_end=motion.COUNT
    scenery(scene,air,robot)
    if (here/'shared_liner.py').exists():
        from shared_liner import stage_foredeck
        stage_foredeck('handoff',scene)
    dat=bpy.data.cameras.new('Match camera | Rose to Dexmate');cam=bpy.data.objects.new(dat.name,dat);scene.collection.objects.link(cam)
    cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.clip_end=1800;cam.data.clip_start=.003
    scene.camera=cam
    records=[]
    for f in range(motion.COUNT):
        scene.frame_set(f+1);u=motion.ease(f,57,81)
        rose.root.location=(.27+1.04*u,.225+.115*u,.081+.009*np.sin(2*np.pi*u));rose.root.rotation_euler.z=-.57-.24*u
        rose.root.keyframe_insert('location',frame=f+1);rose.root.keyframe_insert('rotation_euler',frame=f+1)
        rosepin=phy['human_pin'][f]+motion.withdraw(f)+np.array([.99*u,.09*u,0.])
        import inspect
        grip_options={'tip_down':True} if 'tip_down' in inspect.signature(character.handoff).parameters else {}
        realpin=character.handoff(rose,f+1,rosepin,openness=motion.ease(f,motion.RELEASE,65),head_turn=0,**grip_options)
        # Follow a real mark in space. Gaze passes from the robot toward the
        # grip as it approaches, then returns to the receiving wrist.
        glance=.48+.49*motion.ease(f,2,28)-.45*u
        robot_eye=robot['link_world_m'][motion.arm_tick(f),list(robot['link_names']).index('vega_1p_head_l3'),:3,3]
        look=glance*rosepin+(1-glance)*robot_eye
        face=np.array(rose.root.matrix_world.inverted()@Vector(look))-rose.j['neck']-np.array([0.,-.04,.12])
        rose.head.rotation_euler.z=float(np.clip(np.arctan2(face[0],-face[1]),-.62,.62))
        rose.head.rotation_euler.x=float(np.clip(np.arctan2(-face[2],np.linalg.norm(face[:2])),.21,.56))
        rose.head.keyframe_insert('rotation_euler',frame=f+1)
        blink=.83*motion.ease(f,7,9)*(1-motion.ease(f,9,12))
        for name,weight in (('blink',blink),('lash',blink),('smile',.25+.10*motion.ease(f,2,18))):
            key=rose.expression[name];key.value=weight;key.keyframe_insert(data_path='value',frame=f+1)
        poses,pads=solve_robot(robot,phy,f)
        for ob,m in zip(joints,poses):
            ob.rotation_mode='QUATERNION';ob.matrix_world=Matrix(m.tolist())
            ob.keyframe_insert('location',frame=f+1);ob.keyframe_insert('rotation_quaternion',frame=f+1)
        xyz=phy['xyz_m'][f]
        film.position_jewellery(named,xyz,phy['quat_xyzw'][f])
        for ob in named:
            ob.keyframe_insert('location',frame=f+1);ob.keyframe_insert('rotation_quaternion',frame=f+1)
        shoot(cam,scene,f,xyz[0],xyz[int(phy['robot_link'])],original['records'][0])
        bpy.context.view_layer.update()
        projected=world_to_camera_view(scene,cam,Vector(xyz[0]))
        records.append(dict(frame=f,stone_xyz=xyz[0].tolist(),stone_uv=[projected.x,projected.y],
            sharpa_pad_gap_mm=float(np.linalg.norm(pads[0]-pads[1])*1000),sharpa_mid_to_041_mm=float(np.linalg.norm(pads.mean(0)-xyz[int(phy['robot_link'])])*1000),
            rose_pin_to_047_mm=float(np.linalg.norm(np.asarray(realpin)-xyz[int(phy['rose_link'])])*1000)))
    scene.frame_set(1)
    if a.save_blend:
        a.save_blend.parent.mkdir(exist_ok=True,parents=True)
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(a.save_blend.resolve()),compress=True)
    (a.out/'camera.json').write_text(json.dumps(dict(shots={'two shot':[0,24],'transfer':[25,60],'return to hero':[61,83]},width=a.width,height=a.height,records=records),indent=2))
    sel=map(int,a.frames.split(',')) if a.frames else range(motion.COUNT)
    for f in sel:
        path=a.out/f'frame_{f:04d}.png'
        if path.exists():continue
        scene.frame_set(f+1);bpy.context.view_layer.update();tmp=path.with_suffix('.partial.png')
        scene.render.filepath=str(tmp.resolve());bpy.ops.render.render(write_still=True);tmp.replace(path)
        print('HANDOFF EXPOSURE',f,flush=True)


if __name__=='__main__':
    main()
