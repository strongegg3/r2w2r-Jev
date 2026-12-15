"""Render a closed perspective orbit around one immutable 120 Hz water-entry sample."""
import argparse
import hashlib
import importlib.util
import json
from itertools import product
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector


script=Path(__file__).resolve();spec=importlib.util.spec_from_file_location('necklace_cinema',script.with_name('film.py'))
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def sweep():
    # A fixed cylindrical studio backing is outside the full camera orbit.
    # The original frontal reflection card can continue to light the facets.
    bpy.data.objects['Fixed diffused backlight'].hide_render=True
    n=144;a=np.arange(n)*2*np.pi/n
    xy=np.column_stack((1.65*np.cos(a),1.65*np.sin(a)))
    v=np.vstack((np.column_stack((xy,np.full(n,-1.4))),np.column_stack((xy,np.full(n,1.4)))))
    ids=np.arange(n);nxt=np.roll(ids,-1)
    tri=np.vstack((np.column_stack((ids,ids+n,nxt+n)),np.column_stack((ids,nxt+n,nxt))))
    mat=bpy.data.materials.new('Fixed surrounding teal photographic sweep');mat.use_nodes=True
    tree=mat.node_tree;tree.nodes.clear();nodes=tree.nodes
    tex=nodes.new('ShaderNodeTexCoord');dot=nodes.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT'
    dot.inputs[1].default_value=(.53,-.25,.11);tree.links.new(tex.outputs['Generated'],dot.inputs[0])
    bias=nodes.new('ShaderNodeMath');bias.operation='ADD';bias.inputs[1].default_value=.20;tree.links.new(dot.outputs['Value'],bias.inputs[0])
    ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.interpolation='B_SPLINE'
    for j,(u,clr) in enumerate([(0.,(.018,.055,.070)),(.32,(.035,.10,.125)),(.60,(.080,.23,.28)),(.84,(.17,.36,.40)),(1.,(.29,.49,.50))]):
        s=ramp.color_ramp.elements[j] if j<2 else ramp.color_ramp.elements.new(u);s.position=u;s.color=(*clr,1.)
    tree.links.new(bias.outputs[0],ramp.inputs['Fac']);em=nodes.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.80
    tree.links.new(ramp.outputs['Color'],em.inputs['Color']);out=nodes.new('ShaderNodeOutputMaterial');tree.links.new(em.outputs[0],out.inputs[0])
    obj=bpy.data.objects.new('Surrounding studio outside the camera path',f.base.polygon_mesh('360 studio sweep',v,tri,[mat]))
    bpy.context.collection.objects.link(obj);obj.visible_shadow=False;obj.visible_diffuse=False
    # Replace the jewelry turntable's high-dynamic-range window with a broad,
    # fixed studio dome. The original concentrated window clips on a grazing
    # water surface as the camera moves around its opposite side.
    world=bpy.context.scene.world.node_tree;back=world.nodes.get('Background')
    for link in list(back.inputs['Color'].links):world.links.remove(link)
    tex=world.nodes.new('ShaderNodeTexCoord');dot=world.nodes.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT'
    dot.inputs[1].default_value=(.45,-.24,.22);world.links.new(tex.outputs['Generated'],dot.inputs[0]);bias=world.nodes.new('ShaderNodeMath');bias.operation='ADD';bias.inputs[1].default_value=.50;world.links.new(dot.outputs['Value'],bias.inputs[0]);r=world.nodes.new('ShaderNodeValToRGB');r.color_ramp.interpolation='B_SPLINE'
    for j,(u,c) in enumerate([(0.,(.06,.11,.14)),(.34,(.11,.19,.23)),(.62,(.36,.47,.48)),(.86,(.57,.66,.63)),(1.,(.74,.76,.69))]):
        s=r.color_ramp.elements[j] if j<2 else r.color_ramp.elements.new(u);s.position=u;s.color=(*c,1.)
    world.links.new(bias.outputs[0],r.inputs[0]);world.links.new(r.outputs[0],back.inputs['Color']);back.inputs['Strength'].default_value=.70


def curves(angles,pivot,look,points,width,height):
    positions=[];needed=[];rows=[];aspect=width/height
    for phase in angles:
        az=math.radians(7.+phase);s=math.sin(math.radians(phase));el=math.radians(2.8+16.*s-4.*s*s)
        d=np.array([math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)])
        eye=pivot+.79*d;fwd=look-eye;distance=np.linalg.norm(fwd);fwd/=distance
        right=np.cross(fwd,[0.,0.,1.]);right/=np.linalg.norm(right);up=np.cross(right,fwd)
        rays=points-eye;depth=rays@fwd
        nx=(rays@right)/depth;ny=(rays@up)/depth
        offset=distance*.80*(right*(nx.min()+nx.max())/2+up*(ny.min()+ny.max())/2)
        target=look+offset*min(1.,.016/max(1e-8,np.linalg.norm(offset)))
        fwd=target-eye;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0.,0.,1.]);right/=np.linalg.norm(right);up=np.cross(right,fwd)
        depth=rays@fwd;nx=(rays@right)/depth;ny=(rays@up)/depth
        needed.append(1.07*max(np.abs(nx).max(),aspect*np.abs(ny).max()))
        positions.append(eye)
        rows.append(dict(phase_deg=float(phase),world_azimuth_deg=float(7.+phase),orbit_elevation_deg=math.degrees(el),
                         lens_pitch_down_deg=math.degrees(math.asin(float(-fwd[2]))),camera_world_xyz_m=eye.tolist(),aim_xyz_m=target.tolist()))
    # One focal length for the entire turn. A small droplet is never used to drive a digital zoom.
    return positions,rows,float(18./max(needed))


def softened_circle(n):
    # A short cosine velocity ramp at either end keeps the central turn even.
    u=np.linspace(0.,1.,n);span=.11;initial=.32
    edge=lambda x:.5*(1.+initial)*x-(1.-initial)*span*np.sin(np.pi*x/span)/(2.*np.pi)
    total=1.-span*(1.-initial)
    s=np.where(u<span,edge(u),np.where(u<=1.-span,edge(span)+u-span,total-edge(1.-u)))
    return 360.*s/total


def main():
    ap=argparse.ArgumentParser()
    for k in ('motion','water','bubbles','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--source',type=int,choices=(31,37),default=37);ap.add_argument('--quarters',action='store_true')
    ap.add_argument('--save-scene',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--samples',type=int,default=48)
    ap.add_argument('--width',type=int,default=1080);ap.add_argument('--height',type=int,default=1350)
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True);k=a.source
    with np.load(a.motion) as p:motion={n:p[n] for n in ('time_s','xyz_m','quat_xyzw','water_z_m','floor_z_m','tank_half_xy_m','names')}
    with np.load(a.bubbles) as p:gas={n:p[n] for n in p.files}
    surface=a.water/f'frame_{k:04d}.npz'
    with np.load(surface) as mesh:
        v,t,group=mesh['xyz_m'],mesh['tri'],mesh['material_group'];assert abs(mesh['time_s']-motion['time_s'][k])<1e-7
    assert np.array_equal(gas['time_s'],motion['time_s'])
    scene=bpy.context.scene;mats,gas_mat=f.optical_stage(scene,motion,True,a.samples,a.cpu,a.width,a.height)
    scene.cycles.seed=417;scene.cycles.use_animated_seed=False;sweep()
    for ob in scene.objects:
        if ob.type=='LIGHT':ob.hide_render=True
    for name,position,target,w,h,power,color in (
            ('Broad upper silk',(.06,-.51,.31),(-.038,-.11,-.04),.59,.45,.87,(.95,.98,1.)),
            ('Exterior right underwater silk',(.32,.010,-.078),(-.041,-.036,-.155),.24,.064,.40,(.86,.97,1.)),
            ('Exterior left underwater silk',(-.32,-.14,-.078),(-.041,-.036,-.155),.24,.064,.40,(1.,.96,.90))):
        lamp=f.base.panel_light(name,position,target,w,h,power,color);lamp.data.shape='ELLIPSE'
        if 'underwater' in name:lamp.data.spread=math.radians(18.)
    for side,pos,power in (('left',(-.32,-.19,.085),.006),('right',(.32,-.065,.095),.006),('rear',(-.015,.35,.07),.008)):
        rim=f.base.panel_light('Exterior eggcrated crest silk '+side,pos,(-.034,-.124,-.00646),.075,.036,power,(.95,.97,1.))
        rim.data.shape='ELLIPSE';rim.data.spread=math.radians(9.)
    for ob in scene.objects:
        if ob.animation_data:ob.animation_data_clear()
    water=f.base.water_object('Water and connected gas frozen at a measured native sample')
    group=f.matched_corner_interfaces(v,t,group,motion);v,group=f.base.optical_boundaries(v,t,group)
    v,t,group=f.curved_interface(v,t,group);f.base.replace_mesh(water,v,t,mats,group)
    shell=f.base.water_object('Oriented bubbles frozen at the same native sample');lo,hi=gas['offsets'][k:k+2]
    sv,st=f.sphere_template();axes=gas['axes_m'][lo:hi];dirs=gas['axis_dir_xyz'][lo:hi];centers=gas['xyz_m'][lo:hi]
    pts=f.rotated_shells(sv,axes,dirs)+centers[:,None,:];faces=(np.arange(hi-lo)[:,None,None]*len(sv)+st).reshape(-1,3)
    f.base.replace_mesh(shell,pts.reshape(-1,3),faces,[gas_mat])
    bodies=[bpy.data.objects[str(n)] for n in motion['names']]
    f.base.position_jewellery(bodies,motion['xyz_m'][k],motion['quat_xyzw'][k]);bpy.context.view_layer.update()
    before=np.array([np.array(obj.matrix_world) for obj in bodies]);waterline=float(motion['water_z_m'])
    pivot=np.array([-.034,-.124,-.00646]) if k==37 else np.array([-.038,-.129,waterline+.006]);pendant=motion['xyz_m'][k,0]
    look=.51*pivot+.49*pendant
    geo=script.parents[2]/'v2/physics/material_geometry.npz'
    with np.load(geo) as p:
        cc,gen=f.boxes(motion,p)
        box=cc[k,0]+np.reshape([gen[k,0]@np.array(s) for s in product([-1.,1.],repeat=3)],(-1,3))
    crest=v[(np.linalg.norm(v[:,:2]-pivot[:2],axis=1)<.024)&(v[:,2]>waterline-.001)]
    bound=np.vstack((box,crest,centers))
    angles=softened_circle(48)
    positions,records,lens=curves(angles,pivot,look,bound,a.width,a.height)
    if a.quarters:angles=np.array([0.,90.,180.,270.]);positions,records,_=curves(angles,pivot,look,bound,a.width,a.height)
    else:positions[-1]=positions[0].copy();records[-1]['camera_world_xyz_m']=positions[0].tolist();records[-1]['orbit_elevation_deg']=records[0]['orbit_elevation_deg'];records[-1]['aim_xyz_m']=records[0]['aim_xyz_m']
    cam=scene.camera;cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=lens
    cam.data.clip_start=.003;cam.data.clip_end=6.;cam.rotation_mode='QUATERNION';cam.data.dof.use_dof=False
    scene.frame_start=1;scene.frame_end=len(angles);scene.render.fps=24
    previous=None
    for j,(eye,row) in enumerate(zip(positions,records)):
        cam.location=eye;rotation=(Vector(row['aim_xyz_m'])-cam.location).to_track_quat('-Z','Y')
        if previous is not None and previous.dot(rotation)<0:rotation.negate()
        cam.rotation_quaternion=rotation;previous=rotation.copy()
        cam.keyframe_insert('location',frame=j+1);cam.keyframe_insert('rotation_quaternion',frame=j+1)
        row.update(output_frame=j,source_index=k,source_time_s=float(motion['time_s'][k]),camera_height_relative_to_water_m=float(eye[2]-waterline))
    for j,row in enumerate(records):
        scene.frame_set(j+1);bpy.context.view_layer.update();row['camera_matrix_world']=np.asarray(cam.matrix_world).tolist()
        if not np.array_equal(before,np.array([np.asarray(obj.matrix_world) for obj in bodies])):raise ValueError('A frozen body moved')
    if not a.quarters and not np.allclose(records[0]['camera_matrix_world'],records[-1]['camera_matrix_world'],rtol=0,atol=1e-6):raise ValueError('Orbit did not close')
    doc=dict(native_case=a.motion.parent.name,air_case=a.bubbles.parent.name,source_index=k,time_s=float(motion['time_s'][k]),
             sampled_bubbles=int(hi-lo),frozen_rigid_bodies=len(bodies),fixed_surface_vertices=len(v),fixed_surface_triangles=len(t),
             projection='perspective',lens_mm=lens,orbit_center_xyz_m=pivot.tolist(),nominal_aim_xyz_m=look.tolist(),orbit_radius_m=.79,
             aim_reframe='Optical aim correction limited to 16 mm for the frozen pendant, crest and bubble envelope; fixed focal length.',
             angular_velocity_profile='11% cosine ramps from/to 32% of cruising speed, no endpoint hold',
             width=a.width,height=a.height,fps=24,samples=a.samples,device='CPU' if a.cpu else 'OPTIX',
             motion_sha256=sha(a.motion),gas_sha256=sha(a.bubbles),water_sha256=sha(surface),script_sha256=sha(script),
             film_sha256=sha(script.with_name('film.py')),records=records)
    (a.out/'orbit.json').write_text(json.dumps(doc,indent=2))
    if a.save_scene:
        scene.frame_set(1);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str((a.out/'Frozen_Water_Orbit.blend').resolve()),compress=True,copy=True)
    priority=[] if a.quarters else [0,*[int(np.argmin(abs(angles-k))) for k in (90,180,270)],len(records)-1]
    for j in dict.fromkeys(priority+list(range(len(records)))):
        path=a.out/f'orbit_{j:04d}.png'
        if path.exists():continue
        scene.frame_set(j+1);scene.render.filepath=str(path.with_suffix('.partial.png').resolve())
        bpy.ops.render.render(write_still=True);path.with_suffix('.partial.png').replace(path)


if __name__=='__main__':main()
