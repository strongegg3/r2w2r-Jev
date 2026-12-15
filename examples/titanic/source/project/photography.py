"""Render publicity stills and the two film segments using the authored assets and saved PhysX poses."""
import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from build_scene import aim, enable_cycles, softbox


def velvet():
    bpy.ops.mesh.primitive_plane_add(size=1.5,location=(0,.009,0),rotation=(math.pi/2,0,0))
    plane = bpy.context.object
    plane.name = 'Display velvet'
    mat = bpy.data.materials.new('Midnight velvet underlay')
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    p = nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (.0021,.0032,.0065,1)
    p.inputs['Roughness'].default_value = .92
    p.inputs['Specular IOR Level'].default_value = .035
    p.inputs['Sheen Weight'].default_value = .009
    p.inputs['Sheen Roughness'].default_value = .7
    co, noise = nodes.new('ShaderNodeTexCoord'), nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 6500
    noise.inputs['Detail'].default_value = 2.
    links.new(co.outputs['Object'],noise.inputs['Vector'])
    b = nodes.new('ShaderNodeBump')
    b.inputs['Distance'].default_value = .000035
    b.inputs['Strength'].default_value = .20
    links.new(noise.outputs['Fac'],b.inputs['Height'])
    links.new(b.outputs['Normal'],p.inputs['Normal'])
    plane.data.materials.append(mat)


def direct(cam,center,width,az,el,lens):
    az,el = math.radians(az),math.radians(el)
    cam.data.sensor_fit = 'HORIZONTAL'
    d = width*lens/cam.data.sensor_width
    cam.location = Vector(center)+Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))*d
    cam.data.lens = lens
    aim(cam,center)


def hero(t, mode):
    cam = bpy.context.scene.camera
    if mode=='catalog':
        direct(cam,(0,0,.081),.181,3,2,65)
    elif mode=='macro':
        direct(cam,(0,0,.0015),.089,-9,9,82)
    elif t < 2.5:
        a = t/2.5
        direct(cam,(0,0,.0075-.002*a),.110-.014*a,-14+19*a,5+4*a,75)
    elif t < 4.65:
        a = (t-2.5)/2.15
        direct(cam,(0,0,.081),.425-.023*a,-4+8*a,2,62)
    else:
        a = (t-4.65)/2.35
        direct(cam,(0,0,.005),.088+.010*a,13-22*a,8-7*a,80)


def water_volume(cache):
    x, y = cache['surface_x_m'],cache['surface_y_m']
    nx,ny = len(x),len(y)
    xx,yy = np.meshgrid(x,y)
    top = np.column_stack((xx.ravel(),yy.ravel(),cache['surface_z_m'][0].ravel()))
    floor = float(cache['floor_z_m'])
    bpy.data.objects['Midnight seamless'].visible_transmission = True
    softbox('Submerged left silk',(-.105,-.065,-.09),(0,.015,-.10),.034,.15,.34,(.86,.93,1.))
    softbox('Underwater rim',(.10,.055,-.075),(0,.012,-.105),.018,.16,.23,(.68,.87,1.))
    boundary = list(range(nx)) + [j*nx+nx-1 for j in range(1,ny)] + list(range(nx*ny-2,nx*(ny-1)-1,-1)) + [j*nx for j in range(ny-2,0,-1)]
    bottom = top[boundary].copy()
    bottom[:,2] = floor
    verts = np.vstack((top,bottom))
    faces = [(i+j*nx,i+1+j*nx,i+1+(j+1)*nx,i+(j+1)*nx) for j in range(ny-1) for i in range(nx-1)]
    off=len(top)
    for k,a in enumerate(boundary):
        n=(k+1)%len(boundary)
        faces.append((boundary[n],a,off+k,off+n))
    faces.append(tuple(reversed(range(off,len(verts)))))
    m=bpy.data.meshes.new('PhysX surface height samples')
    m.from_pydata(verts,[],faces)
    m.update()
    for p in list(m.polygons)[:(nx-1)*(ny-1)]:
        p.use_smooth=True
    obj=bpy.data.objects.new('Water reconstructed from native particles',m)
    bpy.context.collection.objects.link(obj)
    mat=bpy.data.materials.new('Water at room temperature')
    mat.use_nodes=True
    p=mat.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(.985,.996,1.,1.)
    p.inputs['Transmission Weight'].default_value=1.
    p.inputs['Roughness'].default_value=.018
    p.inputs['IOR'].default_value=1.333
    a=mat.node_tree.nodes.new('ShaderNodeVolumeAbsorption')
    a.inputs['Color'].default_value=(.45,.84,.97,1)
    a.inputs['Density'].default_value=1.8
    mat.node_tree.links.new(a.outputs[0],mat.node_tree.nodes.get('Material Output').inputs['Volume'])
    m.materials.append(mat)
    # Side-on tank photography through an antireflection observation window. Preserve
    # water refraction and absorption, suppress the lamp image on the flat viewing wall.
    port=mat.copy()
    port.name='Observation port transmission'
    ref=port.node_tree.nodes.new('ShaderNodeBsdfRefraction')
    ref.inputs['IOR'].default_value=1.333
    ref.inputs['Roughness'].default_value=0.
    port.node_tree.links.new(ref.outputs[0],port.node_tree.nodes.get('Material Output').inputs['Surface'])
    m.materials.append(port)
    for poly in list(m.polygons)[(nx-1)*(ny-1):]:
        poly.material_index=1
    return m,verts,off


def pose_bodies(objs, cache, idx):
    for j,o in enumerate(objs):
        o.location = cache['xyz_m'][idx,j]
        x,y,z,w = cache['quat_xyzw'][idx,j]
        o.rotation_mode = 'QUATERNION'
        o.rotation_quaternion = Quaternion((w,x,y,z))


def water_camera(scene, cache, idx):
    centers=cache['xyz_m'][idx]
    p=centers[0]
    surface= float(np.asarray(cache['water_z_m']).reshape(-1)[0])
    # Start close to the stone and waterline, then widen to follow the linked settings underwater.
    t=float(cache['time_s'][idx])
    alpha=float(np.clip((t-.135)/.285,0.,1.))
    alpha=alpha*alpha*(3-2*alpha)
    first_z=.66*p[2]+.34*surface+.012
    low,high=min(p[2]-.023,centers[:,2].min()-.004),centers[:,2].max()+.008
    center=(centers[:,0].min()+centers[:,0].max())*.5
    z=(1-alpha)*first_z + alpha*(low+high)/2
    aspect=scene.render.resolution_x/scene.render.resolution_y
    width=(1-alpha)*.133*aspect+alpha*max(.138,(high-low)*1.36*aspect,(centers[:,0].max()-centers[:,0].min())*1.24)
    direct(scene.camera,(float((1-alpha)*p[0]+alpha*center),float(p[1]),float(z)),width,0,3,82)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shot',choices=['macro','catalog','hero','water'],required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int,default=0)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    parser.add_argument('--samples',type=int,default=36)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--motion',default='sim/motion.npz')
    parser.add_argument('--folder',default='frames')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    enable_cycles(scene)
    if args.cpu:
        scene.cycles.device='CPU'
    scene.render.resolution_x,scene.render.resolution_y=args.width,args.height
    scene.cycles.samples=args.samples
    scene.cycles.adaptive_threshold=.022 if args.samples<55 else .009
    scene.render.use_persistent_data=True
    dest=ROOT/args.folder
    dest.mkdir(exist_ok=True,parents=True)
    if args.shot=='water':
        cache=np.load(ROOT/args.motion)
        objs=[bpy.data.objects[str(n)] for n in cache['names']]
        mesh,verts,off=water_volume(cache)
    else:
        velvet()
    for frame in range(args.start,args.end+1):
        scene.frame_set(frame+1)
        if args.shot=='water':
            # Play all physical states in order at 24 fps; cache clock gives the physical capture rate.
            idx=min(frame,len(cache['time_s'])-1)
            pose_bodies(objs,cache,idx)
            verts[:off,2]=cache['surface_z_m'][idx].ravel()
            mesh.vertices.foreach_set('co',np.ascontiguousarray(verts,np.float32).ravel())
            mesh.update()
            water_camera(scene,cache,idx)
        else:
            hero(frame/24.,args.shot)
        bpy.context.view_layer.update()
        scene.render.filepath=str(dest/f'{args.shot}_{frame:04d}.png')
        bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main()
