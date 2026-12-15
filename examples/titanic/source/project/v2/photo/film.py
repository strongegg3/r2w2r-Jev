"""Capture the PhysX release through a high-speed macro water-tank observation port.

Open the original jewellery .blend before running this script. Geometry and gas
tracks are read at identical physical timestamps. --height-only is a lighting
preview using the original scalar-surface cache.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def rgb(c):
    return tuple(c) + (1.,)


def query():
    parser = argparse.ArgumentParser()
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--air', type=Path)
    parser.add_argument('--preview-prefix', action='store_true', help='Validate and preview completed prefix of a live reconstruction.')
    parser.add_argument('--height-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1080)
    parser.add_argument('--height', type=int, default=1350)
    parser.add_argument('--samples', type=int, default=40)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--frames', help='Comma-separated source frame indices; otherwise render entire range.')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--macro', action='store_true', help='Follow the local impact and entrained air at fixed macro magnification.')
    parser.add_argument('--save-scene-at', type=int)
    return parser.parse_args(sys.argv[sys.argv.index('--')+1:])


def configure(s, args):
    s.render.engine = 'CYCLES'
    if args.cpu:
        s.cycles.device = 'CPU'
    else:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'OPTIX'
        prefs.refresh_devices()
        devices = [d for d in prefs.devices if d.type == 'OPTIX']
        if not devices:
            raise RuntimeError('No OptiX device found')
        for d in prefs.devices:
            d.use = d.type == 'OPTIX'
        s.cycles.device = 'GPU'
        print('GPU', [d.name for d in devices], flush=True)
    s.cycles.samples = args.samples
    s.cycles.adaptive_threshold = .016
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 18
    s.cycles.transmission_bounces = 14
    s.cycles.glossy_bounces = 10
    s.cycles.transparent_max_bounces = 16
    s.cycles.sample_clamp_indirect = 12
    s.render.use_persistent_data = True
    s.render.film_transparent = False
    s.render.resolution_x, s.render.resolution_y = args.width, args.height
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.view_settings.view_transform = 'AgX'
    s.view_settings.exposure = .05
    s.render.fps = 24


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def panel_light(name, pos, target, width, height, energy, tint):
    d = bpy.data.lights.new(name, 'AREA')
    d.shape, d.size, d.size_y, d.energy = 'RECTANGLE', width, height, energy
    d.color = tint
    lamp = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(lamp)
    lamp.location = pos
    aim(lamp,target)
    return lamp


def lightbox(bg_z):
    """Fixed diffused gradient at the rear of a clear observation tank."""
    old = bpy.data.objects.get('Midnight seamless')
    if old:
        old.hide_render = True
    for o in list(bpy.context.scene.objects):
        if o.type == 'LIGHT':
            o.hide_render = True
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0,.32,bg_z), rotation=(math.pi/2,0,0))
    plane = bpy.context.object
    plane.name = 'Fixed diffused backlight'
    mat = bpy.data.materials.new('Cool aquamarine to opal photographic sweep')
    mat.use_nodes = True
    tr=mat.node_tree
    tr.nodes.clear()
    n=tr.nodes
    out,em,tc=n.new('ShaderNodeOutputMaterial'),n.new('ShaderNodeEmission'),n.new('ShaderNodeTexCoord')
    mul,dist = n.new('ShaderNodeVectorMath'),n.new('ShaderNodeVectorMath')
    mul.operation='MULTIPLY'
    mul.inputs[1].default_value=(2.7,1.80,0)
    tr.links.new(tc.outputs['UV'],mul.inputs[0])
    dist.operation='DISTANCE'
    dist.inputs[1].default_value=(1.445,.946,0)
    tr.links.new(mul.outputs['Vector'],dist.inputs[0])
    ramp=n.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation='B_SPLINE'
    colors=[(0.,(.91,1.06,1.07)),(.16,(.66,.91,.95)),(.37,(.25,.52,.60)),(.68,(.09,.25,.32)),(.99,(.045,.099,.14))]
    for i,(loc,color) in enumerate(colors):
        pt=ramp.color_ramp.elements[i] if i<2 else ramp.color_ramp.elements.new(loc)
        pt.position,pt.color=loc,rgb(color)
    tr.links.new(dist.outputs['Value'],ramp.inputs[0])
    sep=n.new('ShaderNodeSeparateXYZ')
    tr.links.new(tc.outputs['UV'],sep.inputs[0])
    vertical=n.new('ShaderNodeValToRGB')
    vertical.color_ramp.interpolation='B_SPLINE'
    grad=[(.28,(.080,.200,.27)),(.41,(.14,.32,.41)),(.49,(.26,.51,.60)),
          (.555,(.67,.83,.85)),(.64,(1.0,.94,.87)),(.85,(.90,.90,.88))]
    for i,(loc,color) in enumerate(grad):
        pt=vertical.color_ramp.elements[i] if i<2 else vertical.color_ramp.elements.new(loc)
        pt.position,pt.color=loc,rgb(color)
    tr.links.new(sep.outputs['Y'],vertical.inputs[0])
    mix=n.new('ShaderNodeMixRGB')
    mix.blend_type='MULTIPLY'; mix.inputs[0].default_value=1.
    tr.links.new(ramp.outputs['Color'],mix.inputs[1])
    tr.links.new(vertical.outputs['Color'],mix.inputs[2])
    tr.links.new(mix.outputs['Color'],em.inputs['Color'])
    tr.links.new(em.outputs[0],out.inputs['Surface'])
    plane.data.materials.append(mat)
    # Keep the blue gem's pavilion light and give individual chain settings a clean edge.
    panel_light('Left optical silk',(-.135,-.125,-.005),(0,0,-.05),.04,.32,.48,(.90,.96,1.))
    panel_light('Narrow edge strip',(.10,.045,-.025),(0,0,-.05),.013,.25,.39,(.92,.97,1.))
    panel_light('Front grazing key',(.075,-.14,.05),(0,0,-.06),.035,.17,.24,(1.,.91,.78))


def dielectric(name,ior,roughness,port=False):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    tree=m.node_tree
    tree.nodes.clear()
    out=tree.nodes.new('ShaderNodeOutputMaterial')
    # An index-matched observation region transmits rays without extra bending
    # at the numerical side walls. The open air-water interface and immersed gas
    # retain their full dielectric response.
    b=tree.nodes.new('ShaderNodeBsdfTransparent' if port else 'ShaderNodeBsdfGlass')
    if not port:
        b.inputs['IOR'].default_value=ior
        b.inputs['Roughness'].default_value=roughness
    b.inputs['Color'].default_value=(1.,1.,1.,1.)
    tree.links.new(b.outputs[0],out.inputs['Surface'])
    return m


def tank_base(z):
    bpy.ops.mesh.primitive_cube_add(size=1.,location=(0,0,z-.00352))
    plate=bpy.context.object; plate.name='Satin observation tank floor'
    plate.scale=(2.4,2.4,.007)
    m=bpy.data.materials.new('Ground optical acrylic, neutral grey')
    m.use_nodes=True
    tree=m.node_tree
    p=tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(.23,.31,.33,1.)
    p.inputs['Roughness'].default_value=.53
    p.inputs['Specular IOR Level'].default_value=.21
    # Fine satin surface: millimetric hard geometry of cage/stone casts real contact shadows.
    tc=tree.nodes.new('ShaderNodeTexCoord')
    n=tree.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=7500.;n.inputs['Detail'].default_value=2
    tree.links.new(tc.outputs['Generated'],n.inputs['Vector'])
    bump=tree.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.045;bump.inputs['Distance'].default_value=.000012
    tree.links.new(n.outputs['Fac'],bump.inputs['Height']);tree.links.new(bump.outputs['Normal'],p.inputs['Normal'])
    plate.data.materials.append(m)
    panel_light('Soft floor rake',(-.12,-.055,z+.105),(0,0,z),.11,.09,.28,(.85,.95,1.))
    return m


def polygon_mesh(name, verts, tri, materials, group=None):
    mesh=bpy.data.meshes.new(name)
    tri=np.ascontiguousarray(tri,dtype=np.int32)
    verts=np.ascontiguousarray(verts,dtype=np.float32)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set('co',verts.ravel())
    mesh.loops.add(tri.size)
    mesh.loops.foreach_set('vertex_index',tri.ravel())
    mesh.polygons.add(len(tri))
    mesh.polygons.foreach_set('loop_start',np.arange(0,tri.size,3,dtype=np.int32))
    mesh.polygons.foreach_set('use_smooth',np.ones(len(tri),dtype=bool) if group is None else group==0)
    for m in materials:
        mesh.materials.append(m)
    if group is not None:
        mesh.polygons.foreach_set('material_index',np.ascontiguousarray(group,np.int32))
    mesh.update(calc_edges=True)
    return mesh


def replace_mesh(obj, verts, tri, materials, group=None):
    old=obj.data
    obj.data=polygon_mesh(obj.name+' geometry',verts,tri,materials,group)
    if old and old.users==0:
        bpy.data.meshes.remove(old)


def water_object(name):
    obj=bpy.data.objects.new(name,bpy.data.meshes.new(name+' initialization'))
    bpy.context.collection.objects.link(obj)
    return obj


def fallback_surface(cache,idx):
    x,y=cache['surface_x_m'],cache['surface_y_m']
    xx,yy=np.meshgrid(x,y);nx,ny=len(x),len(y)
    top=np.column_stack((xx.ravel(),yy.ravel(),cache['surface_z_m'][idx].ravel()))
    perimeter=np.r_[np.arange(nx),np.arange(2*nx-1,ny*nx,nx),np.arange(nx*ny-2,nx*(ny-1)-1,-1),np.arange((ny-2)*nx,0,-nx)]
    bottom=top[perimeter].copy()
    bottom[:,2]=float(cache['floor_z_m'])
    verts=np.vstack((top,bottom,[0.,0.,float(cache['floor_z_m'])]))
    ay,ax=np.mgrid[:ny-1,:nx-1];a=(ay*nx+ax).reshape(-1)
    faces=np.vstack((np.stack((a,a+1,a+1+nx),axis=1),np.stack((a,a+1+nx,a+nx),axis=1)))
    end=np.arange(len(perimeter))+len(top); nxt=np.roll(perimeter,-1);endn=np.roll(end,-1)
    sides=np.vstack((np.stack((nxt,perimeter,end),axis=1),np.stack((nxt,end,endn),axis=1),
                     np.stack((endn,end,np.full_like(end,len(verts)-1)),axis=1)))
    return verts,np.vstack((faces,sides)),np.r_[np.zeros(len(faces),np.uint8),np.ones(len(sides),np.uint8)]


def optical_boundaries(vertices,tri,group):
    """An observation window and its base are manufactured flat solid boundaries.

    Marching cubes on the tank margin otherwise fabricates tiny prisms from
    particle density fluctuations on a perfectly planar port. Only those
    external wall faces are planarized; all interface and entrainment surfaces
    within the tank retain their solved coordinates.
    """
    v=vertices.copy()
    points=v[tri]
    normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    normal/=np.maximum(1e-18,np.linalg.norm(normal,axis=1))[:,None]
    center=points.mean(axis=1)
    g=group.copy()
    is_floor=(normal[:,2]<-.96)&(center[:,2]<v[:,2].min()+.00035)
    g[is_floor]=2
    for axis in (0,1):
        for sign in (-1,1):
            extreme=np.min(v[:,axis]) if sign<0 else np.max(v[:,axis])
            on_plane=(np.abs(center[:,axis]-extreme)<.003)&(normal[:,axis]*sign>.73)&~is_floor
            if np.any(on_plane):
                ids=np.unique(tri[on_plane].ravel())
                v[ids,axis]=np.median(v[ids,axis])
                g[on_plane]=1
    return v,g


def sphere_template():
    # The polar caps have one vertex each, which keeps optical normals well-defined.
    k,n=7,14
    v=[(0,0,1)]
    for j in range(1,k):
        for i in range(n):
            th,ph=np.pi*j/k,2*np.pi*i/n
            v.append((np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)))
    v.append((0.,0.,-1.))
    f=[]
    for i in range(n):
        j=(i+1)%n
        f.append((0,1+i,1+j))
        for row in range(k-2):
            a=1+row*n
            f.extend(((a+i,a+n+i,a+n+j),(a+i,a+n+j,a+j)))
        a=1+(k-2)*n
        f.append((len(v)-1,a+j,a+i))
    return np.array(v,np.float32),np.array(f,np.int32)


def position_jewellery(objects,p,q):
    for obj,center,rot in zip(objects,p,q):
        obj.location=center
        obj.rotation_mode='QUATERNION'
        obj.rotation_quaternion=Quaternion((rot[3],rot[0],rot[1],rot[2]))


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def camera_track(scene,cache,macro=False):
    times=cache['time_s']; centers=cache['xyz_m']
    surface=float(cache['water_z_m'])
    zpend=centers[:,0,2]
    hit=np.flatnonzero(zpend-.017<=surface)
    contact=times[hit[0]] if len(hit) else times[len(times)//4]
    ratio=scene.render.resolution_x/scene.render.resolution_y
    # Orthographic optical bench: the waterline stays physically measurable in frame.
    # Give the entry a macro view, ease smoothly into a view containing the complete chain.
    alpha=smooth((times-contact-.035)/.27)
    above=np.maximum(0.,zpend-surface)
    first_width=np.maximum(.102,(above+.092)*ratio)
    first_z=np.maximum(surface+.006,(zpend+surface)*.5+.015)
    under=np.clip(surface-zpend,0.,.06)
    first_z=first_z-under*.40
    xlo=np.minimum(centers[:,:,0].min(axis=1)-.003,centers[:,0,0]-.020)
    xhi=np.maximum(centers[:,:,0].max(axis=1)+.003,centers[:,0,0]+.020)
    floor=float(cache['floor_z_m'])
    touch=np.flatnonzero(zpend-floor<.038)
    contact_floor=times[touch[0]] if len(touch) else times[-1]+1.
    elev=np.radians(.17+31*smooth((times-contact_floor+.30)/.46))
    ylo=centers[:,:,1].min(axis=1); yhi=centers[:,:,1].max(axis=1)
    cy=(ylo+yhi)*.5
    # Project complete bodies onto the film vertical axis as the camera looks down.
    projected=centers[:,:,2]*np.cos(elev[:,None])+(centers[:,:,1]-cy[:,None])*np.sin(elev[:,None])
    zlo=np.minimum(projected.min(axis=1)-.004,projected[:,0]-.024)
    zhi=np.maximum(projected.max(axis=1)+.006,projected[:,0]+.024)
    wide=np.maximum.reduce((np.full_like(zlo,.116),(xhi-xlo+.016)*1.13,(zhi-zlo+.023)*ratio*1.15))
    fov=(1-alpha)*first_width+alpha*wide
    xx=(1-alpha)*centers[:,0,0]+alpha*(xlo+xhi)*.5
    zz=(1-alpha)*first_z+alpha*(zlo+zhi)*.5/np.cos(elev)
    if macro:
        fov=np.full_like(zpend,.084)
        xx=centers[:,0,0].copy()
        cy=centers[:,0,1].copy()
        elev[:]=math.radians(.22)
        # The entrainment sheet is above the falling pendant; keep that side of the frame open.
        zz=zpend+.018
    # Smooth only the real camera track, never the fluid or solid coordinates.
    for series in (fov,xx,cy,zz,elev):
        size=4
        w=np.array([1,2,3,4,5,4,3,2,1],dtype=float)
        series[:]=np.convolve(np.pad(series,size,mode='edge'),w/w.sum(),mode='valid')
    return fov,xx,cy,zz,elev


def set_camera(scene,track,i):
    fov,x,y,z,elev=(float(a[i]) for a in track)
    cam=scene.camera
    cam.data.type='ORTHO'
    # Blender auto sensor fits the longest axis. The scene is portrait.
    cam.data.sensor_fit='HORIZONTAL'
    cam.data.ortho_scale=fov
    cam.data.clip_start,cam.data.clip_end=.001,4.
    cam.location=(x,y-.58,z+.58*math.tan(elev))
    aim(cam,(x,y,z))


def main():
    args=query()
    check=not args.height_only
    if check and not args.air: raise ValueError('Volumetric reconstruction directory is required')
    args.out.mkdir(parents=True,exist_ok=True)
    cache=np.load(args.motion,allow_pickle=False)
    scene=bpy.context.scene
    configure(scene,args)
    lightbox(float(cache['water_z_m'])-.055)
    tank_base(float(cache['floor_z_m']))
    # Only the solid plate shades the bottom. The liquid's coincident numerical
    # cap transmits to it to avoid a second shaded surface at the same depth.
    bottom_interface=bpy.data.materials.new('Contact with solid tank floor')
    bottom_interface.use_nodes=True
    tr=bottom_interface.node_tree
    bs=tr.nodes.new('ShaderNodeBsdfTransparent')
    tr.links.new(bs.outputs[0],tr.nodes.get('Material Output').inputs['Surface'])
    materials=[dielectric('Liquid interface at 20 C',1.333,.008),dielectric('Transmission through observation port',1.333,0.,True),bottom_interface]
    gas=dielectric('Air bounded by liquid water',1.0003/1.333,.004)
    water=water_object('Reconstructed water')
    bubbles=water_object('Entrained air in water')
    bubbles.hide_render=True
    sv,st=sphere_template()
    objects=[bpy.data.objects[str(n)] for n in cache['names']]
    bubble_name='bubbles_preview.npz' if args.preview_prefix else 'bubbles.npz'
    bubble_data=np.load(args.air/bubble_name,allow_pickle=False) if check else None
    if check:
        target_times=cache['time_s'][:len(bubble_data['time_s'])] if args.preview_prefix else cache['time_s']
        if target_times.shape!=bubble_data['time_s'].shape or not np.allclose(target_times,bubble_data['time_s'],atol=1e-5,rtol=0):
            raise RuntimeError('Bubble timestamps diverge from body cache')
    track=camera_track(scene,cache,args.macro)
    frames=([int(i) for i in args.frames.split(',')] if args.frames else
            list(range(args.start,len(cache['time_s']) if args.end is None else args.end+1,args.stride)))
    for idx in frames:
        if check:
            with np.load(args.air/'surface'/f'frame_{idx:04d}.npz',allow_pickle=False) as mesh:
                if abs(float(mesh['time_s'])-float(cache['time_s'][idx]))>1e-5:
                    raise RuntimeError('Mesh timestamp diverges from body cache')
                v,t,g=mesh['xyz_m'],mesh['tri'],mesh['material_group']
        else:
            v,t,g=fallback_surface(cache,idx)
        # The actual water touches a solid base. Giving this face an air
        # transmission closure causes unphysical total internal reflection at grazing angles.
        v,g=optical_boundaries(v,t,g)
        replace_mesh(water,v,t,materials,g)
        amount=0
        if check:
            a,b=map(int,bubble_data['offsets'][idx:idx+2])
            amount=b-a
            bubbles.hide_render=amount==0
            if amount:
                radii=bubble_data['r_m'][a:b,None]
                axes=bubble_data['axes_m'][a:b] if 'axes_m' in bubble_data else np.repeat(radii,3,axis=1)
                xyz=bubble_data['xyz_m'][a:b]
                verts=(sv[None,:,:]*axes[:,None,:]+xyz[:,None,:]).reshape(-1,3)
                faces=(np.arange(amount)[:,None,None]*len(sv)+st[None,:,:]).reshape(-1,3)
                replace_mesh(bubbles,verts,faces,[gas])
        scene.frame_set(idx+1)
        set_camera(scene,track,idx)
        position_jewellery(objects,cache['xyz_m'][idx],cache['quat_xyzw'][idx])
        bpy.context.view_layer.update()
        print('METRIC',idx,'time_s',float(cache['time_s'][idx]),'interface_triangles',len(t),'secondary_bubbles',amount,flush=True)
        scene.render.filepath=str(args.out.resolve()/f'water_{idx:04d}.png')
        if args.save_scene_at==idx:
            bpy.ops.wm.save_as_mainfile(filepath=str(args.out/'Water_Macro.blend'),compress=True,copy=True)
        bpy.ops.render.render(write_still=True)
    print('FINISHED',len(frames),flush=True)


if __name__=='__main__':
    main()
