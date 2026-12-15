"""Photograph one native trajectory with a refracting, coaxially backlit tank."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

source=Path(__file__).resolve().parents[2]/'v2/photo/film.py'
spec=importlib.util.spec_from_file_location('water_bench',source)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def curved_interface(v,t,group):
    """Split shared edges; preserve every native vertex and wall, limit excursions to 0.35 mm."""
    # Work on the free surface only. Edges on physical wall boundaries gain
    # collinear midpoints, so those boundaries remain perfectly closed.
    tri=t[group==0]
    points=v[tri]
    n=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    normal=np.zeros_like(v)
    for j in range(3):
        np.add.at(normal,tri[:,j],n)
    normal/=np.maximum(1e-14,np.linalg.norm(normal,axis=1))[:,None]
    wall=np.zeros(len(v),bool)
    wall[t[group!=0].ravel()]=True
    edges=np.stack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]),axis=1).reshape(-1,2)
    edges.sort(axis=1)
    key=edges[:,0].astype('int64')*len(v)+edges[:,1]
    unique,inv=np.unique(key,return_inverse=True)
    a,b=unique//len(v),unique%len(v)
    d=v[b]-v[a]
    n0,n1=normal[a],normal[b]
    shift=(np.sum(d*n1,axis=1)[:,None]*n1-np.sum(d*n0,axis=1)[:,None]*n0)*.125
    shift*=np.minimum(1,.00035/np.maximum(1e-12,np.linalg.norm(shift,axis=1)))[:,None]
    shift[wall[a]|wall[b]]=0
    midpoint=.5*(v[a]+v[b])+shift
    ab,bc,ca=(inv.reshape(-1,3)+len(v)).T
    va,vb,vc=t.T
    faces=np.stack((np.stack((va,ab,ca),1),np.stack((ab,vb,bc),1),
                    np.stack((ca,bc,vc),1),np.stack((ab,bc,ca),1)),1).reshape(-1,3)
    return np.vstack((v,midpoint)),faces.astype(np.int32),np.repeat(group,4)


def matched_corner_interfaces(v,t,group,cache):
    """Closure facets at a tank bevel meet solid walls on multiple planes."""
    half=cache['tank_half_xy_m'];floor=float(cache['floor_z_m'])
    on=np.stack((abs(v[:,0]+half[0])<1e-5,abs(v[:,0]-half[0])<1e-5,
                 abs(v[:,1]+half[1])<1e-5,abs(v[:,1]-half[1])<1e-5,abs(v[:,2]-floor)<1e-5),axis=1)
    fixed=np.zeros(len(v),bool);fixed[t[group==1].ravel()]=True
    boundary=on[t]
    corner=(group==0)&fixed[t].all(axis=1)&boundary.any(axis=2).all(axis=1)&(boundary.any(axis=1).sum(axis=1)>=2)
    z=v[t,2];surface=float(cache['water_z_m'])
    # A pair of long triangles joins the adjoining vertical glass panes at
    # each corner. Its upper vertices are near the meniscus, and its lower
    # vertices are on the bed; their silhouette should transmit as a window.
    side=boundary[:,:,:4]
    jamb=(side.any(axis=2).all(axis=1)&(side.any(axis=1).sum(axis=1)>=2)
          &(np.ptp(z,axis=1)>.25*(surface-floor)))
    corner&=(z.max(axis=1)<surface-.035)|jamb
    groups=group.copy();groups[corner]=1
    return groups


def sphere_template():
    """A sphere subdivided from an icosahedron gives uniform meridians and a stable outline."""
    import bmesh
    mesh=bmesh.new()
    bmesh.ops.create_icosphere(mesh,subdivisions=4,radius=1)
    mesh.verts.ensure_lookup_table()
    mesh.verts.index_update()
    vertices=np.asarray([tuple(v.co) for v in mesh.verts],np.float32)
    faces=np.asarray([[v.index for v in f.verts] for f in mesh.faces],np.int32)
    mesh.free()
    return vertices,faces


def rotated_shells(template,axes,dirs):
    # A rotationally symmetric ellipsoid needs only an orthonormal radial pair.
    up=dirs/np.maximum(1e-12,np.linalg.norm(dirs,axis=1))[:,None]
    guiding=np.zeros_like(up)
    guiding[:,1]=1
    parallel=np.abs(up[:,1])>.92
    guiding[parallel,1]=0;guiding[parallel,0]=1
    x=np.cross(guiding,up)
    x/=np.maximum(1e-12,np.linalg.norm(x,axis=1))[:,None]
    y=np.cross(up,x)
    basis=np.stack((x,y,up),axis=1)
    return np.einsum('nvi,nij->nvj',template[None,:,:]*axes[:,None,:],basis,optimize=True)


def optical_stage(scene,cache,macro,samples,cpu,width,height):
    params=argparse.Namespace(samples=samples,cpu=cpu,width=width,height=height)
    base.configure(scene,params)
    scene.cycles.adaptive_threshold=.010 if macro else .016
    scene.cycles.seed=417
    scene.cycles.use_animated_seed=False
    base.lightbox(float(cache['water_z_m'])-.055)
    base.tank_base(float(cache['floor_z_m']))
    # The real viewing port transmits the backlight. A graduated silk lit from
    # the right leaves a pale transmitted centre and a darker reflected edge
    # in each small bubble, even when a bubble crosses the cyan/white gradient.
    world=scene.world.node_tree.nodes.get('Background')
    if world:world.inputs['Strength'].default_value=.30
    plane=bpy.data.objects['Fixed diffused backlight']
    tree=plane.data.materials[0].node_tree
    waterline,bed=float(cache['water_z_m']),float(cache['floor_z_m'])
    depth=waterline-bed
    if depth>.40:
        height=2.8*depth
        plane.scale.y=height
        plane.location.z=waterline-.055*height
        stretch=next(n for n in tree.nodes if n.type=='VECT_MATH' and n.operation=='MULTIPLY')
        radial=next(n for n in tree.nodes if n.type=='VECT_MATH' and n.operation=='DISTANCE')
        stretch.inputs[1].default_value=(2.7,.80,0)
        radial.inputs[1].default_value=(1.445,.40,0)
        # Both tall softboxes stay outside the real panes and above the bed.
        # A source crossing the plate produces a hard false highlight near the jewelry.
        half_x=float(cache['tank_half_xy_m'][0]);light_z=bed+.52*depth
        for name,pos,width,energy,color in (
                ('Long tank diffuse left',(-half_x-.072,-.12,light_z),.075,1.10,(.90,.97,1.)),
                ('Long tank edge right',(half_x+.055,.055,light_z),.026,.70,(.88,.98,1.))):
            lamp=base.panel_light(name,pos,(0,0,light_z),width,depth*.84,energy*depth/.8,color)
            lamp.data.shape='ELLIPSE'
        fill=base.panel_light('Exterior silk for the tank floor',(.035,-.43,bed+.48),(.04,.08,bed+.004),
                              .30,.24,3.8,(.94,.97,1.))
        fill.data.shape='ELLIPSE'
    ramp=tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation='B_SPLINE'
    for j,(u,c) in enumerate([(.31,(.035,.095,.15)),(.43,(.075,.20,.27)),(.486,(.19,.44,.52)),
                              (.54,(.70,.95,1.)),(.60,(1.15,1.22,1.18)),(.74,(.50,.79,.85))]):
        stop=ramp.color_ramp.elements[j] if j<2 else ramp.color_ramp.elements.new(u)
        stop.position=u;stop.color=base.rgb(c)
    tree.links.new(tree.nodes.get('Separate XYZ').outputs['X'],ramp.inputs[0])
    emission=next(n for n in tree.nodes if n.type=='EMISSION')
    original=emission.inputs['Color'].links[0].from_socket
    gel=tree.nodes.new('ShaderNodeMixRGB')
    gel.blend_type='MULTIPLY';gel.inputs[0].default_value=.72
    tree.links.new(original,gel.inputs[1]);tree.links.new(ramp.outputs['Color'],gel.inputs[2])
    tree.links.new(gel.outputs['Color'],emission.inputs['Color'])
    # Use continuous elliptical softboxes: even a submillimetre air-water
    # interface no longer picks up a hard rectangular studio reflection.
    for name,energy in [('Left optical silk',.37),('Narrow edge strip',.25),('Front grazing key',.17)]:
        lamp=bpy.data.objects[name]
        lamp.data.shape='ELLIPSE'
        lamp.data.energy=energy
    scene.view_settings.exposure=.12
    window=base.dielectric('Index matched viewing region',1.333,0.,True)
    water=base.dielectric('Clear water surface',1.333,.004)
    gas=base.dielectric('Inside air viewed through water',1.0003/1.333,0.)
    return [water,window,window],gas


def boxes(cache,geometry):
    """World centre and world generators of an oriented, enclosing CAD box per body."""
    templates=geometry['template_per_body']
    lo,hi={},{}
    for k in np.unique(templates):
        vertices=geometry[f'tri_{k}'].reshape(-1,3)
        lo[k],hi[k]=vertices.min(axis=0),vertices.max(axis=0)
    mid=np.asarray([.5*(lo[k]+hi[k]) for k in templates])
    ext=np.asarray([.5*(hi[k]-lo[k]) for k in templates])
    q=cache['quat_xyzw']/np.linalg.norm(cache['quat_xyzw'],axis=-1)[...,None]
    x,y,z,w=np.moveaxis(q,-1,0)
    r=np.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),axis=-1).reshape(*x.shape,3,3)
    centers=cache['xyz_m']+np.einsum('tbij,bj->tbi',r,mid)
    return centers,r*ext[None,:,None,:]


def limits(centers,generators,elev):
    sn=np.sin(elev)[:,None];cs=np.cos(elev)[:,None]
    projected=centers[:,:,1]*sn+centers[:,:,2]*cs
    radius=np.sum(np.abs(generators[:,:,1,:]*sn[:,:,None]+generators[:,:,2,:]*cs[:,:,None]),axis=-1)
    halfx=np.abs(generators[:,:,0,:]).sum(axis=-1)
    return ((centers[:,:,0]-halfx).min(axis=1),(centers[:,:,0]+halfx).max(axis=1),
            (projected-radius).min(axis=1),(projected+radius).max(axis=1))


def track_camera(scene,cache,bubbles,macro,geometry):
    out=base.camera_track(scene,cache,False)
    fov,x,y,z,el=out
    times=cache['time_s']
    if not macro:
        centers,generators=boxes(cache,geometry)
        ratio=scene.render.resolution_x/scene.render.resolution_y
        # Hold the optical bench steady through the final settling. Position and
        # aperture cover the union of the chain footprints across the final four seconds.
        floor=float(cache['floor_z_m'])
        # The point at which even the highest link centre is close to the bed
        # comes from the current solved trajectory, including deeper tanks.
        near=np.flatnonzero(np.max(cache['xyz_m'][:,1:,2],axis=1)<floor+.018)
        if np.any(cache['xyz_m'][:,0,2]<floor+.025):
            start=min(float(times[near[0]])+.20 if len(near) else float(times[-1]),
                      max(float(times[0]),float(times[-1])-1.05))
        else:
            start=float(times[-1])+1.
        section=times>=start
        if np.any(section):
            angle=float(np.median(el[section]))
            l,h,b,u=limits(centers[section],generators[section],np.full(np.sum(section),angle))
            mx,Mx=l.min(),h.max();mv,Mv=b.min(),u.max()
            yy=float(np.median(y[section]))
            frame_width=max(.111,1.19*(Mx-mx),1.19*ratio*(Mv-mv))
            final=(frame_width,.5*(Mx+mx),yy,
                   (.5*(Mv+mv)-yy*math.sin(angle))/math.cos(angle)-.015*frame_width,angle)
            blend=base.smooth((times-start+.40)/.40)
            for axis,value in zip(out,final):
                axis[:]=(1-blend)*axis+blend*value
        x0,x1,p0,p1=limits(centers,generators,el)
        hvec=np.cos(el)*z+np.sin(el)*y
        required=1.14*np.maximum.reduce([2*(x1-x),2*(x-x0),2*(p1-hvec)*ratio,2*(hvec-p0)*ratio])
        high=(centers[:,:,2]+np.abs(generators[:,:,2,:]).sum(axis=-1)).max(axis=1)
        low_tip=cache['xyz_m'][:,0,2]-.017
        first=np.flatnonzero(low_tip<=float(cache['water_z_m']))
        hit=float(times[first[0]]) if len(first) else .17
        before_full=np.flatnonzero(high<float(cache['water_z_m'])+.042)
        safe=float(times[before_full[0]]) if len(before_full) else hit+.10
        # Widen smoothly even before the last visible stone clears the water.
        safe=min(safe,hit+.075)
        blend=base.smooth((times-safe+.10)/.10)
        fov+=np.maximum(required-fov,0.)*blend
        return out
    # Initially frame the pendant and cavity. Once the neck closes, follow the
    # released bubble population back to the surface, instead of following the sinking jewel.
    centers=cache['xyz_m'][:,0]
    surface=float(cache['water_z_m'])
    counts=np.diff(bubbles['offsets'])
    peak=times[np.argmax(counts)] if np.any(counts) else .25
    transfer=base.smooth((times-peak+.005)/.18)
    fov[:]=.085
    x[:]=centers[:,0]
    y[:]=centers[:,1]
    z[:]=centers[:,2]+.018
    previous=np.array([x[0],y[0],surface-.018])
    for i in range(len(times)):
        lo,hi=bubbles['offsets'][i:i+2]
        if hi>lo:
            pts=bubbles['xyz_m'][lo:hi]
            weights=bubbles['r_m'][lo:hi]**3
            target=np.average(pts,axis=0,weights=weights)
            previous=target.copy()
            previous[2]=min(surface-.010,target[2]+.004)
            width=np.clip(2.12*np.quantile(np.abs(pts-target),.98,axis=0).max()+.022,.070,.145)
        else:
            previous[2]=min(surface-.006,previous[2]+.0011)
            width=.078
        a=transfer[i]
        x[i],y[i],z[i]=(1-a)*np.array([x[i],y[i],z[i]])+a*previous
        fov[i]=fov[i]*(1-a)+a*width
    kernel=np.array([1,2,3,4,5,6,5,4,3,2,1],float);kernel/=kernel.sum()
    for k in (x,y,z,fov): k[:]=np.convolve(np.pad(k,5,mode='edge'),kernel,mode='valid')
    el[:]=math.radians(.27)
    # Fully contain the bubble population during its exclusive follow shot.
    # A submillimetre bubble at the edge is measured against its longest semi-axis.
    for i,(lo,hi) in enumerate(zip(bubbles['offsets'][:-1],bubbles['offsets'][1:])):
        if lo==hi:continue
        pts=bubbles['xyz_m'][lo:hi]
        radii=bubbles['axes_m'][lo:hi].max(axis=1)
        h=(pts[:,1]-y[i])*math.sin(el[i])+(pts[:,2]-z[i])*math.cos(el[i])
        need=2.12*max((np.abs(pts[:,0]-x[i])+radii).max(),(abs(h)+radii).max())
        fov[i]=max(fov[i],need)
    window=5
    fov[:]=np.max(np.lib.stride_tricks.sliding_window_view(np.pad(fov,window,mode='edge'),2*window+1),axis=-1)
    return out


def write_camera_audit(path,scene,cache,bubbles,track,geometry,macro):
    fov,x,y,z,elev=track
    ratio=scene.render.resolution_x/scene.render.resolution_y
    centres,generators=boxes(cache,geometry)
    x0,x1,p0,p1=limits(centres,generators,elev)
    h=y*np.sin(elev)+z*np.cos(elev)
    # Pixel margin is a lower bound for all authored vertices of all 85 bodies.
    horizontal=np.minimum((x0-x)/fov+.5,.5-(x1-x)/fov)*scene.render.resolution_x
    vertical=np.minimum((p0-h)*ratio/fov+.5,.5-(p1-h)*ratio/fov)*scene.render.resolution_y
    margin=np.minimum(horizontal,vertical)
    bubble_count_fraction=np.ones(len(fov))
    bubble_volume_fraction=np.ones(len(fov))
    min_equivalent=np.zeros(len(fov))
    min_axis=np.zeros(len(fov))
    for i,(lo,hi) in enumerate(zip(bubbles['offsets'][:-1],bubbles['offsets'][1:])):
        if lo==hi:continue
        pts=bubbles['xyz_m'][lo:hi];r=bubbles['axes_m'][lo:hi].max(axis=1)
        v=(pts[:,1]-y[i])*math.sin(elev[i])+(pts[:,2]-z[i])*math.cos(elev[i])
        visible=(np.abs(pts[:,0]-x[i])+r<fov[i]/2)&(np.abs(v)+r<fov[i]/(2*ratio))
        weights=bubbles['r_m'][lo:hi]**3
        scale=2*scene.render.resolution_x/fov[i]
        min_equivalent[i]=scale*np.min(bubbles['r_m'][lo:hi])
        min_axis[i]=scale*np.min(bubbles['axes_m'][lo:hi])
        bubble_count_fraction[i]=visible.mean();bubble_volume_fraction[i]=sum(weights[visible])/sum(weights)
    np.savez_compressed(path,time_s=cache['time_s'],cad_margin_px=margin,
        cad_screen_width_fraction=(x1-x0)/fov,cad_screen_height_fraction=(p1-p0)*ratio/fov,
        minimum_equivalent_bubble_diameter_px=min_equivalent,minimum_bubble_minor_diameter_px=min_axis,
        gas_count_fraction=bubble_count_fraction,gas_volume_fraction=bubble_volume_fraction,
        ortho_width=fov,aim_x=x,aim_y=y,aim_z=z,elevation_rad=elev,
        method='Oriented bounds enclosing each CAD vertex; bubble extents use longest semi-axis.')


def rear_graduations(cache,complete_track):
    """Fixed five-centimetre etches on the dry side of the rear viewing pane."""
    waterline=float(cache['water_z_m']);bed=float(cache['floor_z_m'])
    column=waterline-bed
    if column<.40:return
    fov,aim_x,_,_,_=complete_track
    depth=waterline-cache['xyz_m'][:,0,2]
    free=(depth>column*.20)&(depth<column*.86)
    if not np.any(free):free=depth>=0
    if not np.any(free):free=np.ones_like(depth,dtype=bool)
    mark_x=float(np.median(aim_x[free]-.396*fov[free]))
    half_x,half_y=map(float,cache['tank_half_xy_m'])
    mark_x=float(np.clip(mark_x,-half_x+.019,half_x-.025))
    # When the specimen drifts laterally across much of the tank, a second
    # physical scale on the same rear pane keeps a stationary peripheral datum.
    # Nothing on the scale is attached to the camera or the simulated necklace.
    trial=np.linspace(-half_x+.019,half_x-.025,161)
    def peripheral(xx):
        u=.5+(xx-aim_x[free])/fov[free]
        return ((u>.035)&(u<.27))|((u>.73)&(u<.965))
    covered=peripheral(mark_x)
    locations=[mark_x]
    if np.any(free) and np.mean(covered)<.94:
        eligible=[v for v in trial if abs(v-mark_x)>.075]
        if eligible:
            best=max(eligible,key=lambda v:np.count_nonzero(peripheral(v)&~covered))
            extra=peripheral(best)&~covered
            if np.mean(extra)>.05:
                locations.append(float(best));covered|=extra
    y=half_y+.0007
    coating=bpy.data.materials.new('Frosted graduation etched into rear observation pane')
    coating.use_nodes=True
    tr=coating.node_tree
    tr.nodes.clear()
    out=tr.nodes.new('ShaderNodeOutputMaterial')
    clear=tr.nodes.new('ShaderNodeBsdfTransparent')
    diffuse=tr.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value=(.72,.90,.91,1.)
    mix=tr.nodes.new('ShaderNodeMixShader')
    mix.inputs[0].default_value=.46
    tr.links.new(clear.outputs[0],mix.inputs[1]);tr.links.new(diffuse.outputs[0],mix.inputs[2])
    tr.links.new(mix.outputs[0],out.inputs['Surface'])
    coords=[];triangles=[];mark_objects=[]
    for cm in range(5,int(column*100),5):
        major=cm%10==0
        width=.008 if major else .0043
        height=.00046 if major else .00032
        z=waterline-.01*cm
        i=len(coords)
        coords.extend([(mark_x,y,z-height/2),(mark_x+width,y,z-height/2),
                       (mark_x+width,y,z+height/2),(mark_x,y,z+height/2)])
        triangles.extend([(i,i+1,i+2),(i,i+2,i+3)])
        if cm%20==0:
            font=bpy.data.curves.new('Depth numeral','FONT')
            font.body=str(cm);font.align_x='RIGHT';font.align_y='CENTER';font.size=.0039
            ob=bpy.data.objects.new(f'{cm} cm on fixed rear viewing pane',font)
            bpy.context.collection.objects.link(ob);ob.location=(mark_x-.0015,y,z)
            ob.rotation_euler=(math.pi/2,0,0);font.materials.append(coating)
            mark_objects.append(ob)
    mesh=base.polygon_mesh('Fixed five-centimetre graduations',np.array(coords,np.float32),
                           np.array(triangles,np.int32),[coating])
    marks=bpy.data.objects.new('Observation scale, centimetres below undisturbed water',mesh)
    bpy.context.collection.objects.link(marks)
    mark_objects.append(marks)
    for anchor in locations[1:]:
        for obj in mark_objects:
            replica=obj.copy()
            replica.location.x+=anchor-mark_x
            bpy.context.collection.objects.link(replica)
    return dict(scale_x_m=locations,wall_y_m=y,tick_spacing_m=.05,
                free_descent_peripheral_coverage=float(np.mean(covered)) if len(covered) else None)


def main():
    p=argparse.ArgumentParser()
    for key in ('motion','water','bubbles','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frames',required=True,help='Comma list or frame-map JSON with indices array')
    p.add_argument('--macro',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--width',type=int,default=1080);p.add_argument('--height',type=int,default=1350)
    p.add_argument('--samples',type=int,default=44)
    p.add_argument('--seed',type=int,default=417);p.add_argument('--measure-optics',action='store_true')
    p.add_argument('--geometry',type=Path,default=source.parents[1]/'physics/material_geometry.npz')
    p.add_argument('--save-at',type=int)
    p.add_argument('--camera-only',action='store_true')
    p.add_argument('--yield-to',type=Path,help='Finish the currently exposed frame when the primary camera starts')
    p.add_argument('--contact-range',nargs=2,type=int,metavar=('FIRST','LAST'),
                   help='Fixed close observation of the floor covering every CAD part in the given native interval.')
    p.add_argument('--camera-bubbles',type=Path,help='Shared composition only; rendered gas still comes from --bubbles.')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    with np.load(args.motion,allow_pickle=False) as data:
        keys=('time_s','xyz_m','quat_xyzw','water_z_m','floor_z_m','tank_half_xy_m','names')
        motion={k:data[k] for k in keys}
    with np.load(args.bubbles,allow_pickle=False) as data:
        bubbles={k:data[k] for k in data.files}
    time=motion['time_s']
    if not np.allclose(time,bubbles['time_s'],atol=2e-6,rtol=0): raise ValueError('Different physical clocks')
    ids=(json.loads(Path(args.frames).read_text())['indices'] if args.frames.endswith('.json') else [int(i) for i in args.frames.split(',')])
    args.out.mkdir(parents=True,exist_ok=True)
    scene=bpy.context.scene
    mats,gas=optical_stage(scene,motion,args.macro,args.samples,args.cpu,args.width,args.height)
    scene.cycles.seed=args.seed
    water,shell=base.water_object('Measured water and connected air'),base.water_object('Gliding microbubbles')
    camera_bubbles=bubbles
    if args.camera_bubbles:
        with np.load(args.camera_bubbles,allow_pickle=False) as composed:
            if not np.array_equal(composed['time_s'],time):raise ValueError('Composition clock differs')
            camera_bubbles={k:composed[k] for k in composed.files}
    with np.load(args.geometry) as geometry:
        track=track_camera(scene,motion,camera_bubbles,args.macro,geometry)
        if args.contact_range:
            first,last=args.contact_range
            cc,gen=boxes(motion,geometry);sec=slice(first,last+1)
            angle=math.radians(18.)
            ll,rr,bb,tt=limits(cc[sec],gen[sec],np.full(last-first+1,angle))
            left,right=float(ll.min()),float(rr.max());bottom,top=float(bb.min()),float(tt.max())
            yy=float(np.mean(cc[sec,:,1]))
            scale=max(.065,(right-left)*1.15,(top-bottom)*1.15*scene.render.resolution_x/scene.render.resolution_y)
            values=(scale,.5*(left+right),yy,(.5*(bottom+top)-yy*math.sin(angle))/math.cos(angle),angle)
            for axis,value in zip(track,values):axis[:]=value
        write_camera_audit(args.out/'camera_audit.npz',scene,motion,bubbles,track,geometry,args.macro)
        complete=(track_camera(scene,motion,camera_bubbles,False,geometry) if args.macro else track)
        ruler=rear_graduations(motion,complete)
        if ruler:(args.out/'depth_graduations.json').write_text(json.dumps(ruler,indent=2))
    if args.camera_only:return
    sv,st=sphere_template()
    objs=[bpy.data.objects[str(n)] for n in motion['names']]
    for i in ids:
        if args.yield_to and args.yield_to.exists():break
        path=args.out/f'water_{i:05d}.png'
        if path.exists():continue
        file=args.water/f'frame_{i:04d}.npz'
        with np.load(file,allow_pickle=False) as mesh:
            if abs(float(mesh['time_s'])-time[i])>2e-6:raise ValueError(f'Fluid clock at {i}')
            v,t,g=mesh['xyz_m'],mesh['tri'],mesh['material_group']
        g=matched_corner_interfaces(v,t,g,motion)
        v,g=base.optical_boundaries(v,t,g)
        if args.macro or time[i]<.42:v,t,g=curved_interface(v,t,g)
        base.replace_mesh(water,v,t,mats,g)
        lo,hi=bubbles['offsets'][i:i+2]
        shell.hide_render=hi==lo
        if hi>lo:
            axes=bubbles['axes_m'][lo:hi]
            direction=(bubbles['axis_dir_xyz'][lo:hi] if 'axis_dir_xyz' in bubbles else np.tile([0.,0.,1.],(hi-lo,1)))
            pts=rotated_shells(sv,axes,direction)+bubbles['xyz_m'][lo:hi,None,:]
            faces=(np.arange(hi-lo)[:,None,None]*len(sv)+st).reshape(-1,3)
            base.replace_mesh(shell,pts.reshape(-1,3),faces,[gas])
        scene.frame_set(i+1)
        base.set_camera(scene,track,i)
        base.position_jewellery(objs,motion['xyz_m'][i],motion['quat_xyzw'][i])
        bpy.context.view_layer.update()
        if args.measure_optics and hi>lo:
            from bpy_extras.object_utils import world_to_camera_view
            from mathutils import Vector
            uv=[world_to_camera_view(scene,scene.camera,Vector(p)) for p in bubbles['xyz_m'][lo:hi]]
            radius=bubbles['r_m'][lo:hi]*args.width/scene.camera.data.ortho_scale
            measure=[dict(id=int(k),x=float(p.x*args.width),y=float((1-p.y)*args.height),r=float(r))
                     for k,p,r in zip(bubbles['id'][lo:hi],uv,radius)]
            path.with_suffix('.json').write_text(json.dumps(measure))
        print('METRIC',i,float(time[i]),'bubbles',hi-lo,'triangles',len(t),flush=True)
        pending=path.with_suffix('.partial.png')
        scene.render.filepath=str(pending.resolve())
        if i==args.save_at:bpy.ops.wm.save_as_mainfile(filepath=str(args.out/'Water_Entry_V3.blend'),compress=True,copy=True)
        bpy.ops.render.render(write_still=True)
        pending.replace(path)
        if args.yield_to:
            marker=args.out/'cpu_frames';marker.mkdir(exist_ok=True)
            (marker/path.name).touch()
    print('FINISHED',len(ids),flush=True)


if __name__=='__main__':
    main()
