"""The forward rail sequence: dress, performance and sunset photographed in true 3-D."""
import argparse,sys,json,math
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
import character as ch
def aim(ob,point):
    ob.rotation_euler=(Vector(point)-ob.location).to_track_quat('-Z','Y').to_euler()
def cube(name,location,scale,mat):
    bpy.ops.mesh.primitive_cube_add(size=1,location=location);o=bpy.context.object;o.name=name;o.dimensions=scale;o.data.materials.append(mat);return o
def line(name,pts,mat,radius):
    return ch.seam(name,pts,mat,None,radius)
def smooth(u):u=np.clip(u,0.,1.);return u*u*(3-2*u)
def setup_sky(scene):
    w=bpy.data.worlds.new('The Atlantic | sunset cloud layers');scene.world=w;w.use_nodes=True;n=w.node_tree.nodes;l=w.node_tree.links
    n.clear();out=n.new('ShaderNodeOutputWorld');bg=n.new('ShaderNodeBackground');bg.inputs[1].default_value=.68
    t=n.new('ShaderNodeTexCoord');d=t.outputs['Generated']
    sep=n.new('ShaderNodeSeparateXYZ');l.new(d,sep.inputs[0])
    def mathnode(op,a,b):
        m=n.new('ShaderNodeMath');m.operation=op
        for i,x in enumerate([a,b]):
            if isinstance(x,(int,float)):m.inputs[i].default_value=x
            else:l.new(x,m.inputs[i])
        return m.outputs[0]
    factor=mathnode('ADD',mathnode('MULTIPLY',sep.outputs[2],.88),.1)
    base=n.new('ShaderNodeValToRGB');l.new(factor,base.inputs[0]);cr=base.color_ramp;cr.interpolation='EASE'
    for j,(p,c) in enumerate([(0,(.46,.22,.125)),(.09,(1.48,.490,.123)),(.19,(1.04,.26,.054)),(.38,(.69,.234,.135)),(.66,(.225,.125,.18)),(1.,(.07,.085,.16))]):
        v=cr.elements[j] if j<2 else cr.elements.new(p);v.position=p;v.color=(*c,1)
    m=n.new('ShaderNodeVectorMath');m.operation='MULTIPLY';m.inputs[1].default_value=(2.2,2.2,15);l.new(d,m.inputs[0])
    no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=2.;no.inputs['Detail'].default_value=4.2;no.inputs['Roughness'].default_value=.55;l.new(m.outputs[0],no.inputs[0])
    cloud=n.new('ShaderNodeValToRGB');l.new(no.outputs['Fac'],cloud.inputs[0]);cloud.color_ramp.elements[0].position=.47;cloud.color_ramp.elements[0].color=(0,0,0,1);cloud.color_ramp.elements[1].position=.73;cloud.color_ramp.elements[1].color=(.82,.82,.82,1)
    mix=n.new('ShaderNodeMixRGB');l.new(cloud.outputs[0],mix.inputs[0]);l.new(base.outputs[0],mix.inputs[1]);mix.inputs[2].default_value=(.31,.14,.12,1)
    dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=Vector((.95,.3,.075)).normalized();l.new(d,dot.inputs[0])
    disc=mathnode('POWER',mathnode('MAXIMUM',dot.outputs['Value'],0),150)
    gl=n.new('ShaderNodeMixRGB');gl.blend_type='ADD';l.new(disc,gl.inputs[0]);l.new(mix.outputs[0],gl.inputs[1]);gl.inputs[2].default_value=(1.78,.65,.14,1)
    l.new(gl.outputs[0],bg.inputs[0]);l.new(bg.outputs[0],out.inputs[0])
def area(name,pos,target,color,power,size):
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=color
    ob=bpy.data.objects.new(name,d);bpy.context.scene.collection.objects.link(ob);ob.location=pos;aim(ob,target)
def bow_set(scene):
    setup_sky(scene)
    timber=ch.fabric('Oiled teak deck planks',(.22,.123,.055),.52)
    rail=ch.fabric('Hull-side white painted steel',(.56,.55,.48),.48,.04)
    iron=ch.fabric('Period forestay dark wire',(.033,.036,.040),.40,.33)
    teak=ch.fabric('Polished golden teak handrail',(.255,.139,.065),.32)
    # The tip of the forecastle is just past Rose, with planks following the fan of the bow.
    for i in range(-14,15):
        x=i*.102;front=-.70+abs(x)*1.42
        cube('Longitudinal deck plank',(x,(front+3.)*.5,-.042),(.099,3.-front,.081),timber)
    for s in (-1,1):
        pts=[(s*x,-.7+1.42*x,1.0) for x in (0,.3,.65,1.,1.45,2.)]
        line('Swept handrail',pts,teak,.026)
        for h in (.29,.59,.85):
            line('Aft-raked metal rail',[(x,y,h) for x,y,z in pts],rail,.011)
        for xx in (.05,.4,.8,1.2,1.7):
            line('Painted rail stanchion',[(s*xx,-.7+1.42*xx,0),(s*xx,-.7+1.42*xx,1.00)],rail,.016)
    for side in (-1,1):
        line('Foremast wire',[(side*.83,-.09,.2),(side*.88,1.62,3.2),(side*1.1,7.9,11)],iron,.0095)
    sea=bpy.data.materials.new('Atlantic waves at dusk');sea.use_nodes=True;n=sea.node_tree.nodes;l=sea.node_tree.links
    bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.025,.051,.061,1);bs.inputs['Roughness'].default_value=.18;bs.inputs['Metallic'].default_value=.36
    tex=n.new('ShaderNodeTexCoord');mp=n.new('ShaderNodeVectorMath');mp.operation='MULTIPLY';mp.inputs[1].default_value=(.37,1.3,1);l.new(tex.outputs['Object'],mp.inputs[0])
    no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=.72;no.inputs['Roughness'].default_value=.58;no.inputs['Detail'].default_value=3.;l.new(mp.outputs[0],no.inputs[0])
    bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.29;bump.inputs['Distance'].default_value=.28;l.new(no.outputs[0],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
    bpy.ops.mesh.primitive_plane_add(size=2600,location=(0,0,-13));bpy.context.object.name='Atlantic horizon';bpy.context.object.data.materials.append(sea)
    area('Warm setting sun rim',(3,-.45,2.2),(0,0,1.47),(1.,.43,.14),340,1.65)
    area('Gilded cheek and loose hair rim',(1.25,-1.50,1.82),(0,-.02,1.58),(1.,.46,.17),82,.73)
    area('Western sky facial key',(-1.3,-3.4,2.65),(0,-.1,1.4),(1.,.69,.45),136,2.15)
    area('Cool sea fill',(-.3,2.8,2.1),(0,0,1.6),(.49,.63,1.),40,3.2)
def camera(name):
    data=bpy.data.cameras.new(name);ob=bpy.data.objects.new(name,data);bpy.context.scene.collection.objects.link(ob)
    data.sensor_fit='HORIZONTAL';data.sensor_width=36;data.clip_start=.02;data.clip_end=2500;data.dof.use_dof=True;data.dof.aperture_fstop=6.3
    return ob
def position_camera(camera,k,t,portrait):
    u=float(smooth(t))
    p=np.array((-2.53,-1.86,1.31))*(1-u)+u*np.array((-2.13,-1.53,1.405))
    target=np.array((0.,-.10,1.38))*(1-u)+u*np.array((.005,-.032,1.555))
    if portrait:
        target[2]+=.082*(1-u)+.013*u
    camera.location=p;aim(camera,target);camera.data.lens=(73.+35*u) if portrait else (53.+35*u)
    camera.data.dof.focus_distance=np.linalg.norm(p-target)
    for field in ['location','rotation_euler']:camera.keyframe_insert(data_path=field,frame=k)
    camera.data.keyframe_insert(data_path='lens',frame=k);camera.data.dof.keyframe_insert(data_path='focus_distance',frame=k)

def palm_height_fit():
    graph=bpy.context.evaluated_depsgraph_get()
    suit=bpy.data.objects['Rose suit'].evaluated_get(graph);suitmesh=suit.to_mesh()
    try:
        sleeve=BVHTree.FromPolygons([suit.matrix_world@v.co for v in suitmesh.vertices],[list(p.vertices) for p in suitmesh.polygons])
    finally:
        suit.to_mesh_clear()
    up=Vector((0,0,1));drops={}
    for side in ('l','r'):
        hand=bpy.data.objects['Jack '+side+' articulated hand'].evaluated_get(graph);handmesh=hand.to_mesh()
        try:
            heights=[]
            for vertex in handmesh.vertices:
                co=hand.matrix_world@vertex.co
                underside,_,index,_=sleeve.ray_cast(co-.18*up,up,.30)
                if index is not None:heights.append(co.z-underside.z)
            if not heights:raise ValueError('No sleeve over '+side+' hand')
            drops[side]=max(heights)+.00015
        finally:
            hand.to_mesh_clear()
    return drops

def build(a):
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene.frame_start=1;scene.frame_end=84;scene.render.fps=24
    bow_set(scene)
    import shared_liner
    shared_liner.stage_foredeck('bow',scene)
    rose=ch.make_actor('Rose',(0,-.215,0),-.08);jack=ch.make_actor('Jack',(-.005,.072,0),-.07)
    jack.root.scale.z=.988
    ca=camera('Bow camera | theatrical');cb=camera('Bow camera | phone');scene.camera=cb if a.portrait else ca
    bpy.context.view_layer.update()
    for k in sorted(set(list(range(1,85,4))+[84])):
        u=(k-1)/83;ch.bow(rose,k,u);ch.bow(jack,k,u,companion=rose)
        scene.frame_set(k)
        ch.bow(jack,k,u,companion=rose,palm_drop=palm_height_fit())
        position_camera(ca,k,u,False);position_camera(cb,k,u,True)
    for name,k in [('OPEN | arms presented',1),('WIND | hold at rail',37),('SETTLED | over the Atlantic',84)]:scene.timeline_markers.new(name,frame=k)
    from fit_bow_wrists import fit_wrists
    fit_wrists(scene)
    scene.frame_set(1);scene.render.engine='CYCLES';scene.cycles.device='GPU'
    pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.get_devices()
    for d in pref.devices:d.use=d.type=='OPTIX'
    if not any(d.type=='OPTIX' for d in pref.devices):raise RuntimeError('OptiX unavailable')
    scene.cycles.samples=a.samples;scene.cycles.use_denoising=True;scene.cycles.transparent_max_bounces=12
    scene.cycles.max_bounces=6;scene.cycles.adaptive_threshold=.047
    scene.render.resolution_x=a.width;scene.render.resolution_y=a.height;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    scene.render.use_persistent_data=True;scene.view_settings.view_transform='AgX';scene.view_settings.exposure=-.20
    return scene
def main():
    pp=argparse.ArgumentParser()
    for n,d in [('width',1152),('height',648),('samples',40)]:pp.add_argument('--'+n,type=int,default=d)
    pp.add_argument('--out',type=Path,required=True);pp.add_argument('--frames');pp.add_argument('--save',type=Path);pp.add_argument('--portrait',action='store_true')
    a=pp.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True);s=build(a)
    if a.save:
        bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(a.save.resolve()))
    for i in ([int(k) for k in a.frames.split(',')] if a.frames else range(1,85)):
        fn=a.out/f'frame_{i:04d}.png'
        if fn.is_file():continue
        s.frame_set(i);s.render.filepath=str(fn.with_suffix('.partial.png').resolve());bpy.ops.render.render(write_still=True);fn.with_suffix('.partial.png').replace(fn);print('BOW',i,flush=True)
if __name__=='__main__':main()
