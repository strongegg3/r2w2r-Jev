"""Polish the repeated character assets while keeping the recorded handoff untouched."""
import argparse,json,math,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]/'v7'))
import groom
import character


def curve_line(name,coords,r,mat,parent):
    c=groom.fibre_object(name,parent,[mat],r);groom.strand(c,coords,np.ones(len(coords)),0)
    return c

def style_face(name):
    ob=bpy.data.objects[name+' face'];ob.modifiers[0].render_levels=2
    material=ob.data.materials[0];tree=material.node_tree;n=tree.nodes;l=tree.links;b=n.get('Principled BSDF')
    col=b.inputs['Base Color'].links[0].from_socket
    tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1800;noise.inputs['Detail'].default_value=2.;l.new(tc.outputs['Object'],noise.inputs[0]);
    bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.18;bump.inputs['Distance'].default_value=.00013;l.new(noise.outputs[0],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal']);b.inputs['Subsurface Weight'].default_value=.17;b.inputs['Subsurface Scale'].default_value=.0035
    rough=n.new('ShaderNodeMapRange');rough.inputs['To Min'].default_value=.32;rough.inputs['To Max'].default_value=.57;l.new(noise.outputs[0],rough.inputs[0]);l.new(rough.outputs[0],b.inputs['Roughness'])
    flush=n.new('ShaderNodeAttribute');flush.attribute_name='Complexion';mix=n.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[2].default_value=(.89,.46,.40,1);l.new(flush.outputs['Fac'],mix.inputs[0]);l.new(col,mix.inputs[1]);l.new(mix.outputs[0],b.inputs['Base Color'])
    v=np.asarray([v.co[:] for v in ob.data.vertices]);x,y,z=v.T;front=np.clip((-.071-y)/.037,0,1);eye=.147 if name=='Rose' else .139
    cheek=np.exp(-((np.abs(x)-.044)/.028)**2-((z-(eye-.025))/.031)**2);lip=np.exp(-(x/.024)**4-((z-(eye-.064))/.009)**2);flushval=front*(.14*cheek+.38*lip)
    a=ob.data.attributes.new('Complexion','FLOAT','POINT');a.data.foreach_set('value',flushval.astype('f4'))
    eyeim=bpy.data.images.get('iris.png')
    if eyeim is None:
        bow=HERE.parents[2]/'scenes/Bow/Bow_Original_With_Rails.blend'
        with bpy.data.libraries.load(str(bow),link=False) as (available, imported):
            if 'iris.png' not in available.images:
                raise ValueError('The packed bow scene is missing its iris texture')
            imported.images=['iris.png']
        eyeim=imported.images[0]
    for part in bpy.data.objects:
        if part.parent!=ob.parent:continue
        if part.name.startswith(('Sun glint','Limbal ring')):part.hide_render=True
        if part.name.startswith('Pupil'):
            part.scale.x=.0026;part.scale.z=.0026
            pb=part.data.materials[0].node_tree.nodes.get('Principled BSDF');pb.inputs['Roughness'].default_value=.25
        if not part.name.startswith('Iris'):continue
        part.scale.x=.0061;part.scale.z=.0061;part.scale.y=.00118
        old=part.data.materials[0];m=old.copy();m.name=name+' | photographed iris';part.data.materials[0]=m
        tr=m.node_tree;nn=tr.nodes;ll=tr.links;bb=nn.get('Principled BSDF');tex=nn.new('ShaderNodeTexImage');tex.image=eyeim;tc=nn.new('ShaderNodeTexCoord');sep=nn.new('ShaderNodeSeparateXYZ');ll.new(tc.outputs['Generated'],sep.inputs[0]);comb=nn.new('ShaderNodeCombineXYZ');ll.new(sep.outputs['X'],comb.inputs['X']);ll.new(sep.outputs['Z'],comb.inputs['Y']);ll.new(comb.outputs[0],tex.inputs[0]);ll.new(tex.outputs[0],bb.inputs['Base Color']);bb.inputs['Roughness'].default_value=.22;bb.inputs['Coat Weight'].default_value=.44;bb.inputs['Coat Roughness'].default_value=.14
        if bb.inputs['Normal'].is_linked:ll.remove(bb.inputs['Normal'].links[0])
    for side in ['r','l']:
        hand=bpy.data.objects[name+' '+side+' articulated hand'];hand.modifiers[0].render_levels=2

def wrist_handoff(scene):
    j={k:np.array(v) for k,v in json.loads((character.P/'Rose-joints.json').read_text()).items()}
    frames=list(range(1,scene.frame_end+1,3));frames=sorted(set(frames+[scene.frame_end]))
    for side in ['r','l']:
        skin=bpy.data.objects['Rose '+side+' articulated hand'];wrist=skin.parent;el=bpy.data.objects['Rose '+side+' forearm sleeve']
        original=j[side+'-hand']-j[side+'-elbow'];axis=original/np.linalg.norm(original);finger=j[side+'-finger-3-3']-j[side+'-hand'];finger/=np.linalg.norm(finger)
        rest=np.array([v.co[:] for v in skin.data.shape_keys.reference_key.data]);depth=rest@finger;blend=np.clip((.028-depth)/.049,0,1);blend=blend**2*(3-2*blend);taper=np.clip((-.004-depth)/.024,0,1);taper=taper**2*(3-2*taper);trim=rest-(rest-(rest@axis)[:,None]*axis)*(.38*taper[:,None])
        for i,k in enumerate(frames):
            scene.frame_set(k);fore=wrist.location-el.location;R=np.array(Vector(original).rotation_difference(fore).to_matrix());S=np.eye(3)+(fore.length/np.linalg.norm(original)-1)*np.outer(axis,axis);v=trim@(R@S).T@np.array(wrist.rotation_quaternion.to_matrix());shape=skin.shape_key_add(name=f'Wrist underneath sleeve {k:03d}',from_mix=False);shape.data.foreach_set('co',(rest+blend[:,None]*(v-rest)).astype('f4').ravel())
            for tick,w in [(frames[max(0,i-1)],0),(frames[min(len(frames)-1,i+1)],0),(k,1)]:shape.value=w;shape.keyframe_insert('value',frame=tick)
        for curve in skin.data.shape_keys.animation_data.action.fcurves:
            if 'Wrist underneath sleeve' in curve.data_path:
                for key in curve.keyframe_points:key.interpolation='LINEAR'
    scene.frame_set(1)

def fabric(mat):
    tr=mat.node_tree;n=tr.nodes;l=tr.links;b=n.get('Principled BSDF');tc=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(tc.outputs['Object'],sep.inputs[0]);noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=880;noise.inputs['Detail'].default_value=1.4;l.new(tc.outputs['Object'],noise.inputs[0]);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.00022;l.new(noise.outputs[0],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal']);b.inputs['Sheen Weight'].default_value=.21;b.inputs['Sheen Roughness'].default_value=.65

def clothing():
    rose=bpy.data.objects['Rose torso'];suit=bpy.data.objects['Rose suit'];m=suit.data.materials[0];fabric(m)
    if 'Jack suit' in bpy.data.objects:fabric(bpy.data.objects['Jack suit'].data.materials[0])
    for o in bpy.data.objects:
        if o.name.startswith(('High oval lace neckline','Collar point-lace edging','Small pearl collar clasp')):o.hide_render=True
    n=1.42995546;top=n-.005;old=m.node_tree.nodes
    for ramp in old:
        if ramp.type=='VALTORGB' and ramp.color_ramp.elements[0].color[0]>.4 and ramp.color_ramp.elements[1].color[0]>.75:
            ramp.color_ramp.elements[0].color=(.24,.175,.13,1);ramp.color_ramp.elements[1].color=(.39,.30,.22,1)
    ivory=groom.material('Antique oyster satin blouse',(.53,.405,.302),.57,.08);fabric(ivory)
    dark=groom.material('Midnight velvet collar',(.021,.030,.041),.66,.05);fabric(dark)
    silk=groom.material('Silk edge facing',(.193,.134,.077),.50);thread=groom.material('Sand silk topstitch',(.33,.249,.161),.59)
    # The inset runs under both lapels. Its neckline sits at the base of the throat.
    angles=np.arange(96)*math.tau/96;layers=[(-.011,.049,.054,-.021),(-.026,.054,.063,-.022),(-.045,.059,.074,-.023),(-.065,.064,.079,-.026),(-.089,.075,.087,-.032),(-.115,.086,.089,-.036),(-.141,.099,.091,-.040)]
    ps=[]
    for dz,w,d,cy in layers:
        z=n+dz+.010*(1-np.cos(angles));rad=1+.015*np.cos(18*angles)
        ps.extend(np.stack((w*np.sin(angles)*rad,cy-d*np.cos(angles)*rad,z),axis=1))
    faces=[(k*96+i,k*96+(i+1)%96,(k+1)*96+(i+1)%96,(k+1)*96+i) for k in range(len(layers)-1) for i in range(96)]
    shirt=groom.mesh('Rose | fitted silk throat inset',rose,np.asarray(ps).tolist(),faces,ivory);shirt.modifiers.new('Blouse surface','SUBSURF').levels=1
    rest=suit.data.shape_keys.reference_key
    jacket=BVHTree.FromPolygons([v.co for v in rest.data],[p.vertices[:] for p in suit.data.polygons]);lining=BVHTree.FromPolygons([v.co for v in shirt.data.vertices],[p.vertices[:] for p in shirt.data.polygons])
    for sign in (-1,1):
        pts=[]
        for t in np.linspace(0,1,22):
            for across in np.linspace(0,1,6):
                xx=sign*((1-t)*(.039+.047*across)+t*(.017+.035*across));zz=n+.004-.105*t-.010*across+.012*np.sin(t*math.pi)*across
                # The folded collar lies flush on the front of the blouse.
                surfaces=[tree.ray_cast(Vector((xx,-.4,zz)),Vector((0,1,0)),.48)[0] for tree in (jacket,lining)]
                front=[point.y for point in surfaces if point is not None and point.y<-.018]
                yy=(min(front) if front else -.050)-.0007-.0018*np.sin(math.pi*across)
                pts.append((xx,yy,zz))
        faces=[(i*6+j,(i+1)*6+j,(i+1)*6+j+1,i*6+j+1) for i in range(21) for j in range(5)];ob=groom.mesh('Rose | turned silk lapel',rose,pts,faces,dark);sub=ob.modifiers.new('Folded satin edge','SUBSURF');sub.levels=2;th=ob.modifiers.new('Cloth thickness','SOLIDIFY');th.thickness=.0012;curve_line('Rose | lapel edge cord',np.array(pts)[::6],.00055,silk,rose)
    # Use the actual rest jacket surface to set the small closures and seam.
    rest=suit.data.shape_keys.reference_key;tree=BVHTree.FromPolygons([v.co for v in rest.data],[p.vertices[:] for p in suit.data.polygons]);pearl=groom.material('Mother of pearl buttons',(.64,.49,.35),.28)
    for z in np.arange(n-.12,.99,-.043):
        hit=tree.ray_cast(Vector((0,-.40,z)),Vector((0,1,0)),.48)[0]
        if hit is None or hit.y>-.068:continue
        ob=character.orb('Rose | mother of pearl closure',(0,hit.y-.0023,z),(.0034,.0016,.0034),pearl,rose)
        for s in (-1,1):character.orb('Button threading',(s*.00085,hit.y-.00378,z),(.00028,.00037,.0003),silk,rose)
    scene=bpy.context.scene;scene.frame_set(scene.frame_start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--kind',choices=['bow','handoff'],required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);scene=bpy.context.scene;scene.frame_set(scene.frame_start)
    if a.kind=='handoff':
        import reorient_grip
        reorient_grip.solve(scene,character.P,HERE/'grip-orientation.json');wrist_handoff(scene)
    for name in (['Rose','Jack'] if a.kind=='bow' else ['Rose']):style_face(name);groom.groom(name)
    clothing();scene.frame_set(scene.frame_start);bpy.ops.file.pack_all();bpy.context.preferences.filepaths.save_version=0;a.out.parent.mkdir(parents=True,exist_ok=True);bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True)
if __name__=='__main__':main()
