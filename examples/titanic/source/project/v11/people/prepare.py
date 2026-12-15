"""Finish Rose's costume lighting and stage the robot's turn past the bow."""
from pathlib import Path
import argparse
import math
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector


def limit_stitch_to_bodice(suit):
    cloth=suit.data.materials[0]
    tree=cloth.node_tree
    bitmap=next(n for n in tree.nodes if n.type=='TEX_IMAGE' and n.image and 'seam' in n.image.name.lower())
    bitmap.extension='CLIP'
    # The original x/z projection wrapped its dart mask over the arms and back.
    # Bind this pattern to the front panel once, in its undeformed sewing pose.
    rest=np.asarray([v.co[:] for v in suit.data.shape_keys.reference_key.data])
    x,y,z=rest.T
    def soften(a):
        a=np.clip(a,0.,1.);return a*a*(3-2*a)
    weight=soften((.148-abs(x))/.032)*soften((-.035-y)/.028)*soften((1.312-z)/.045)
    a=suit.data.attributes.new('Front panel stitch allowance','FLOAT','POINT')
    a.data.foreach_set('value',weight.astype('f4'))
    attr=tree.nodes.new('ShaderNodeAttribute')
    attr.attribute_name=a.name
    limit=tree.nodes.new('ShaderNodeMath')
    limit.operation='MULTIPLY'
    paths=[k.to_socket for k in bitmap.outputs['Color'].links]
    tree.links.new(bitmap.outputs['Color'],limit.inputs[0])
    tree.links.new(attr.outputs['Fac'],limit.inputs[1])
    for dest in paths:tree.links.new(limit.outputs['Value'],dest)


def light_necklace(scene):
    light=bpy.data.objects['Sky slit | jewel edge']
    receiver=bpy.data.collections.new('Reflection strip receivers | Ocean necklace')
    # A light-link receiver collection need not be part of the visible scene.
    # Both the pendant and the original chain use the same jewellery materials.
    for o in scene.objects:
        if o.type=='MESH' and any(m and m.name.startswith('J •') for m in o.data.materials):
            receiver.objects.link(o)
    if len(receiver.objects)<80:
        raise ValueError(f'Jewellery receivers missing: {len(receiver.objects)}')
    light.light_linking.receiver_collection=receiver


def teak_surface(mat):
    tree=mat.node_tree
    bs=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    n,l=tree.nodes,tree.links
    pos=n.new('ShaderNodeNewGeometry').outputs['Position']
    split=n.new('ShaderNodeSeparateXYZ');l.new(pos,split.inputs[0])
    def mathnode(op,a,b=None):
        node=n.new('ShaderNodeMath');node.operation=op
        for i,v in enumerate((a,b)):
            if v is None:continue
            if isinstance(v,(int,float)):node.inputs[i].default_value=v
            else:l.new(v,node.inputs[i])
        return node.outputs[0]
    band=mathnode('MULTIPLY',split.outputs['X'],8.0)
    cycle=mathnode('FRACT',band)
    edge=mathnode('ABSOLUTE',mathnode('SUBTRACT',cycle,.5))
    ramp=n.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.478;ramp.color_ramp.elements[0].color=(0,0,0,1)
    ramp.color_ramp.elements[1].position=.498;ramp.color_ramp.elements[1].color=(1,1,1,1)
    l.new(edge,ramp.inputs[0])
    v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';l.new(pos,v.inputs[0]);v.inputs[1].default_value=(105,3.4,9)
    noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.2;noise.inputs['Detail'].default_value=2.5;l.new(v.outputs[0],noise.inputs[0])
    wood=n.new('ShaderNodeValToRGB');wood.color_ramp.elements[0].color=(.123,.066,.033,1);wood.color_ramp.elements[1].color=(.36,.204,.102,1);l.new(noise.outputs['Fac'],wood.inputs[0])
    mul=n.new('ShaderNodeMixRGB');l.new(ramp.outputs[0],mul.inputs[0]);l.new(wood.outputs[0],mul.inputs[1]);mul.inputs[2].default_value=(.058,.038,.025,1);l.new(mul.outputs[0],bs.inputs['Base Color'])
    bump=n.new('ShaderNodeBump');bump.invert=True;bump.inputs['Strength'].default_value=.20;bump.inputs['Distance'].default_value=.0014;l.new(ramp.outputs[0],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal']);bs.inputs['Roughness'].default_value=.67


def contact_stage(scene):
    # The stern and superstructure are far behind the gangway used in this shot.
    # Retain only the fixed bow set on its landward side of the landing.
    scene.frame_set(1)
    root=next(o for o in scene.objects if o.name.startswith('Ship coordinate registration'))
    world_plane=Vector((.15,1.,0)).normalized()
    plane_origin=Vector((0,.86,0))
    deck_rim=[]
    rail_tips=[]
    for ob in tuple(root.children):
        if ob.type!='MESH':continue
        if ob.animation_data:ob.animation_data_clear()
        ob.hide_render=False
        bm=bmesh.new();bm.from_mesh(ob.data)
        local_normal=(ob.matrix_world.to_3x3().transposed()@world_plane).normalized()
        point=ob.matrix_world.inverted()@plane_origin
        cut=bmesh.ops.bisect_plane(bm,geom=[*bm.verts,*bm.edges,*bm.faces],plane_co=point,
                               plane_no=local_normal,dist=.0002,clear_inner=True)
        if not bm.faces:ob.hide_render=True
        else:
            # At the floating landing the foreground deck meets the native pier
            # at its actual freeboard. Maintain the rail height above the planks.
            # The farther part keeps the original liner's rising sheer.
            station=float(root['forecastle_station_m'])
            def sheer(x):
                return 8.32+4.52*(max(0.,-x-78)/56.5)**1.62
            inverse=ob.matrix_world.inverted()
            for v in bm.verts:
                xyz=ob.matrix_world@v.co
                old=-.105+sheer(station-xyz.y)-sheer(station)
                gap=.068-old
                # Smooth positive part, so intersecting sea cannot appear on deck.
                dz=.5*(gap+math.sqrt(gap*gap+.015**2))
                xyz.z+=dz
                v.co=inverse@xyz
            bm.to_mesh(ob.data)
            for item in cut['geom_cut']:
                if not isinstance(item,bmesh.types.BMEdge) or not item.is_valid:continue
                q=[ob.matrix_world@v.co for v in item.verts]
                if ob.name.startswith('Teak decking') and min(v.z for v in q)>.03 and max(v.z for v in q)<.16:
                    deck_rim.append(q)
                if ob.name.startswith('Brightwork') and min(v.z for v in q)>.60 and max(v.z for v in q)<1.37:
                    rail_tips+=q
        bm.free()
    # Give the dockside cut a solid fascia. An open edge would read as a paper sheet.
    if deck_rim:
        vs=[];faces=[]
        for a,b in deck_rim:
            if (a-b).length<.015:continue
            i=len(vs);vs.extend([a,b,b-Vector((0,0,.185)),a-Vector((0,0,.185))]);faces.append((i,i+1,i+2,i+3))
        me=bpy.data.meshes.new('Timber grain across the head of the gangway');me.from_pydata(vs,[],faces);me.update()
        cap=bpy.data.objects.new('Forecastle | solid edge plank',me);scene.collection.objects.link(cap);me.materials.append(bpy.data.materials['Brightwork'])
    if rail_tips:
        for side in (-1,1):
            part=[q for q in rail_tips if q.x*side>3]
            if not part:continue
            high=max(q.z for q in part)
            tip=sum((q for q in part if q.z>high-.025),Vector((0,0,0)))/sum(q.z>high-.025 for q in part)
            bottom=.068;length=high-bottom
            bpy.ops.mesh.primitive_cylinder_add(vertices=20,radius=.020,depth=length,location=(tip.x,tip.y,bottom+length/2))
            post=bpy.context.object;post.name='Forecastle | terminal rail stanchion';post.data.materials.append(bpy.data.materials['Painted rail stanchions'])
            for f in post.data.polygons:f.use_smooth=len(f.vertices)==4
    # The handoff and the release share the working platform under the robot.
    # The separate rails added for the former transparent transition are redundant.
    for ob in scene.objects:
        if ob.name.startswith('Deck |'):
            if ob.animation_data:ob.animation_data_clear()
            ob.hide_render=True
    for m in {m for ob in root.children if ob.type=='MESH' for m in ob.data.materials if m}:
        tree=m.node_tree
        if not tree:continue
        out=next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
        surface=out.inputs['Surface']
        if not surface.links:continue
        mix=surface.links[0].from_node
        if mix.type=='MIX_SHADER' and mix.inputs[2].links and mix.inputs[2].links[0].from_node.type=='BSDF_TRANSPARENT':
            shader=mix.inputs[1].links[0].from_socket
            tree.links.new(shader,surface)
    teak_surface(bpy.data.materials['Teak decking'])
    # A solid boarding landing spans the gap under the donor's entire walking
    # path. Its outer tip tucks under the end of the robot's existing boards.
    plan=[(.012,-.061),(2.28,-.073),(2.28,.90),(.012,.913)]
    upper=.078
    pts=[(x,y,z) for z in (upper-.145,upper) for x,y in plan]
    faces=[(0,3,2,1),(4,5,6,7),*((j,(j+1)%4,4+(j+1)%4,4+j) for j in range(4))]
    me=bpy.data.meshes.new('Planed cross-boarding deck')
    me.from_pydata(pts,[],faces);me.update()
    ob=bpy.data.objects.new('Forecastle | boarding landing',me)
    scene.collection.objects.link(ob);me.materials.append(bpy.data.materials['Teak decking'])
    me.materials.append(bpy.data.materials['Brightwork'])
    for f in me.polygons:
        if f.index!=1:f.material_index=1
    rounding=ob.modifiers.new('Sand the edge of the landing','BEVEL')
    rounding.width=.004;rounding.segments=3
    smoothing=ob.modifiers.new('Board face normals','WEIGHTED_NORMAL')
    ocean=bpy.data.objects['Sea | small wind ripples']
    if ocean.animation_data:ocean.animation_data_clear()
    ocean.location.z=0.


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--handoff',action='store_true')
    a=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    limit_stitch_to_bodice(bpy.data.objects['Rose suit'])
    if a.handoff:
        light_necklace(scene)
        contact_stage(scene)
    else:
        for o in scene.objects:
            if o.type=='CAMERA' and o.name.startswith('Bow camera'):
                o.data.dof.aperture_fstop=16.
    scene.frame_set(1)
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True)


if __name__=='__main__':main()
