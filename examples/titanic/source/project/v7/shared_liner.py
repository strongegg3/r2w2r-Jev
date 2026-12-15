"""Register the actual hull from the exterior take under the close-up deck sets."""
from math import radians
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


SHIP_PARTS = {
    'Brightwork', 'Bronze hardware', 'Buff funnel casing', 'Canvas covers',
    'Dark glazing', 'Funnel caps', 'Gold sheer stripe', 'Hull enamel',
    'Iron standing rigging', 'Ivory deckhouses', 'Lifeboat shell', 'Lower hull',
    'Open promenade shade', 'Painted rail stanchions', 'Port name', 'Shell plate seams',
    'Starboard name', 'Stateroom lamp 0', 'Stateroom lamp 1', 'Stateroom lamp 2',
    'Stateroom lamp 3', 'Teak decking',
}


def stage_foredeck(shot, scene):
    source=Path(__file__).resolve().parents[2]/'scenes/Ship/Atlantic_Wake.blend'
    with bpy.data.libraries.load(str(source), link=False) as (available, append):
        append.objects=[n for n in available.objects if n.split('.')[0] in SHIP_PARTS]
    if len(append.objects)<28:raise ValueError('The exterior liner asset is incomplete')
    col=bpy.data.collections.new('RMS Titanic | exterior ship geometry')
    scene.collection.children.link(col)
    base=bpy.data.objects.new('Ship coordinate registration | '+shot,None)
    col.objects.link(base)
    # On the forecastle, metres forward of amidships. The handover plays on the
    # port side, with the sea to camera left. Both sets share the hull's real scale.
    if shot=='bow':
        station,transverse,deck_height,azimuth=-132.5,0.,-.20,90
    elif shot=='handoff':
        station,transverse,deck_height,azimuth=-117.,-2.23,-.105,-90
    else:raise ValueError(shot)
    sheer=8.32+4.52*((-station-78)/56.5)**1.62
    rot=Matrix.Rotation(radians(azimuth),4,'Z')
    base.matrix_world=Matrix.Translation(Vector((0.,0.,deck_height)))@rot@Matrix.Translation(Vector((-station,-transverse,-sheer)))
    base['source_shot']='Atlantic_crossing.blend'
    base['forecastle_station_m']=station
    mats=set()
    for ob in append.objects:
        col.objects.link(ob)
        local=ob.matrix_basis.copy()
        ob.parent=base
        ob.matrix_parent_inverse=Matrix.Identity(4)
        ob.matrix_basis=local
        mats.update(s.material for s in ob.material_slots if s.material)
        if shot=='handoff':
            ob.hide_render=False;ob.keyframe_insert(data_path='hide_render',frame=1);ob.keyframe_insert(data_path='hide_render',frame=80)
            ob.hide_render=True;ob.keyframe_insert(data_path='hide_render',frame=81)
    if shot=='handoff':
        for mat in mats:
            nt=mat.node_tree
            if not nt:continue
            out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
            sock=out.inputs['Surface']
            if not sock.is_linked:continue
            surf=sock.links[0].from_socket
            nt.links.remove(sock.links[0])
            mix=nt.nodes.new('ShaderNodeMixShader');clear=nt.nodes.new('ShaderNodeBsdfTransparent')
            nt.links.new(surf,mix.inputs[1]);nt.links.new(clear.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],sock)
            for f,v in ((1,0.),(62,0.),(73,.35),(80,1.)):
                mix.inputs[0].default_value=v;mix.inputs[0].keyframe_insert('default_value',frame=f)
    return base
