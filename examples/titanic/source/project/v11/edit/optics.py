"""Photograph the waterline and upper water column with the registered camera."""
import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'v9/surface'), str(ROOT/'v9/water')]
import retake
import shoot_take


def ramp(x):
    t = np.clip(x, 0., 1.)
    return float(t*t*(3.-2.*t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--frames',required=True)
    ap.add_argument('--look',default='final')
    ap.add_argument('--width',type=int,default=1080)
    ap.add_argument('--height',type=int,default=1350)
    ap.add_argument('--samples',type=int,default=48)
    ap.add_argument('--cpu',action='store_true')
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
    a.optics_test='final'
    a.plan=ROOT/'v9/water/take.json'
    indices=set()
    for part in a.frames.split(','):
        fields=[int(i) for i in part.split(':')]
        indices.update(range(fields[0],fields[-1]+1))
    frames=iter(i for i in sorted(indices) if not (a.out/f'frame_{i:04d}.png').exists())
    scene=bpy.context.scene
    shoot_take.expanded_surface=retake.optical_surface
    base=shoot_take.take.film.base
    position=base.position_jewellery
    extra=[]
    sun_state=[]
    pier_light=[]
    dome_factor=[]
    def prepare(objects,xyz,quat):
        position(objects,xyz,quat)
        frame=next(frames)
        if a.look.startswith('no-'):
            group=a.look[3:]
            for lamp in scene.objects:
                if lamp.type!='LIGHT':continue
                if ((group=='rim' and lamp.name.startswith('Native')) or
                    (group=='sun' and lamp.data.type=='SUN') or
                    (group=='area' and lamp.data.type=='AREA')):
                    lamp.hide_render=True
            if group=='world':
                scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=0
            return
        if a.look=='control':
            return
        sun=bpy.data.objects['High overcast sun']
        if not sun_state:
            rec=bpy.data.collections.new('Opaque subjects under maritime daylight')
            for ob in scene.objects:
                if ob.type in ('MESH','CURVE','SURFACE') and not ob.hide_render and ob.name not in (
                      'Measured contact patch continuously joined to open sea','Measured refill and advected cavities'):
                    rec.objects.link(ob)
            twin=bpy.data.objects.new('Direct sun on opaque subjects',sun.data.copy())
            scene.collection.objects.link(twin)
            twin.matrix_world=sun.matrix_world.copy()
            twin.light_linking.receiver_collection=rec
            sun_state.extend((sun.data.energy,twin))
        wet=ramp((frame-362)/14.)*(1-ramp((frame-426)/17.))
        sun.data.energy=sun_state[0]*(1-wet)
        sun_state[1].data.energy=sun_state[0]*wet
        # Ocean highlights now use the measured maritime HDR sky. The studio
        # sun still provides the original direction and exposure on the CAD.
        marine=bpy.data.objects['Sea | small wind ripples'].data.materials[0]
        # Identify the camera housing gate, the other distance gate is fixed in world space.
        port=next(node for node in marine.node_tree.nodes if node.type=='MAP_RANGE' and
                  node.inputs['Value'].is_linked and node.inputs['Value'].links[0].from_node.type=='MATH')
        size={'dome':.105,'domewide':.135,'corrected':.105,'matched':.105,'release':.105}.get(a.look,.0755)
        port.inputs['From Min'].default_value=size-.0012
        port.inputs['From Max'].default_value=size+.0012
        if a.look in ('corrected','matched','release'):
            # The apparent bend of the waterline seen *through the housing* is
            # lower than at a bare flat interface. Correct the primary ray only;
            # the fluid, droplets, bubble walls and secondary rays retain their IOR.
            nt=marine.node_tree
            if not dome_factor:
                cam=next(n for n in nt.nodes if n.type=='CAMERA')
                lp=next(n for n in nt.nodes if n.type=='LIGHT_PATH')
                near=nt.nodes.new('ShaderNodeMapRange')
                near.clamp=True
                near.interpolation_type='SMOOTHERSTEP'
                near.inputs['From Min'].default_value=.22
                near.inputs['From Max'].default_value=.48
                near.inputs['To Min'].default_value=1.
                near.inputs['To Max'].default_value=0.
                nt.links.new(cam.outputs['View Distance'],near.inputs['Value'])
                primary=nt.nodes.new('ShaderNodeMath');primary.operation='MULTIPLY'
                nt.links.new(lp.outputs['Is Camera Ray'],primary.inputs[0])
                nt.links.new(near.outputs[0],primary.inputs[1])
                gain=nt.nodes.new('ShaderNodeMath');gain.operation='MULTIPLY'
                nt.links.new(primary.outputs[0],gain.inputs[0])
                effective=nt.nodes.new('ShaderNodeMath');effective.operation='SUBTRACT'
                effective.inputs[0].default_value=1.333
                nt.links.new(gain.outputs[0],effective.inputs[1])
                glass=next(n for n in nt.nodes if n.type=='BSDF_GLASS')
                if a.look=='release':
                    # Compensating the lens should not wash out the physical
                    # Fresnel reflection of the wave or the thin liquid crowns.
                    targets=[link.to_socket for link in list(glass.outputs[0].links)]
                    refract=nt.nodes.new('ShaderNodeBsdfRefraction')
                    refract.inputs['Color'].default_value=glass.inputs['Color'].default_value
                    refract.inputs['Roughness'].default_value=.014
                    nt.links.new(effective.outputs[0],refract.inputs['IOR'])
                    gloss=nt.nodes.new('ShaderNodeBsdfGlossy')
                    gloss.inputs['Roughness'].default_value=.014
                    fr=nt.nodes.new('ShaderNodeFresnel')
                    fr.inputs['IOR'].default_value=1.333
                    split=nt.nodes.new('ShaderNodeMixShader')
                    nt.links.new(fr.outputs[0],split.inputs[0])
                    nt.links.new(refract.outputs[0],split.inputs[1])
                    nt.links.new(gloss.outputs[0],split.inputs[2])
                    housing=nt.nodes.new('ShaderNodeMixShader')
                    active=nt.nodes.new('ShaderNodeMath');active.operation='MULTIPLY'
                    nt.links.new(primary.outputs[0],active.inputs[0])
                    nt.links.new(active.outputs[0],housing.inputs[0])
                    nt.links.new(glass.outputs[0],housing.inputs[1])
                    nt.links.new(split.outputs[0],housing.inputs[2])
                    for sock in targets:nt.links.new(housing.outputs[0],sock)
                    dome_factor.append(active)
                else:
                    nt.links.new(effective.outputs[0],glass.inputs['IOR'])
                dome_factor.append(gain)
            compensation=.315 if a.look in ('matched','release') else .23
            amount=ramp((frame-369)/12.)*(1-ramp((frame-392)/9.))
            dome_factor[-1].inputs[1].default_value=compensation*amount
            if a.look=='release':
                dome_factor[0].inputs[1].default_value=amount
        # Keep the CAD visible against the weakly-lit water without illuminating
        # the actual free surface, bubbles or quay with a studio reflection.
        receiver=bpy.data.collections['Submerged CAD receiving fill']
        factor=.78*ramp((frame-375)/27.)*(1-ramp((frame-424)/26.))
        if not extra:
            for name,size,power,tint,offset in [
                ('Diffuse sky reflected by silver',(.26,.34),.70,(.75,.89,1.),(-.17,.10,.25)),
                ('Cold light through the sapphire',(.13,.23),.52,(.71,.86,1.),(.12,.22,.10))]:
                light=base.panel_light(name,xyz[0]+offset,xyz[0],*size,power,tint)
                light.data.shape='ELLIPSE'
                light.light_linking.receiver_collection=receiver
                extra.append((light,power,np.array(offset)))
        for light,power,offset in extra:
            light.location=xyz[0]+offset
            light.rotation_euler=Vector(-offset).to_track_quat('-Z','Y').to_euler()
            light.data.energy=factor*power
        if not pier_light:
            quay=bpy.data.collections.new('Submerged rubber and wood')
            for ob in scene.objects:
                if ob.name.startswith('Pier /') and ob.type=='MESH':
                    quay.objects.link(ob)
            light=base.panel_light('Bounce from the ocean onto the pontoon',(.32,.14,-.34),
                                   (-.22,.05,-.09),.9,.65,1.6,(.50,.76,.83))
            light.data.shape='ELLIPSE'
            light.light_linking.receiver_collection=quay
            pier_light.append(light)
        pier_light[0].data.energy=1.6*ramp((frame-397)/20.)*(1-ramp((frame-454)/22.))
    base.position_jewellery=prepare
    shoot_take.main(a)


if __name__=='__main__':
    main()
