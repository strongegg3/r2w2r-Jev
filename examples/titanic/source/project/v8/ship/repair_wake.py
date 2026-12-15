"""Register the wave-making hull and moving whitewater to the measured ship trajectory."""
import json
from pathlib import Path

import bpy
import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FPS = 24
FRAMES = 96
SPEED = 8.60
# Long-crested crossed Atlantic swell. Positions are evaluated in world metres.
MODES = (
    (.24, .056, .094, 1.8), (.18, .09, -.048, .25),
    (.11, .099, .16, 2.2), (.085, .202, -.135, 1.32),
    (.043, .33, .17, 3.55), (.023, .57, -.22, .18),
)


def sea_height(x, y, t, ship_x):
    z = np.zeros_like(x)
    for amp, kx, ky, phase in MODES:
        omega = np.sqrt(9.81 * np.hypot(kx, ky))
        z += amp * np.sin(kx * (x + ship_x) + ky * y - omega * t + phase)
    # s grows aft from the stem. The pressure crest stays against the hull
    # while whitewater shed from it moves downstream through the crest.
    s = x + 134.1
    yabs = np.abs(y)
    hull = np.interp(x, [-134.5,-125,-105,-72,-45,45,83,115,134.5],
                     [0,2.65,8.15,13.12,14.1,14.1,12.86,8.72,0])
    on = np.clip((s + 1.15) / 3.2, 0., 1.)
    q = np.maximum(s, 0.)
    sheet = on * np.exp(-((yabs-hull-.90)/2.25)**2 - q / 102.)
    rail = yabs - .255*q
    diverging = on*np.exp(-q/138.)
    ridge = np.exp(-((rail-.65)/2.35)**2)
    z += .85*sheet + .66*diverging*(ridge-.48*np.exp(-((rail-4.8)/2.7)**2)
                                      + .28*np.exp(-((rail-9.55)/3.05)**2))
    prop = np.maximum(x-128.,0.)
    stern = np.clip(prop/6.,0.,1.) * np.exp(-prop/138.-(y/(4.4+.12*prop))**2)
    z += stern*(.14+.12*np.sin(.48*(prop-.72*SPEED*t)))
    foam = np.clip(1.35*sheet + .90*diverging*ridge + .78*stern, 0., 1.)
    return z.astype('f4'), foam.astype('f4')


def linear_animation(block):
    if not block.animation_data or not block.animation_data.action:
        return
    for curve in block.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation='LINEAR'


def water_material(sea, ship_x):
    tree=sea.data.materials[0].node_tree
    nodes, link = tree.nodes, tree.links.new
    pos=nodes.new('ShaderNodeTexCoord')
    def coordinates(label, origin0, origin1, anisotropy):
        offset=nodes.new('ShaderNodeVectorMath');offset.operation='ADD';offset.label=label
        link(pos.outputs['Object'],offset.inputs[0])
        for f,xyz in [(1,origin0),(FRAMES,origin1)]:
            offset.inputs[1].default_value=xyz
            offset.inputs[1].keyframe_insert('default_value',frame=f)
        scale=nodes.new('ShaderNodeVectorMath');scale.operation='MULTIPLY'
        scale.inputs[1].default_value=anisotropy;link(offset.outputs[0],scale.inputs[0])
        return scale.outputs[0]
    last=(FRAMES-1)/FPS
    normal_coords=coordinates('Wind ripples in world space', (float(ship_x[0]),0.,0.),
                    (float(ship_x[-1])-.55*last,-.18*last,0.),(.80,1.52,.16))
    foam_coords=coordinates('Breaking foam advected aft', (0.,0.,0.),(-.78*SPEED*last,0.,0.),
                            (.42,1.05,.17))
    def noise(coords,scale,detail):
        n=nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale
        n.inputs['Detail'].default_value=detail;n.inputs['Roughness'].default_value=.59
        link(coords,n.inputs['Vector']);return n.outputs['Fac']
    bump=next(n for n in nodes if n.type=='BUMP')
    bump.inputs['Strength'].default_value=.42;bump.inputs['Distance'].default_value=.14
    link(noise(normal_coords,2.35,3.5),bump.inputs['Height'])
    breakup=next(n for n in nodes if n.type=='VALTORGB')
    small=noise(foam_coords,2.6,3.1);large=noise(foam_coords,.53,2.5)
    mix=nodes.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.46
    link(small,mix.inputs[1]);link(large,mix.inputs[2]);link(mix.outputs[0],breakup.inputs['Fac'])
    breakup.color_ramp.elements[0].position=.32;breakup.color_ramp.elements[1].position=.62
    linear_animation(tree)


def main():
    scene=bpy.context.scene;sea=scene.objects['Atlantic_Wave_Field'];ship=scene.objects['RMS_Titanic']
    old=[];positions=[]
    for f in range(1,FRAMES+1):
        scene.frame_set(f);positions.append(float(ship.matrix_world.translation.x))
        old.append(float(sea.matrix_world.translation.x)-positions[-1])
    positions=np.asarray(positions)
    source=np.load(ROOT.parent/'scenes/Ship/ship-motion.npz')['xyz_m'][:,0]
    if not np.allclose(source,positions,atol=1.e-5):
        raise ValueError('Ship playback differs from the native trajectory')
    sea.animation_data_clear()
    for f,p in enumerate(positions,1):
        sea.location.x=float(p);sea.keyframe_insert('location',frame=f)
    linear_animation(sea)
    mesh=sea.data;keys=mesh.shape_keys.key_blocks;points=np.zeros((len(mesh.vertices),3),'f4')
    keys[0].data.foreach_get('co',points.ravel())
    x,y=points[:,0].copy(),points[:,1].copy()
    z,foam=sea_height(x,y,0.,positions[0]);points[:,2]=z
    keys[0].data.foreach_set('co',points.ravel());mesh.vertices.foreach_set('co',points.ravel())
    mesh.attributes['Spindrift'].data.foreach_set('value',foam)
    for key in list(keys)[1:]:
        tick=int(key.name.split('_')[-1]);points[:,2]=sea_height(x,y,tick/FPS,positions[tick])[0]
        key.data.foreach_set('co',points.ravel())
    linear_animation(mesh.shape_keys)
    water_material(sea,positions)
    errors=[]
    for f in range(1,FRAMES+1):
        scene.frame_set(f)
        errors.append(float(sea.matrix_world.translation.x-ship.matrix_world.translation.x))
    if np.max(np.abs(errors))>1e-4:raise ValueError('Wake no longer tracks the hull')
    # The packed base project has two cameras. Save the medium explicitly with
    # portable local smoke paths so an edit can reopen independently of v7.
    import shutil
    for vol in bpy.data.volumes:
        if not vol.users:continue
        src=Path(bpy.path.abspath(vol.filepath))
        dst=OUT/'exhaust';dst.mkdir(exist_ok=True)
        for cache in src.parent.glob('Boiler_*.vdb'):
            if not (dst/cache.name).exists():shutil.copy2(cache,dst/cache.name)
        vol.filepath=str(dst/src.name)
    scene.frame_set(1)
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'Atlantic_Wake.blend'),compress=True)
    bpy.ops.file.make_paths_relative();bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath,compress=True)
    report={'source_ship':'120 Hz Isaac Sim 5.1 PhysX trajectory, 24 fps exposures',
            'before_wake_origin_minus_hull_x_m':old,'after_wake_origin_minus_hull_x_m':errors,
            'ship_travel_m':float(positions[0]-positions[-1]),'foam_material_aft_m_s':.78*SPEED,
            'largest_old_registration_error_m':float(np.max(np.abs(old))),
            'largest_new_registration_error_m':float(np.max(np.abs(errors))),
            'new_wake':'Ship-registered pressure crest, downstream-advection foam shader, inertial wind waves; analytic reconstruction.'}
    (OUT/'wake-check.json').write_text(json.dumps(report,indent=2))
    print('WAKE',report['largest_old_registration_error_m'],report['largest_new_registration_error_m'],flush=True)


if __name__=='__main__':main()
