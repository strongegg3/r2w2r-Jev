"""Author the reconstruction and the Cycles studio, in metres, then export to USD."""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from author_necklace import build_necklace


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def enable_cycles(scene):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            gpu = [d for d in prefs.devices if d.type == backend]
            if gpu:
                for device in prefs.devices:
                    device.use = device.type == backend
                scene.cycles.device = 'GPU'
                print('CYCLES_BACKEND', backend, [d.name for d in gpu], flush=True)
                break
        except TypeError:
            continue
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.adaptive_threshold = .012
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 12
    scene.cycles.glossy_bounces = 8
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 12
    scene.render.film_transparent = False
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.view_settings.view_transform = 'AgX'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_depth = '8'


def studio_sky(scene):
    # Linear HDR reflection rig. The bright strips act as large softboxes seen by individual facets.
    w, h = 1024, 512
    u, v = np.meshgrid((np.arange(w)+.5)/w, (np.arange(h)+.5)/h)
    az, el = (u-.5)*360, (v-.5)*180
    env = np.zeros((h,w,4), dtype=np.float32)
    env[:,:,:3] = [.035,.043,.063]
    env[:,:,3] = 1.
    boxes = [(-55,32,30,17, [4.6,4.9,5.6]), (38,25,7,40,[6.5,6.5,6.2]),
             (90,54,45,5,[2.4,3.5,4.6]), (170,2,30,12,[1.8,2.0,2.5]),
             (-126,-5,9,21,[3.8,4.0,4.8]), (19,-32,26,9,[1.6,1.55,1.45])]
    for cx,cy,rx,ry,rgb in boxes:
        dx = np.abs((az-cx+180)%360-180)/rx
        dy = np.abs(el-cy)/ry
        gain = np.clip((1-np.maximum(dx,dy))/.32,0,1)
        gain *= .30 + .70*np.clip(.5+(el-cy)/(2*ry),0,1)
        env[:,:,:3] += gain[:,:,None]*np.array(rgb, dtype=np.float32)
    im = bpy.data.images.new('Jeweller softbox panorama',width=w,height=h,float_buffer=True)
    im.pixels.foreach_set(env.ravel())
    im.pack()
    world = bpy.data.worlds.new('Optical studio')
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    tex = tree.nodes.new('ShaderNodeTexEnvironment')
    tex.image = im
    tree.links.new(tex.outputs[0], tree.nodes['Background'].inputs[0])
    tree.nodes['Background'].inputs[1].default_value = .7


def softbox(name, pos, target, size, height, power, color):
    data = bpy.data.lights.new(name, 'AREA')
    data.shape, data.size, data.size_y = 'RECTANGLE', size, height
    data.energy, data.color = power, color
    light = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(light)
    light.location = pos
    aim(light,target)
    return light


def backdrop(scene):
    # An emission backdrop, invisible to glossy/transmission rays, preserves studio lighting on the gems.
    bpy.ops.mesh.primitive_plane_add(size=2., location=(0,.48,.08), rotation=(math.pi/2,0,0))
    obj = bpy.context.object
    obj.name = 'Midnight seamless'
    obj.visible_glossy = obj.visible_transmission = obj.visible_shadow = obj.visible_diffuse = False
    mat = bpy.data.materials.new('Midnight gradient')
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out, em = nodes.new('ShaderNodeOutputMaterial'), nodes.new('ShaderNodeEmission')
    tex, dist, ramp = nodes.new('ShaderNodeTexCoord'), nodes.new('ShaderNodeVectorMath'), nodes.new('ShaderNodeValToRGB')
    dist.operation, dist.inputs[1].default_value = 'DISTANCE', (.55,.535,0.)
    links.new(tex.outputs['UV'], dist.inputs[0])
    for index,(loc,rgb) in enumerate([(0.,(.052,.087,.125)),(.14,(.016,.035,.060)),(.38,(.0025,.006,.014))]):
        element = ramp.color_ramp.elements[index] if index < 2 else ramp.color_ramp.elements.new(loc)
        element.position, element.color = loc, (*rgb,1)
    links.new(dist.outputs['Value'],ramp.inputs[0])
    links.new(ramp.outputs[0],em.inputs[0])
    links.new(em.outputs[0],out.inputs['Surface'])
    obj.data.materials.append(mat)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = 'METRIC', 1.
    asset = build_necklace()
    bpy.context.view_layer.update()
    roots = [asset['pendant'], *asset['links']]
    names = [obj.name for obj in roots]
    assert names == ['Pendant'] + [f'Link_{i:03d}' for i in range(84)], names
    for directory in ('asset','sim','frames','delivery'):
        (ROOT/directory).mkdir(exist_ok=True)
    rest = {'names':names,'matrix_world':[[list(row) for row in obj.matrix_world] for obj in roots],
            'pitch_m':float(asset['pitch_m']),'bail_m':list(asset['bail_m'])}
    for k in ('joint_world_m','pendant_attachment_local_m','centers_m','pendant_gem_size_m','pendant_halo_size_m','max_setting_width_m','setting_depth_m'):
        if k in asset:
            rest[k] = np.asarray(asset[k]).tolist()
    (ROOT/'sim/rest.json').write_text(json.dumps(rest),encoding='utf8')
    # Save physical-rest geometry without studio lights or background in the interchange file.
    bpy.ops.wm.usd_export(filepath=str(ROOT/'asset/necklace.usdc'), export_animation=False,
                          export_materials=True, generate_preview_surface=True, export_textures=True)
    enable_cycles(scene)
    studio_sky(scene)
    backdrop(scene)
    softbox('Left silk',(-.09,-.13,.12),(0,0,.024),.039,.10,.30,(.90,.93,1.))
    softbox('Rim strip',(.07,.024,.09),(0,0,.018),.008,.10,.38,(.75,.87,1.))
    softbox('Warm white',(.08,-.085,.039),(0,0,.015),.016,.055,.20,(1.,.77,.54))
    softbox('High strip',(-.008,-.06,.22),(0,0,.045),.12,.022,.50,(.91,.94,1.))
    softbox('Low ribbon',(-.014,-.065,-.055),(0,0,0),.043,.009,.060,(.60,.77,1.))
    cam = bpy.data.objects.new('Portrait camera',bpy.data.cameras.new('Portrait optics'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens, cam.data.clip_start, cam.data.clip_end = 65., .002, 8.
    cam.location = (.019,-.175,.023)
    aim(cam,(0,0,.008))
    scene.render.filepath = '//preview.png'
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'asset/Heart_of_the_Ocean.blend'),compress=True)


if __name__ == '__main__':
    main()
