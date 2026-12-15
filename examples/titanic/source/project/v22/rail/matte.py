"""Render just the new rail on transparent film. All original objects occlude it.

Inputs are a native bow scene and a collection of additions. The beauty and its
antialiased coverage are written together as straight-alpha RGBA PNGs. The flag
--device CPU (default) is suitable for a proof; OPTIX uses a compatible NVIDIA GPU.
"""
import argparse
from pathlib import Path
import sys

import bpy


def holdout_for_camera(material):
    """Keep original indirect light paths, transparent hair cards and surface coverage."""
    if not material.use_nodes:
        material.use_nodes = True
    tree = material.node_tree
    surfaces = [node for node in tree.nodes if (node.type.startswith('BSDF_') and
                node.type != 'BSDF_TRANSPARENT') or node.type in {'EMISSION', 'SUBSURFACE_SCATTERING'}]
    ray = tree.nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray']
    cut = tree.nodes.new('ShaderNodeHoldout').outputs[0]
    for node in surfaces:
        output = node.outputs[0]
        destinations = [link.to_socket for link in output.links]
        if not destinations:
            continue
        camera = cut
        opacity = node.inputs.get('Alpha')
        if opacity is not None and (opacity.is_linked or opacity.default_value != 1):
            # For cards whose alpha goes directly into the Principled closure,
            # preserve the hole between hairs, including filtered texture alpha.
            mask = tree.nodes.new('ShaderNodeMixShader')
            if opacity.is_linked:
                tree.links.new(opacity.links[0].from_socket, mask.inputs[0])
            else:
                mask.inputs[0].default_value = opacity.default_value
            tree.links.new(tree.nodes.new('ShaderNodeBsdfTransparent').outputs[0], mask.inputs[1])
            tree.links.new(cut, mask.inputs[2])
            camera = mask.outputs[0]
        mix = tree.nodes.new('ShaderNodeMixShader')
        tree.links.new(ray, mix.inputs[0])
        tree.links.new(output, mix.inputs[1])
        tree.links.new(camera, mix.inputs[2])
        for dest in destinations:
            tree.links.new(mix.outputs[0], dest)


def configure(scene, additions, device, samples, width):
    old_materials = set()
    for ob in scene.objects:
        if ob in additions or ob.type not in {'MESH','CURVE','FONT','SURFACE','META'}:
            continue
        if not ob.material_slots and not ob.hide_render:
            ob.is_holdout = True
        old_materials.update(slot.material for slot in ob.material_slots if slot.material)

    # Both the original rail and its extension intentionally use the very same
    # paint and teak. Give only the extension its unmodified material copies.
    copies = {}
    for ob in additions:
        for slot in ob.material_slots:
            material = slot.material
            if material in old_materials:
                if material not in copies:
                    copies[material] = material.copy()
                slot.link = 'OBJECT'
                slot.material = copies[material]
    for material in old_materials:
        holdout_for_camera(material)

    scene.render.engine = 'CYCLES'
    scene.render.resolution_x, scene.render.resolution_y = width, width*5//4
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.render.use_compositing = False
    scene.render.use_border = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.device = 'CPU' if device == 'CPU' else 'GPU'
    if device == 'OPTIX':
        pref = bpy.context.preferences.addons['cycles'].preferences
        pref.compute_device_type = 'OPTIX'
        pref.refresh_devices()
        for dev in pref.devices:
            dev.use = dev.type == 'OPTIX'
        if not any(dev.use for dev in pref.devices):
            raise ValueError('OptiX device unavailable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--collection',default='Bow | added rail sections')
    parser.add_argument('--camera',default='Bow camera | phone')
    parser.add_argument('--frames',help='One-based scene frames, e.g. 1,15,84; default all')
    parser.add_argument('--samples',type=int,default=40)
    parser.add_argument('--width',type=int,default=1080)
    parser.add_argument('--device',choices=('CPU','OPTIX'),default='CPU')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene = bpy.context.scene
    additions = set(bpy.data.collections[args.collection].all_objects)
    if not additions:
        raise ValueError('Empty addition collection')
    camera = scene.objects[args.camera]
    configure(scene, additions, args.device, args.samples, args.width)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = (map(int, args.frames.split(',')) if args.frames else range(scene.frame_start,scene.frame_end+1))
    for frame in frames:
        filename = args.output / f'frame_{frame-scene.frame_start:04d}.png'
        if filename.is_file():
            continue
        scene.frame_set(frame)
        scene.camera = camera
        camera.data.sensor_fit = 'HORIZONTAL'
        bpy.context.view_layer.update()
        tmp = filename.with_suffix('.part.png')
        scene.render.filepath = str(tmp.resolve())
        bpy.ops.render.render(write_still=True)
        tmp.replace(filename)
        print('ADDITIVE CAMERA PASS', frame, filename, flush=True)


if __name__ == '__main__':
    main()
