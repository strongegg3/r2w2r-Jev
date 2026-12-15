"""Strip or restore the 91 upstream meshes while preserving the photographed object hierarchy."""
import argparse
import hashlib
from pathlib import Path
import sys

import bpy
import numpy as np


def robot_meshes():
    root = bpy.data.objects['vega_1p_sharpa']
    meshes = [o for o in root.children_recursive if o.type == 'MESH']
    if len(meshes) != 91:
        raise ValueError(f'Expected 91 visual meshes, found {len(meshes)}')
    return meshes


def mesh_digest(mesh):
    signature = hashlib.sha256()
    for data, key, dtype, count in (
        (mesh.vertices, 'co', '<f4', 3), (mesh.loops, 'vertex_index', '<i4', 1),
        (mesh.polygons, 'loop_total', '<i4', 1), (mesh.polygons, 'material_index', '<i4', 1)
    ):
        values = np.empty(len(data) * count, dtype=dtype)
        data.foreach_get(key, values)
        signature.update(values.tobytes())
    return signature.hexdigest()


def save(output):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()), compress=True, relative_remap=False)


def strip(output):
    for obj in robot_meshes():
        mesh = obj.data
        empty = bpy.data.meshes.new('Socket | ' + obj.name)
        for material in mesh.materials:
            empty.materials.append(material)
        empty['visual_sha256'] = mesh_digest(mesh)
        obj.data = empty
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for image in bpy.data.images:
        if image.source == 'FILE':
            if not image.packed_file:
                raise ValueError(f'Unpacked image: {image.name}')
            # Blender serializes the entire fixed-size path field. Overwrite
            # its previous backing bytes before assigning the portable path.
            image.filepath_raw = '/' + '_' * 1022
            image.filepath_raw = '//textures/' + image.name
            for packed in image.packed_files:
                packed.filepath = '/' + '_' * 1022
                packed.filepath = image.filepath_raw
    for data in bpy.data.user_map():
        ref = data.library_weak_reference
        if ref:
            # Retained by Blender for append/reuse only, the linked library is
            # not used at evaluation or render time.
            ref.filepath = '/' + '_' * 1022
            ref.filepath = ''
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    space.params.directory = b'/' + b'_' * 1022
                    space.params.directory = b'//'
                    space.params.filename = '_' * 254
                    space.params.filename = ''
    scene = bpy.context.scene
    scene.render.filepath = '//renders/frame_'
    if bpy.data.libraries or bpy.data.texts:
        raise ValueError('Inspect live linked libraries or embedded text before packing')
    bpy.data.orphans_purge(do_recursive=True)
    external = [p for p in bpy.utils.blend_paths(absolute=False, packed=False) if p]
    if external:
        raise ValueError(f'Unresolved stage paths: {external}')
    save(output)


def restore(visual, output):
    sockets = {o.name: o for o in robot_meshes()}
    scene = bpy.context.scene
    first, last, current = scene.frame_start, scene.frame_end, scene.frame_current
    fps, fps_base = scene.render.fps, scene.render.fps_base
    # Blender name suffixes on incoming objects are reliable when the authored
    # socket names are temporarily vacated; no fuzzy matching is used.
    for name, obj in sockets.items():
        obj.name = 'Socket | ' + name
    previously = set(bpy.data.objects)
    bpy.ops.wm.usd_import(filepath=str(visual.resolve()), relative_path=False,
                          import_cameras=False, import_lights=False, support_scene_instancing=False,
                          merge_parent_xform=False, import_subdiv=False, import_proxy=False,
                          import_guide=False, import_render=True, create_collection=False,
                          set_frame_range=False)
    imported = set(bpy.data.objects) - previously
    lookup = {o.name: o for o in imported if o.type == 'MESH'}
    if set(lookup) != set(sockets):
        raise ValueError(f'Stage sockets differ from external mesh names: {set(sockets) ^ set(lookup)}')
    for name, obj in sockets.items():
        mesh = lookup[name].data.copy()
        empty = obj.data
        if mesh_digest(mesh) != empty['visual_sha256']:
            raise ValueError(f'{name}: source mesh differs from the published assembly')
        if len(mesh.materials) != len(empty.materials):
            raise ValueError(f'{name}: shading groups differ')
        for i, material in enumerate(empty.materials):
            mesh.materials[i] = material
        obj.data = mesh
    bpy.data.batch_remove(imported)
    for name, obj in sockets.items():
        obj.name = name
    scene.frame_start, scene.frame_end = first, last
    scene.render.fps, scene.render.fps_base = fps, fps_base
    scene.frame_set(current)
    bpy.data.orphans_purge(do_recursive=True)
    save(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['strip', 'restore'])
    p.add_argument('output', type=Path)
    p.add_argument('--visual', type=Path)
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.action == 'strip':
        strip(args.output)
    elif args.visual:
        restore(args.visual, args.output)
    else:
        p.error('restore requires --visual')
