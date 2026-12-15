"""OpenUSD fallback for editable static meshes on Blender builds without USD."""
from pathlib import Path

import bpy


def export_mesh_stage(path, root_name, objects):
    """Retain topology, UVs, normals, and supported Preview Surface materials."""
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade

    path = Path(path)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/" + root_name)
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    looks = Sdf.Path("/" + root_name + "/Looks")
    UsdGeom.Scope.Define(stage, looks)
    materials = {}

    def material(blender_material):
        if blender_material is None:
            return None
        if blender_material.name in materials:
            return materials[blender_material.name]
        base = looks.AppendChild(f"{Tf.MakeValidIdentifier(blender_material.name)}_{len(materials)}")
        mat = UsdShade.Material.Define(stage, base)
        shader = UsdShade.Shader.Define(stage, base.AppendChild("Preview"))
        shader.CreateIdAttr("UsdPreviewSurface")
        color = blender_material.diffuse_color
        texture = None
        roughness, metallic = 0.5, 0.0
        if blender_material.use_nodes:
            principled = next((n for n in blender_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if principled is None:
                raise ValueError(f"USD fallback needs a Principled material: {blender_material.name}")
            base_color = principled.inputs["Base Color"]
            color = base_color.default_value
            roughness = principled.inputs["Roughness"].default_value
            metallic = principled.inputs["Metallic"].default_value
            if base_color.is_linked:
                node = base_color.links[0].from_node
                if node.type != "TEX_IMAGE" or node.image is None:
                    raise ValueError(f"USD fallback needs a directly linked base color image: {blender_material.name}")
                texture = node.image
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if texture:
            packed = texture.packed_file
            if packed is None:
                raise ValueError(f"Pack {texture.name} in Blender before USD export")
            extension = ".jpg" if texture.file_format == "JPEG" else ".png"
            name = Tf.MakeValidIdentifier(texture.name) + f"_{len(materials)}" + extension
            texture_dir = path.parent / "textures"
            texture_dir.mkdir(exist_ok=True)
            (texture_dir / name).write_bytes(bytes(packed.data))
            uv = UsdShade.Shader.Define(stage, base.AppendChild("UV"))
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv_out = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tex = UsdShade.Shader.Define(stage, base.AppendChild("Texture"))
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/" + name))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
            tex_color = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.GetInput("diffuseColor").ConnectToSource(tex_color)
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        materials[blender_material.name] = mat
        return mat

    graph = bpy.context.evaluated_depsgraph_get()
    for index, obj in enumerate(objects):
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            name = Tf.MakeValidIdentifier(obj.name) + f"_{index}"
            geom = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(name))
            prim = geom.GetPrim()
            prim.CreateAttribute("userProperties:blender:object_name", Sdf.ValueTypeNames.String).Set(obj.name)
            prim.CreateAttribute("userProperties:blender:data_name", Sdf.ValueTypeNames.String).Set(obj.data.name)
            matrix = evaluated.matrix_world
            points = [Gf.Vec3f(*(matrix @ vert.co)) for vert in mesh.vertices]
            geom.CreatePointsAttr(points)
            geom.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
            geom.CreateFaceVertexCountsAttr([len(face.vertices) for face in mesh.polygons])
            geom.CreateFaceVertexIndicesAttr([v for face in mesh.polygons for v in face.vertices])
            geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            normals_matrix = matrix.to_3x3().inverted_safe().transposed()
            geom.CreateNormalsAttr([Gf.Vec3f(*(normals_matrix @ mesh.corner_normals[i].vector).normalized())
                                    for face in mesh.polygons for i in face.loop_indices])
            geom.SetNormalsInterpolation("faceVarying")
            if mesh.uv_layers.active:
                uv_data = mesh.uv_layers.active.data
                uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
                uv.Set([Gf.Vec2f(*uv_data[i].uv) for face in mesh.polygons for i in face.loop_indices])
            groups = {}
            for face in mesh.polygons:
                groups.setdefault(face.material_index, []).append(face.index)
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            for slot, faces in groups.items():
                mat = material(mesh.materials[slot]) if slot < len(mesh.materials) else None
                if mat is None:
                    continue
                if len(groups) == 1:
                    binding.Bind(mat)
                else:
                    subset = binding.CreateMaterialBindSubset(f"material_{slot}", faces)
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
        finally:
            evaluated.to_mesh_clear()
    stage.GetRootLayer().Save()
