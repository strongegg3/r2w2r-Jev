"""Translate the editable bow set and its costumed cast to a metric USD bind pose."""
import argparse
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_targets import bindings
from bow_lighting import dress


def float_array(data):
    return np.ascontiguousarray(data, dtype=np.float32)


def read_array(collection, name, components, dtype):
    data = np.empty((len(collection), components), dtype=dtype)
    collection.foreach_get(name, data.ravel())
    return data


def make_material(stage, material, folder):
    """Map the production skin maps, fabric tones, hair strands and metal to USD Preview Surface."""
    name = material.name
    path = "/World/Looks/" + Tf.MakeValidIdentifier(name)
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    T = Sdf.ValueTypeNames
    bs = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if material.use_nodes else None
    color = tuple(material.diffuse_color[:3])
    rough, metal = .53, 0.
    if bs:
        entry = bs.inputs["Base Color"]
        if not entry.is_linked:
            color = tuple(entry.default_value[:3])
        rough = float(bs.inputs["Roughness"].default_value)
        metal = float(bs.inputs["Metallic"].default_value)
    base = shader.CreateInput("diffuseColor", T.Color3f)
    base.Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", T.Float).Set(rough)
    shader.CreateInput("metallic", T.Float).Set(metal)
    shader.CreateInput("ior", T.Float).Set(1.45)
    images = [n.image for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if bs else []
    image = next((im for im in images if any(x in im.name.lower() for x in
                 ("-skin.", "male_elegantsuit", "eyebrow", "eyelashes", "bluegreen_eye"))), None)
    if "photographed iris" in name:
        image = None  # The original node tree isolates a small radial crop from the eye atlas.
        base.Set(Gf.Vec3f(.033,.098,.077))
    if image is not None:
        if not image.packed_file:
            raise ValueError("Expected packed source texture: "+image.name)
        tex_path = folder / "textures" / Path(image.name).name
        tex_path.parent.mkdir(exist_ok=True)
        if not tex_path.is_file():
            tex_path.write_bytes(image.packed_file.data)
        st = UsdShade.Shader.Define(stage, path+"/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", T.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path+"/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file",T.Asset).Set(Sdf.AssetPath("textures/"+tex_path.name))
        tex.CreateInput("sourceColorSpace",T.Token).Set("sRGB")
        tex.CreateInput("st",T.Float2).ConnectToSource(st.CreateOutput("result",T.Float2))
        base.ConnectToSource(tex.CreateOutput("rgb",T.Float3))
        if "eyebrow" in image.name or "eyelashes" in image.name:
            shader.CreateInput("opacity",T.Float).ConnectToSource(tex.CreateOutput("a",T.Float))
            shader.CreateInput("opacityThreshold",T.Float).Set(.22)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", T.Token))
    return mat


def membership(obj, inverse):
    ancestors = []
    part = obj
    while part is not None:
        ancestors.append(part.name)
        part = part.parent
    actor = next((v for v in ("Rose","Jack") if v in ancestors), None)
    if not actor:
        return None, None
    if "lined cuff" in obj.name:
        side = "L" if " l " in obj.name else "R"
        return actor, f"{actor}/{side}_forearm"
    key = next((inverse[n] for n in ancestors if n in inverse), f"{actor}/torso")
    return actor, key


def main(args):
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out/"Cast_Set.usdc"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,"/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    scene = bpy.context.scene
    scene.frame_set(1)
    ids = list(bindings())
    reverse = {node: key for key,node in bindings().items()}
    clothing = {}
    # Float vertex attributes pass through the original subdivision modifier, matching
    # the rendered surface and its MakeHuman garment weights at the very same vertices.
    for who in ("Rose","Jack"):
        with np.load(args.actors/(who+".npz")) as data:
            for piece in ("suit","neckline"):
                obj = scene.objects.get(who+" "+piece)
                if not obj or obj.hide_render:
                    continue
                w = data[piece+"_weights"]
                if len(w) != len(obj.data.vertices):
                    raise ValueError("Source garment topology differs: "+obj.name)
                for col in range(4):
                    att = obj.data.attributes.new(f"sim_w{col}", "FLOAT", "POINT")
                    att.data.foreach_set("value",float_array(w[:,col]))
                clothing[obj.name]=who
    for obj in scene.objects:
        if obj.name in ("Rose face", "Rose lash", "Jack face", "Jack lash") and obj.data.shape_keys:
            blink = obj.data.shape_keys.key_blocks.get("blink")
            if blink:
                blink.value = .03
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    materials, weighted, shape_paths = {}, {}, []
    n_mesh = 0
    for obj in scene.objects:
        if obj.hide_render or obj.type not in ("MESH","CURVE"):
            continue
        who, group = membership(obj, reverse)
        if obj.name in clothing:
            group = "Clothing"
        prefix = "/World/Ship" if not who else "/World/Portrait/" + (group if group != "Clothing" else who+"/Clothing")
        UsdGeom.Xform.Define(stage,prefix)
        path = prefix+"/"+Tf.MakeValidIdentifier(obj.name)
        ob = obj.evaluated_get(graph)
        temp = ob.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            if not temp.polygons:
                continue
            temp.calc_loop_triangles()
            v = read_array(temp.vertices,"co",3,np.float32)
            transform = np.asarray(ob.matrix_world)
            pos = float_array(v@transform[:3,:3].T+transform[:3,3])
            normal = read_array(temp.vertices,"normal",3,np.float32)@np.linalg.inv(transform[:3,:3])
            normal = float_array(normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-10))
            mesh = UsdGeom.Mesh.Define(stage,path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pos))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal))
            mesh.SetNormalsInterpolation("vertex")
            mesh.CreateExtentAttr([Gf.Vec3f(*pos.min(axis=0).tolist()),Gf.Vec3f(*pos.max(axis=0).tolist())])
            faces = read_array(temp.loop_triangles,"vertices",3,np.int32)
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            indices = read_array(temp.loop_triangles,"material_index",1,np.int32).ravel()
            if temp.uv_layers.active:
                uv = read_array(temp.uv_layers.active.data,"uv",2,np.float32)
                loops = read_array(temp.loop_triangles,"loops",3,np.int32)
                primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,"faceVarying")
                primvar.Set(Vt.Vec2fArray.FromNumpy(float_array(uv[loops.ravel()])))
            for mi in np.unique(indices):
                if mi >= len(temp.materials) or not temp.materials[mi]:
                    continue
                mat = temp.materials[mi]
                if mat.name not in materials:
                    materials[mat.name] = make_material(stage,mat,out)
                prim = mesh.GetPrim()
                if len(np.unique(indices))>1:
                    subset=UsdShade.MaterialBindingAPI.Apply(prim).CreateMaterialBindSubset(
                        "faces_"+str(mi),Vt.IntArray.FromNumpy(np.flatnonzero(indices==mi).astype(np.int32)))
                    prim=subset.GetPrim()
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[mat.name])
            if obj.name in clothing:
                weights=np.stack([read_array(temp.attributes[f"sim_w{i}"].data,"value",1,np.float32).ravel() for i in range(4)],axis=1)
                weights=np.maximum(weights,0)
                weights=np.column_stack([np.maximum(0,1-weights.sum(axis=1)),weights])
                weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-8)
                j=len(shape_paths)
                weighted[f"weights{j}"]=float_array(weights)
                weighted[f"joints{j}"]=np.array([ids.index(who+"/"+key) for key in ("torso","R_upperarm","R_forearm","L_upperarm","L_forearm")])
                shape_paths.append(path)
            n_mesh+=1
        finally:
            ob.to_mesh_clear()
    for key in ids:
        UsdGeom.Xform.Define(stage,"/World/Portrait/"+key)
    camera=UsdGeom.Camera.Define(stage,"/World/Camera")
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(24.)
    camera.CreateClippingRangeAttr((.03,700.))
    eye=Gf.Vec3d(-1.60,-3.15,1.53)
    target=Gf.Vec3d(0,-.10,1.34)
    camera.AddTransformOp().Set(Gf.Matrix4d(1).SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())
    camera.CreateFocalLengthAttr(53.)
    dome=UsdLux.DomeLight.Define(stage,"/World/Sunset")
    dome.OrientToStageUpAxis()
    dome.CreateTextureFileAttr(Sdf.AssetPath("bow_sky.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(350.)
    for o in scene.objects:
        if o.type!="LIGHT" or o.data.type!="AREA":
            continue
        light=UsdLux.RectLight.Define(stage,"/World/Lighting/"+Tf.MakeValidIdentifier(o.name))
        light.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(o.matrix_world).T.ravel()))
        light.CreateWidthAttr(o.data.size)
        light.CreateHeightAttr(o.data.size)
        light.CreateColorAttr(Gf.Vec3f(*tuple(o.data.color)))
        light.CreateIntensityAttr(o.data.energy*14/(o.data.size**2))
    source_sky=args.sky or args.actors.resolve().parents[2]/"scenes/Ship/textures/north_atlantic_dusk.hdr"
    if not source_sky.is_file():
        raise FileNotFoundError("Pass --sky with the released North Atlantic dusk HDR")
    shutil.copyfile(source_sky, out/"bow_sky.hdr")
    dress(stage,"bow_sky.hdr")
    stage.GetRootLayer().Save()
    np.savez_compressed(out/"cloth_binding.npz",paths=np.array(shape_paths),names=np.array(ids),**weighted)
    print("Exported",n_mesh,"render meshes,",len(materials),"materials,",len(shape_paths),"weighted garments.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actors",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sky",type=Path,help="Override the exterior scene's released dusk HDR")
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    main(args)
