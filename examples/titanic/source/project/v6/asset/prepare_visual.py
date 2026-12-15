"""Build a Blender-readable visual layer from a local Vega 1P / Sharpa assembly."""
import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def copy_values(source, target, names):
    for name in names:
        attribute = source.GetAttribute(name)
        if attribute and attribute.HasAuthoredValueOpinion():
            result = target.CreateAttribute(name, attribute.GetTypeName(), custom=False)
            result.Set(attribute.Get())
            if attribute.HasAuthoredMetadata('interpolation'):
                result.SetMetadata('interpolation', attribute.GetMetadata('interpolation'))


def convert(input_path, out_path):
    stage = Usd.Stage.Open(str(input_path.resolve()))
    root = stage.GetDefaultPrim()
    xforms = UsdGeom.XformCache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = Usd.Stage.CreateNew(str(out_path.resolve()))
    result.SetDefaultPrim(UsdGeom.Xform.Define(result, root.GetPath()).GetPrim())
    UsdGeom.SetStageUpAxis(result, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(result, UsdGeom.GetStageMetersPerUnit(stage))
    looks = root.GetPath().AppendChild('Looks')
    UsdGeom.Scope.Define(result, looks)
    converted = {}

    def bind(source, target):
        material = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()[0]
        if not material:
            return
        shader = next(p for p in material.GetPrim().GetChildren() if p.IsA(UsdShade.Shader))
        def value(key, default):
            attr = shader.GetAttribute('inputs:' + key)
            return attr.Get() if attr and attr.Get() is not None else default
        color = value('diffuse_color_constant', Gf.Vec3f(.5))
        rough = value('reflection_roughness_constant', .5)
        metal = value('metallic_constant', 0.)
        opacity = value('opacity_constant', 1.) if value('enable_opacity', False) else 1.
        emission = value('emissive_color', Gf.Vec3f(0)) if value('enable_emission', False) else Gf.Vec3f(0)
        key = (material.GetPrim().GetName(), tuple(color), float(rough), float(metal), float(opacity), tuple(emission))
        if key not in converted:
            path = looks.AppendChild(f'M{len(converted):03d}_{key[0]}')
            surface = UsdShade.Material.Define(result, path)
            preview = UsdShade.Shader.Define(result, path.AppendChild('Preview'))
            preview.CreateIdAttr('UsdPreviewSurface')
            for name, data_type, data in [('diffuseColor', Sdf.ValueTypeNames.Color3f, color),
                                          ('roughness', Sdf.ValueTypeNames.Float, rough),
                                          ('metallic', Sdf.ValueTypeNames.Float, metal),
                                          ('opacity', Sdf.ValueTypeNames.Float, opacity),
                                          ('emissiveColor', Sdf.ValueTypeNames.Color3f, emission)]:
                preview.CreateInput(name, data_type).Set(data)
            surface.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), 'surface')
            converted[key] = surface
        UsdShade.MaterialBindingAPI.Apply(target).Bind(converted[key])

    bodies = [p for p in root.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    meshes = 0
    for body in bodies:
        link = UsdGeom.Xform.Define(result, body.GetPath())
        link.AddTransformOp().Set(xforms.GetLocalToWorldTransform(body))
        visuals = body.GetChild('visuals')
        if not visuals:
            continue
        source_meshes = [p for p in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies())
                         if p.IsA(UsdGeom.Mesh)]
        for n, source in enumerate(source_meshes):
            name = body.GetName() + ('_mesh' if n == 0 else f'_mesh_{n}')
            mesh = UsdGeom.Mesh.Define(result, body.GetPath().AppendChild(name))
            target = mesh.GetPrim()
            transform, _ = xforms.ComputeRelativeTransform(source, body)
            mesh.AddTransformOp().Set(transform)
            copy_values(source, target, ('points', 'faceVertexCounts', 'faceVertexIndices', 'extent',
                                          'normals', 'subdivisionScheme', 'orientation', 'doubleSided'))
            primvars = UsdGeom.PrimvarsAPI(source).GetAuthoredPrimvars()
            for pv in primvars:
                if not pv.GetAttr().HasAuthoredValueOpinion():
                    continue
                copy_values(source, target, [pv.GetAttr().GetName(), pv.GetAttr().GetName()+':indices'])
            bind(source, target)
            for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(source)):
                new = UsdGeom.Subset.Define(result, mesh.GetPath().AppendChild(subset.GetPrim().GetName()))
                copy_values(subset.GetPrim(), new.GetPrim(), ('indices', 'elementType', 'familyName'))
                bind(subset.GetPrim(), new.GetPrim())
            meshes += 1
    if len(bodies) != 107 or meshes != 91:
        raise ValueError(f'Expected 107 link transforms and 91 visual meshes; found {len(bodies)}, {meshes}')
    result.GetRootLayer().Save()
    print(f'{out_path}: {len(bodies)} links, {meshes} visual meshes, {len(converted)} materials')


if __name__ == '__main__':
    project = Path(__file__).resolve().parents[2]
    assembly = Path('assets/robots/assemblies/vega_1p_sharpa/vega_1p_sharpa.usd')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, default=project/'external/real2worlds2real/real2sim'/assembly)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'vega_1p_sharpa/sharpa_visual.usdc')
    args = parser.parse_args()
    convert(args.asset, args.out)
