"""Author and verify a metre-scale OpenUSD replay of the pressure/ship experiment."""
import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from ship_waves import STATION_X, HALF_BEAM


def make_material(stage, name, color, roughness, metal=0.0):
    mat = UsdShade.Material.Define(stage, "/World/Materials/" + name)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_hull(stage):
    ship = UsdGeom.Xform.Define(stage, "/World/RMS_Titanic")
    verts, indices, counts = [], [], []
    levels = [(-10.55, 0.18), (-6, 0.8), (0, 0.94), (8.5, 1)]
    for x, width in zip(STATION_X, HALF_BEAM):
        section = [(x, -width*k, z) for z,k in levels] + [(x, width*k, z) for z,k in reversed(levels)]
        verts.extend(section)
    ring = 2*len(levels)
    for i in range(len(STATION_X)-1):
        for j in range(ring):
            a = i*ring+j
            b = i*ring+(j+1)%ring
            indices.extend([a,b,b+ring,a+ring])
            counts.append(4)
    counts.extend([ring,ring])
    indices.extend(reversed(range(ring)))
    indices.extend(range((len(STATION_X)-1)*ring,len(STATION_X)*ring))
    mesh = UsdGeom.Mesh.Define(stage, ship.GetPath().AppendChild("WaterlineProxy"))
    mesh.CreatePointsAttr(verts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    material = make_material(stage, "Hull", (0.055,0.048,0.042), 0.47)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return ship


def original_hull(stage, ship_geometry):
    source = Sdf.Layer.FindOrOpen(str(ship_geometry.resolve()))
    if source is None:
        raise FileNotFoundError(ship_geometry)
    for path in ("/World/_materials", "/World/RMS_Titanic"):
        if not source.GetPrimAtPath(path):
            raise ValueError(f"Missing {path} in the original ship USD")
        Sdf.CopySpec(source, path, stage.GetRootLayer(), path)
    ship = UsdGeom.Xform(stage.GetPrimAtPath("/World/RMS_Titanic"))
    for child in list(ship.GetPrim().GetChildren()):
        if child.GetName().startswith("Coal_exhaust"):
            stage.RemovePrim(child.GetPath())
    return ship


def write_stage(data_file, output, geometry=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(data_file, allow_pickle=False) as d:
        x, y, z, motion = d["x_m"], d["y_m"], d["surface_z_m"], d["motion"]
    stage = Usd.Stage.CreateNew(str(output.resolve()))
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(len(z))
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    ship = original_hull(stage,geometry) if geometry else add_hull(stage)
    ship.ClearXformOpOrder()
    translate = ship.AddTranslateOp(opSuffix="solvedSurge")
    grid = UsdGeom.Mesh.Define(stage, "/World/Sea")
    grid.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    grid.CreateDoubleSidedAttr(True)
    nx, ny = len(x), len(y)
    corners = np.arange(nx*ny,dtype=np.int32).reshape(ny,nx)[:-1,:-1].ravel()
    cells = np.stack([corners,corners+1,corners+nx+1,corners+nx],axis=1).ravel().astype("i4")
    grid.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(corners.size,4,dtype="i4")))
    grid.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(cells))
    grid.CreateExtentAttr([Gf.Vec3f(float(x[0]),float(y[0]),float(z.min())),
                           Gf.Vec3f(float(x[-1]),float(y[-1]),float(z.max()))])
    mat = make_material(stage, "Water", (0.025,0.14,0.21), 0.14, 0.14)
    UsdShade.MaterialBindingAPI.Apply(grid.GetPrim()).Bind(mat)
    grid.CreateDisplayColorAttr([Gf.Vec3f(0.025,0.14,0.21)])
    xx, yy = np.meshgrid(x,y)
    points = np.stack([xx,yy,np.zeros_like(xx)],axis=-1).astype("f4")
    for frame, field in enumerate(z,1):
        points[:,:,2] = field
        grid.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.reshape(-1,3)), frame)
        translate.Set(Gf.Vec3d(float(motion[frame-1,1]),0,0), frame)
    sun = UsdLux.DistantLight.Define(stage,"/World/Sun")
    sun.CreateIntensityAttr(2800)
    sun.CreateColorAttr(Gf.Vec3f(1,0.83,0.66))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(63,-26,-17))
    dome = UsdLux.DomeLight.Define(stage,"/World/Sky")
    dome.CreateIntensityAttr(470)
    dome.CreateColorAttr(Gf.Vec3f(0.64,0.77,1))
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateFocalLengthAttr(40.)
    camera.CreateClippingRangeAttr((0.2,3000))
    camera.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(-173,-313,189),Gf.Vec3d(0,0,4),Gf.Vec3d(0,0,1)).GetInverse())
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(output.resolve()))
    water = UsdGeom.Mesh(check.GetPrimAtPath("/World/Sea"))
    if (len(water.GetPointsAttr().GetTimeSamples()) != len(z) or
            len(check.GetPrimAtPath("/World/RMS_Titanic").GetAttribute("xformOp:translate:solvedSurge").GetTimeSamples()) != len(z)):
        raise RuntimeError("The USD timing differs from the computed fields")
    for frame in range(1,len(z)+1):
        recorded = np.asarray(water.GetPointsAttr().Get(frame))[:,2].reshape(ny,nx)
        if not np.array_equal(z[frame-1],recorded):
            raise RuntimeError(f"USD water mismatch at frame {frame}")
    print(f"Verified {len(z)} moving hull poses and exact water points at {nx*ny} vertices in every frame.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fields", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--ship-geometry", type=Path, help="Optional v27 scenes/Ship/Atlantic_geometry.usdc")
    a = cli.parse_args()
    write_stage(a.fields,a.output,a.ship_geometry)
