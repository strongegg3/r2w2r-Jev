"""Attach the released three-source Mantaflow field to the new PhysX ship trajectory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdVol


KIT_SHA = "aa20f04b2b2b944d2f101635238ed0e15bd231f8337722df2b99ae6c8d21d710"
HULL = "/World/RMS_Titanic"
VOLUME = HULL+"/SimulatedExhaust"
T = Sdf.ValueTypeNames


def corners(extent):
    (x,y,z),(a,b,c) = extent
    return [(x,y,z),(a,y,z),(a,b,z),(x,b,z),(x,y,c),(a,y,c),(a,b,c),(x,b,c)]


def attach(kit, ship_file, output):
    if output.exists():
        raise FileExistsError(output)
    if ship_file.resolve().parent != output.resolve().parent:
        raise ValueError("Place the layer next to the input ship USD to keep playback portable")
    sha=hashlib.sha256()
    with kit.open("rb") as raw:
        for block in iter(lambda:raw.read(1024*1024),b""):
            sha.update(block)
    if sha.hexdigest()!=KIT_SHA:
        raise ValueError("Expected the public titanic-v27.1 full reproduction ZIP")
    stage=Usd.Stage.CreateNew(str(output.resolve()))
    stage.GetRootLayer().subLayerPaths=["./"+ship_file.name]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(96)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    vol=UsdVol.Volume.Define(stage,VOLUME)
    field=UsdVol.OpenVDBAsset.Define(stage,VOLUME+"/Density")
    field.CreateFieldNameAttr("density")
    vol.CreateFieldRelationship("density",field.GetPath())
    # The native volume remains inspectable. IndeX needs an isotropic sampled texture.
    vol.CreatePurposeAttr("guide")
    vol.MakeInvisible()
    mat=UsdShade.Material.Define(stage,"/World/Materials/FunnelGas")
    shader=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild("IndeX"))
    shader.SetSourceAsset(Sdf.AssetPath("OmniVolumeDensity.mdl"),"mdl")
    shader.SetSourceAssetSubIdentifier("OmniVolumeDensity","mdl")
    inp=shader.CreateInput("volume_density_texture",T.Asset)
    shader.CreateInput("volume_albedo",T.Color3f).Set(Gf.Vec3f(.13,.13,.13))
    shader.CreateInput("volume_density_scale",T.Float).Set(.55)
    terminal=shader.CreateOutput("out",T.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(terminal)
    mat.CreateVolumeOutput("mdl").ConnectToSource(terminal)
    box=UsdGeom.Mesh.Define(stage,HULL+"/RTXExhaust")
    box.CreateFaceVertexCountsAttr([4]*6)
    box.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    box.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(box).CreatePrimvar("isVolume",T.Bool,UsdGeom.Tokens.constant).Set(True)
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(mat)
    with zipfile.ZipFile(kit) as archive:
        texture=Path("lighting/north_atlantic_dusk.hdr")
        tex_path=output.parent/texture
        texture_data=archive.read("scenes/Ship/textures/"+texture.name)
        tex_path.parent.mkdir(parents=True,exist_ok=True)
        if tex_path.exists() and tex_path.read_bytes()!=texture_data:
            raise FileExistsError(tex_path)
        if not tex_path.exists():
            tex_path.write_bytes(texture_data)
        dome=UsdLux.DomeLight(stage.GetPrimAtPath("/World/Sky"))
        dome.CreateTextureFileAttr(Sdf.AssetPath("./"+texture.as_posix()))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        dome.CreateColorAttr(Gf.Vec3f(1.))
        dome.CreateIntensityAttr(420.)
        dome.AddRotateXYZOp().Set(Gf.Vec3f(0,0,-42))
        UsdLux.DistantLight(stage.GetPrimAtPath("/World/Sun")).CreateIntensityAttr(1100.)
        camera=UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
        # The cross-track view fits the actual simulated patch and keeps all four funnels in frame.
        camera.ClearXformOpOrder()
        pose=camera.AddTransformOp(opSuffix="oceanStudy")
        pose.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(-120,-293,43),Gf.Vec3d(-20,0,19),Gf.Vec3d(0,0,1)).GetInverse())
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(21.6)
        camera.CreateFocalLengthAttr(37.)
        source=Sdf.Layer.CreateAnonymous("old-smoke.usda")
        source.ImportFromString(archive.read("smoke/Atlantic_Smoke.usda").decode())
        with np.load(io.BytesIO(archive.read("scenes/Ship/ship-motion.npz")),allow_pickle=False) as data:
            xyz,quat=data["xyz_m"],data["quat_xyzw"]
        for frame in range(1,97):
            name=f"Exhaust_{frame:04d}.vdb"
            for stream,attribute in (("frames",field.GetFilePathAttr()),("rtx-density",inp)):
                rel=Path("gas")/stream/name
                local=output.parent/rel
                payload=archive.read("smoke/"+stream+"/"+name)
                local.parent.mkdir(parents=True,exist_ok=True)
                if local.exists() and local.read_bytes()!=payload:
                    raise FileExistsError(local)
                if not local.exists():
                    local.write_bytes(payload)
                asset=Sdf.AssetPath("./"+rel.as_posix())
                attribute.Set(asset,frame)
                if frame==1:
                    attribute.Set(asset)
            extent=source.QueryTimeSample(Sdf.Path(VOLUME+".extent"),frame)
            for attr,val in [(vol.CreateExtentAttr(),extent),(box.CreateExtentAttr(),extent),
                             (box.GetPointsAttr(),corners(extent))]:
                attr.Set(val,frame)
                if frame==1:
                    attr.Set(val)
    stage.GetRootLayer().Save()
    read=Usd.Stage.Open(str(output.resolve()))
    hull=read.GetPrimAtPath(HULL)
    native=UsdVol.OpenVDBAsset(read.GetPrimAtPath(VOLUME+"/Density"))
    display=UsdShade.Shader(read.GetPrimAtPath("/World/Materials/FunnelGas/IndeX")).GetInput("volume_density_texture")
    worst=0.
    lip=Gf.Vec3d(-45.15,0.,40.2)
    for i in range(96):
        cache=UsdGeom.XformCache(i+1)
        old=Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(quat[i,3]),Gf.Vec3d(*map(float,quat[i,:3]))))
        old.SetTranslateOnly(Gf.Vec3d(*map(float,xyz[i])))
        new=cache.GetLocalToWorldTransform(hull)
        correction=old.GetInverse()*new
        old_to_new=correction.Transform(old.Transform(lip))
        aligned=cache.GetLocalToWorldTransform(read.GetPrimAtPath(VOLUME)).Transform(lip)
        worst=max(worst,(aligned-old_to_new).GetLength())
        for attr in (native.GetFilePathAttr(),display.GetAttr()):
            asset=Path(attr.Get(i+1).resolvedPath)
            if not asset.is_file() or asset.name!=f"Exhaust_{i+1:04d}.vdb":
                raise ValueError((i+1,asset))
    if worst>1e-8:
        raise ValueError(f"Funnel registration error {worst} m")
    report={"gas_solver":"Mantaflow (titanic-v27.1)","ship_solver":"new PhysX surge and finite-depth waves",
            "registered_gas_frames":96,"native_vdb_files":96,"display_vdb_files":96,
            "max_outlet_registration_residual_m":worst,"source_kit_sha256":KIT_SHA,
            "coupling":"Cached hull-frame gas is rigidly registered to the new hull; wave load acts online on the hull; gas does not exert hull or wave forces."}
    output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kit",type=Path)
    cli.add_argument("ship",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    attach(args.kit,args.ship,args.output)
