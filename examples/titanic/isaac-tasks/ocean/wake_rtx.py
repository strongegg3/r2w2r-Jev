"""Render a selected native ship-wave frame and its matched no-hull water surface."""
import argparse
import hashlib
import json
from pathlib import Path


def bind_exposure(stage, frame):
    """Instantiate a new static IndeX material for this VDB in the ephemeral Kit session."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdVol
    ship="/World/RMS_Titanic"
    source=UsdVol.Volume.Get(stage,ship+"/SimulatedExhaust")
    density=UsdVol.OpenVDBAsset.Get(stage,source.GetFieldPath("density"))
    native=Path(density.GetFilePathAttr().Get(frame).resolvedPath)
    file=native.parent.parent/"rtx-density"/native.name
    if not file.is_file():
        raise FileNotFoundError(file)
    (x,y,z),(a,b,c)=source.GetExtentAttr().Get(frame)
    source.MakeInvisible()
    stage.GetPrimAtPath(ship+"/RTXExhaust").SetActive(False)
    stage.GetPrimAtPath("/World/Materials/FunnelGas").SetActive(False)
    mat=UsdShade.Material.Define(stage,"/World/Looks/CaptureExhaust")
    sh=UsdShade.Shader.Define(stage,"/World/Looks/CaptureExhaust/StaticDensity")
    sh.SetSourceAsset(Sdf.AssetPath("OmniVolumeDensity.mdl"),"mdl")
    sh.SetSourceAssetSubIdentifier("OmniVolumeDensity","mdl")
    T=Sdf.ValueTypeNames
    sh.CreateInput("volume_density_texture",T.Asset).Set(Sdf.AssetPath(str(file)))
    sh.CreateInput("volume_albedo",T.Color3f).Set(Gf.Vec3f(.13,.13,.13))
    sh.CreateInput("volume_density_scale",T.Float).Set(.55)
    terminal=sh.CreateOutput("out",T.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(terminal)
    mat.CreateVolumeOutput("mdl").ConnectToSource(terminal)
    mesh=UsdGeom.Mesh.Define(stage,ship+"/CaptureVolume")
    mesh.CreatePointsAttr([(x,y,z),(a,y,z),(a,b,z),(x,b,z),(x,y,c),(a,y,c),(a,b,c),(x,b,c)])
    mesh.CreateExtentAttr([(x,y,z),(a,b,c)])
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("isVolume",T.Bool,UsdGeom.Tokens.constant).Set(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh.GetPrim(),file


def render(app, data, stage_path, frame, output):
    import carb
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    context = omni.usd.get_context()
    if not context.open_stage(str(stage_path.resolve())):
        raise FileNotFoundError(stage_path)
    app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    water = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Sea"))
    with np.load(data,allow_pickle=False) as cache:
        z = cache["surface_z_m"][frame-1].ravel()
        control = cache["no_hull_z_m"][frame-1].ravel()
    pts = np.array(water.GetPointsAttr().Get(frame))
    if not np.array_equal(pts[:,2],z):
        raise ValueError("Stage and wave field differ.")
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_current_time(frame/24.)
    timeline.commit()
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode","PathTracing")
    settings.set("/rtx/pathtracing/spp",8)
    settings.set("/rtx/pathtracing/totalSpp",128)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled",True)
    settings.set("/rtx/pathtracing/ptvol/enabled",True)
    smoke=stage.GetPrimAtPath("/World/RMS_Titanic/RTXExhaust")
    if smoke:
        smoke, density=bind_exposure(stage,frame)
    product = rep.create.render_product("/World/Camera",(900,540))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    output.mkdir(parents=True,exist_ok=True)
    try:
        names = ("waves","smoke-hidden","incident-only") if smoke else ("waves","incident-only")
        shot=None
        for name in names:
            if name == "incident-only":
                if smoke:
                    UsdGeom.Imageable(smoke).MakeVisible()
                pts[:,2] = control
                water.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts),frame)
            if name == "smoke-hidden":
                pts[:,2] = z
                water.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts),frame)
                UsdGeom.Imageable(smoke).MakeInvisible()
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=12,pause_timeline=True,delta_time=0.)
            image = np.asarray(rgb.get_data())[:,:,:3].copy()
            if image.shape != (540,900,3) or image.std()<2:
                raise RuntimeError("Missing RTX camera data")
            Image.fromarray(image).save(output/(name+".png"))
            if name=="waves":
                shot=image.copy()
            elif name=="smoke-hidden":
                # This region spans the sky immediately above the four funnel rims.
                delta=(image.astype(float)-shot.astype(float)).mean(axis=2)[98:207,230:636]
                count=int((delta>10).sum())
                report=dict(frame=frame,roi_xyxy=[230,98,636,207],threshold_rgb_levels=10,
                            sky_pixels_darker_with_smoke=count,roi_pixels=int(delta.size),
                            vdb=density.name,display_vdb_sha256=hashlib.sha256(density.read_bytes()).hexdigest(),
                            with_smoke_rgb_sha256=hashlib.sha256(shot.tobytes()).hexdigest(),
                            without_smoke_rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                (output/"smoke-visibility.json").write_text(json.dumps(report,indent=2)+"\n")
                print("Visible exhaust:",count,"sky pixels",flush=True)
                if count<250:
                    raise RuntimeError("RTX volume failed the same-camera smoke visibility check")
    finally:
        rgb.detach(product)
        product.destroy()


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fields",type=Path)
    cli.add_argument("stage",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--frame",type=int,choices=range(1,97),default=72,metavar="1..96")
    a=cli.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"renderer":"PathTracing","multi_gpu":False})
    try:
        render(app,a.fields,a.stage,a.frame,a.output)
    finally:
        app.close(wait_for_replicator=False)
