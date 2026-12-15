"""Render the cached smoke in Isaac Sim 5.1 with its RTX path tracer."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bind_frame(stage, frame):
    """An identity-transform mesh bounds the VDB in the ship's local metric frame."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdVol
    ship = "/World/RMS_Titanic"
    volume = UsdVol.Volume.Get(stage, ship + "/SimulatedExhaust")
    density = UsdVol.OpenVDBAsset.Get(stage, volume.GetFieldPath("density"))
    selected = Path(density.GetFilePathAttr().Get(frame).resolvedPath)
    if not selected.is_file() or selected.name != f"Exhaust_{frame:04d}.vdb":
        raise ValueError(f"Could not resolve the selected density at {frame}")
    display = HERE / "rtx-density" / selected.name
    if not display.is_file():
        raise FileNotFoundError("Generate the RTX display cache with rtx_density.py: " + display.name)
    (x0,y0,z0),(x1,y1,z1) = volume.GetExtentAttr().Get(frame)
    volume.MakeInvisible()
    mat = UsdShade.Material.Define(stage, "/World/Looks/BoilerGas")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
    shader.SetSourceAsset(Sdf.AssetPath("OmniVolumeDensity.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniVolumeDensity", "mdl")
    T = Sdf.ValueTypeNames
    shader.CreateInput("volume_density_texture", T.Asset).Set(Sdf.AssetPath(str(display)))
    shader.CreateInput("volume_albedo", T.Color3f).Set(Gf.Vec3f(.13,.13,.13))
    shader.CreateInput("volume_density_scale", T.Float).Set(.55)
    output = shader.CreateOutput("out", T.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(output)
    mat.CreateVolumeOutput("mdl").ConnectToSource(output)

    mesh = UsdGeom.Mesh.Define(stage, ship + "/RTX_Exhaust")
    mesh.CreatePointsAttr([(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
                           (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)])
    mesh.CreateExtentAttr([(x0,y0,z0),(x1,y1,z1)])
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("isVolume", T.Bool, UsdGeom.Tokens.constant).Set(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    camera = UsdGeom.Camera.Define(stage, "/World/BoilerCamera")
    pose = UsdGeom.XformCache(frame).GetLocalToWorldTransform(stage.GetPrimAtPath(ship))
    eye = pose.Transform(Gf.Vec3d(9,-163,41))
    target = pose.Transform(Gf.Vec3d(9,0,38))
    camera.AddTransformOp().Set(Gf.Matrix4d(1).SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())
    camera.CreateFocalLengthAttr(39)
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(18)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.1,10000))
    return selected, mesh, camera.GetPath().pathString


def render(app, args):
    import carb
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(HERE / "Atlantic_Smoke.usda")):
        raise RuntimeError("Could not open the ship and VDB stage")
    app.update()
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_current_time(args.frame / 24.0)
    timeline.commit()
    cfg = carb.settings.get_settings()
    cfg.set("/rtx/rendermode", "PathTracing")
    cfg.set("/rtx/pathtracing/ptvol/enabled", True)
    cfg.set("/rtx/pathtracing/spp", 8)
    cfg.set("/rtx/pathtracing/totalSpp", 128)

    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    selected, mesh, camera = bind_frame(stage, args.frame)
    size = (800,400)
    product = rep.create.render_product(camera, size)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    try:
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=12, pause_timeline=True, delta_time=0.)
        pixels = np.asarray(rgb.get_data())
        if pixels.shape[:2] != size[::-1] or pixels[:, :, :3].std() < 1:
            raise RuntimeError("Missing RTX camera pixels")
        smoke = pixels[:, :, :3].copy()
        report = {"frame":args.frame, "width":size[0], "height":size[1],
                  "renderer":"Isaac Sim RTX PathTracing", "vdb":selected.name,
                  "vdb_sha256":hashlib.sha256(selected.read_bytes()).hexdigest(),
                  "rtx_display_vdb_sha256":hashlib.sha256((HERE/"rtx-density"/selected.name).read_bytes()).hexdigest()}
        if args.check_visibility:
            mesh.MakeInvisible()
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=12, pause_timeline=True, delta_time=0.)
            clear = np.asarray(rgb.get_data())[:, :, :3]
            # Look above the funnel rims in this camera; compare to the same lighting & ship.
            darkening = (clear.astype(float)-smoke.astype(float)).mean(axis=2)
            region = darkening[95:200,50:730]
            pixels_darker = int((region > 10).sum())
            if pixels_darker < 600:
                raise RuntimeError(f"VDB optical check failed: {pixels_darker} visibly darkened sky pixels")
            report["volume_visibility"] = {
                "roi_xyxy":[50,95,730,200], "threshold_rgb_levels":10,
                "pixels_darker":pixels_darker, "roi_pixels":int(region.size),
                "peak_mean_channel_darkening":float(region.max()),
                "clear_pixel_sha256":hashlib.sha256(clear.tobytes()).hexdigest(),
                "smoke_pixel_sha256":hashlib.sha256(smoke.tobytes()).hexdigest()}
            print("Smoke-darkened sky pixels:", pixels_darker, flush=True)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(smoke).save(args.out)
        if args.report:
            report["png_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
            args.report.parent.mkdir(exist_ok=True, parents=True)
            args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        print(f"RTX path tracing: {selected.name}, frame {args.frame}, {args.out.name}", flush=True)
    finally:
        rgb.detach(product)
        product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, default=49, choices=range(1,97), metavar="1..96")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="Write a JSON record of this render and its visibility check")
    parser.add_argument("--check-visibility", action="store_true", help="Also render the same view with the volume hidden")
    options = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless":True,"renderer":"PathTracing","multi_gpu":False,"active_gpu":0})
    try:
        render(app, options)
    finally:
        app.close(wait_for_replicator=False)
