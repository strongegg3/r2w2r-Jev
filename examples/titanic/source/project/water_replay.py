"""Rebuild the public OpenUSD water shot from the recorded production samples."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils


ROOT = Path(__file__).resolve().parent


def main(output, take_dir):
    output = output.resolve()
    if output.suffix != ".usdc":
        raise ValueError("Choose a .usdc output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    names = json.loads((ROOT / "sim/rest.json").read_text())["names"]
    rows = json.loads((take_dir / "take.json").read_text())["records"]
    with np.load(take_dir / "take.npz", allow_pickle=False) as take:
        xyz = take["xyz_m"]
        quat = take["quat_xyzw"]
    if xyz.shape != (len(rows), len(names), 3) or quat.shape != (*xyz.shape[:2], 4):
        raise ValueError("Inconsistent names, poses and camera records")
    stage = Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths = [
        Path(os.path.relpath(path, output.parent)).as_posix()
        for path in [ROOT / "asset/necklace.usdc", ROOT / "v11/water/Near_Field_Water.usdc"]
    ]
    stage.SetStartTimeCode(rows[0]["frame"])
    stage.SetEndTimeCode(rows[-1]["frame"])
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    camera = UsdGeom.Camera.Define(stage, "/Review/Photography")
    camera.CreateHorizontalApertureAttr(0.36)
    camera.CreateVerticalApertureAttr(0.45)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.003, 1800))
    camera_op = camera.AddTransformOp()
    transforms = []
    for name in names:
        body = UsdGeom.Xformable(stage.GetPrimAtPath("/root/" + name))
        if not body:
            raise ValueError(f"Missing body {name}")
        body.ClearXformOpOrder()
        translate = body.AddTranslateOp(opSuffix="recorded")
        orient = body.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, "recorded")
        transforms.append((translate, orient))
    floor = rows[0]["floor_z_m"]
    sand = UsdGeom.Mesh.Define(stage, "/Review/Bed")
    sand.CreatePointsAttr([(-3,-3,floor), (3,-3,floor), (3,3,floor), (-3,3,floor)])
    sand.CreateFaceVertexCountsAttr([4])
    sand.CreateFaceVertexIndicesAttr([0,1,2,3])
    sand.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    sand.CreateDisplayColorAttr([(0.36, 0.38, 0.39)])
    for index, row in enumerate(rows):
        frame = row["frame"]
        matrix = np.asarray(row["camera_matrix_world"])
        camera_op.Set(Gf.Matrix4d(*matrix.T.ravel()), frame)
        camera.GetFocalLengthAttr().Set(row["lens_mm"] * 0.01, frame)
        for body, (translate, orient) in enumerate(transforms):
            translate.Set(Gf.Vec3d(*map(float, xyz[index, body])), frame)
            x,y,z,w = map(float, quat[index, body])
            orient.Set(Gf.Quatf(w, Gf.Vec3f(x,y,z)), frame)
    stage.GetRootLayer().Save()

    # Check the composed stage after writing. Sample every camera frame and body.
    stage = Usd.Stage.Open(str(output))
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(output)))
    if len(layers) != 3 or assets or unresolved:
        raise ValueError(f"Unexpected stage dependencies: {assets}, {unresolved}")
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/Review/Photography"))
    water = UsdGeom.Mesh(stage.GetPrimAtPath("/Review/NativeOptics/Water"))
    bubbles = UsdGeom.PointInstancer(stage.GetPrimAtPath("/Review/NativeOptics/Bubbles"))
    if not water or not bubbles or not stage.GetPrimAtPath("/Review/Bed"):
        raise ValueError("Incomplete water scene")
    bodies = [stage.GetPrimAtPath("/root/" + n) for n in names]
    max_p = max_pixel = 0.
    for i,row in enumerate(rows):
        frame = row["frame"]
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        points = np.array([cache.GetLocalToWorldTransform(p).ExtractTranslation() for p in bodies])
        max_p = max(max_p, float(np.max(abs(points - xyz[i]))))
        m = np.array(cache.GetLocalToWorldTransform(camera.GetPrim())).T
        local = (points-m[:3,3]) @ m[:3,:3]
        f = 1080 * camera.GetFocalLengthAttr().Get(frame) / camera.GetHorizontalApertureAttr().Get(frame)
        screen = np.c_[540-f*local[:,0]/local[:,2], 675+f*local[:,1]/local[:,2]]
        max_pixel = max(max_pixel, float(np.max(abs(screen - row["bodies_xy_px"]))))
    if max_p > 1e-6 or max_pixel > 0.025:
        raise ValueError(f"Pose or camera mismatch: {max_p} m, {max_pixel} px")
    print(f"{len(rows)} frames, {len(names)} bodies, pose error {max_p:.2g} m, projection error {max_pixel:.4f} px")
    print(output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Water_Replay.usdc")
    parser.add_argument("--take-dir", type=Path, default=ROOT / "v11/water")
    args = parser.parse_args()
    main(args.out, args.take_dir)
