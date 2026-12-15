"""Build a camera-matched release replay from the archived poses and original necklace."""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "project"


def bones(names):
    paths = [["vega_1p_base", "vega_1p_torso_l1", "vega_1p_torso_l2",
              "vega_1p_torso_l3", "arm_center", "vega_1p_head_l1",
              "vega_1p_head_l2", "vega_1p_head_l3"]]
    for side, short in [("right", "R"), ("left", "L")]:
        arm = [name for name in names if f"{short}_arm_l" in name]
        palm = side + "_hand_C_MC"
        paths.append(["arm_center", *arm, short + "_ee", palm])
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            digits = [name for name in names if name.startswith(f"{side}_{finger}_")]
            paths.append([palm, *digits])
    return [[names.index(name) for name in path] for path in paths]


def build():
    src = PROJECT / "v6/physics/palm-inward-hero"
    # NPZ inflates an entire array on each lookup. Load the few fields we use once.
    with np.load(src / "air-motion.npz", allow_pickle=False) as data:
        air = {name: data[name] for name in ("names", "xyz_m", "quat_xyzw")}
    with np.load(src / "sharpa_robot_integrated.npz", allow_pickle=False) as data:
        rig = {name: data[name] for name in ("link_names", "link_world_m", "pad_points_xyz_m")}
    shots = json.loads((PROJECT / "v9/air/camera.json").read_text())["records"]
    destination = HERE / "Handoff/Release_Skeleton.usdc"
    stage = Usd.Stage.CreateNew(str(destination))
    stage.SetStartTimeCode(276)
    stage.SetEndTimeCode(348)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    art = stage.DefinePrim("/Necklace", "Xform")
    art.GetReferences().AddReference("./Handoff_Replay.usdc", "/root")
    settings = [stage.GetPrimAtPath("/Necklace/" + n) for n in air["names"]]
    positions = [ob.GetAttribute("xformOp:translate:handover") for ob in settings]
    rotations = [ob.GetAttribute("xformOp:orient:handover") for ob in settings]
    names = list(rig["link_names"])
    chains = bones(names)
    points = UsdGeom.Points.Define(stage, "/Robot/Joints")
    points.CreateWidthsAttr([0.009] * len(names))
    points.CreateDisplayColorAttr([(0.95, 0.7, 0.3)])
    struts = UsdGeom.BasisCurves.Define(stage, "/Robot/Links")
    struts.CreateTypeAttr("linear")
    struts.CreateWrapAttr("nonperiodic")
    struts.CreateCurveVertexCountsAttr([len(chain) for chain in chains])
    struts.CreateWidthsAttr([0.005])
    struts.SetWidthsInterpolation("constant")
    struts.CreateDisplayColorAttr([(0.3, 0.7, 0.9)])
    pin = UsdGeom.Points.Define(stage, "/Robot/FingerPads")
    pin.CreateWidthsAttr([0.006, 0.006])
    pin.CreateDisplayColorAttr([(0.85, 0.22, 0.24)])
    camera = UsdGeom.Camera.Define(stage, "/Review/Camera")
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(45)
    camera.CreateClippingRangeAttr((0.002, 100))
    cam_xform = camera.AddTransformOp()
    for row in shots:
        f, t = row["full_frame"], row["source_tick480"]
        for j, (p, r) in enumerate(zip(positions, rotations)):
            p.Set(Gf.Vec3d(*map(float, air["xyz_m"][t, j])), f)
            qx, qy, qz, qw = map(float, air["quat_xyzw"][t, j])
            r.Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)), f)
        xyz = rig["link_world_m"][t, :, :3, 3]
        points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz)), f)
        vertices = np.ascontiguousarray(np.concatenate([xyz[chain] for chain in chains]))
        struts.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), f)
        pin.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(rig["pad_points_xyz_m"][t].astype("f4")), f)
        cam_xform.Set(Gf.Matrix4d(*np.array(row["camera_matrix_world"]).T.ravel()), f)
        camera.GetFocalLengthAttr().Set(row["lens_mm"], f)
    stage.GetRootLayer().Save()
    return destination, air, rig, shots


def check(file, air, rig, shots):
    stage = Usd.Stage.Open(str(file))
    assert stage.GetPrimAtPath("/Necklace/Pendant")
    for row in shots:
        frame, tick = row["full_frame"], row["source_tick480"]
        cache = UsdGeom.XformCache(frame)
        for j, name in enumerate(air["names"]):
            transform = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/Necklace/" + name))
            if not np.allclose(transform.ExtractTranslation(), air["xyz_m"][tick, j], rtol=0, atol=1e-8):
                raise ValueError(f"Unexpected {name} position at frame {frame}")
        joints = stage.GetPrimAtPath("/Robot/Joints").GetAttribute("points").Get(frame)
        if not np.array_equal(np.asarray(joints), rig["link_world_m"][tick, :, :3, 3]):
            raise ValueError(f"Unexpected robot joints at frame {frame}")
    print(f"Verified {len(shots)} frames, {len(air['names'])} necklace poses and {len(rig['link_names'])} joint origins per frame.")


if __name__ == "__main__":
    check(*build())
