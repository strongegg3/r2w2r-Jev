"""Compose the baked gas density into the original ship's animated OpenUSD scene.

Run in the Blender 4.5 Python environment, which supplies openvdb and pxr.
"""
from itertools import product
from pathlib import Path

import openvdb
from pxr import Gf, Sdf, Usd, UsdGeom, UsdVol

HERE = Path(__file__).resolve().parent
SHIP_PATH = "/World/RMS_Titanic"
SMOKE_PATH = SHIP_PATH + "/SimulatedExhaust"
FILM_FRAMES = range(1, 97)


def density_bounds(path):
    grid = openvdb.readGridMetadata(str(path), "density")
    lo = grid.metadata["file_bbox_min"]
    hi = grid.metadata["file_bbox_max"]
    if not grid.metadata["file_voxel_count"] or grid.gridClass != openvdb.GridClass.FOG_VOLUME:
        raise ValueError(f"Missing fog density: {path.name}")
    corners = [grid.transform.indexToWorld(p) for p in product(*[
        (a - 0.5, b + 0.5) for a, b in zip(lo, hi)
    ])]
    return [Gf.Vec3f(*map(min, zip(*corners))), Gf.Vec3f(*map(max, zip(*corners)))]


def main():
    source = "../scenes/Ship/Titanic_Atlantic.usdc"
    output = HERE / "Atlantic_Smoke.usda"
    stage = Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths = [source]
    ship = stage.GetPrimAtPath(SHIP_PATH)
    if not ship:
        raise FileNotFoundError("Extract the complete ship scene next to the smoke directory")
    for i in range(1, 4):
        old = stage.GetPrimAtPath(f"{SHIP_PATH}/Coal_exhaust_{i}")
        if not old:
            raise ValueError("Expected the three original exhaust branches")
        old.SetActive(False)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(96)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    volume = UsdVol.Volume.Define(stage, SMOKE_PATH)
    density = UsdVol.OpenVDBAsset.Define(stage, SMOKE_PATH + "/density")
    density.CreateFieldNameAttr("density")
    volume.CreateFieldRelationship("density", density.GetPath())
    for frame in FILM_FRAMES:
        local = f"frames/Exhaust_{frame:04d}.vdb"
        bounds = density_bounds(HERE / local)
        if frame == 1:
            density.CreateFilePathAttr().Set(Sdf.AssetPath(local))
            volume.CreateExtentAttr().Set(bounds)
        density.GetFilePathAttr().Set(Sdf.AssetPath(local), frame)
        volume.GetExtentAttr().Set(bounds, frame)
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(output))
    fields = [p for p in reopened.Traverse() if p.IsA(UsdVol.OpenVDBAsset)]
    if len(fields) != 1:
        raise ValueError("The ship must have a single active simulated density field")
    files = UsdVol.OpenVDBAsset(fields[0]).GetFilePathAttr()
    if files.GetTimeSamples() != list(FILM_FRAMES):
        raise ValueError("Incomplete VDB timeline")
    for frame in FILM_FRAMES:
        resolved = Path(files.Get(frame).resolvedPath)
        if not resolved.is_file() or resolved.parent != HERE / "frames":
            raise ValueError(f"Density frame did not resolve locally: {frame}")
        cache = UsdGeom.XformCache(frame)
        if cache.GetLocalToWorldTransform(reopened.GetPrimAtPath(SMOKE_PATH)) != cache.GetLocalToWorldTransform(reopened.GetPrimAtPath(SHIP_PATH)):
            raise ValueError(f"Smoke transform diverged from the ship: {frame}")
    print("Verified 96 ship-relative fields in", output.name)


if __name__ == "__main__":
    main()
