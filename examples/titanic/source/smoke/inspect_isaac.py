"""Open the baked ship stage in Isaac Sim 5.1 and audit the VDB frame binding."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path(__file__).with_name("Atlantic_Smoke.usda"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "disable_viewport_updates": True})
    try:
        import omni.usd
        from isaacsim.core.version import get_version
        from pxr import UsdGeom, UsdVol

        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(args.stage.resolve())):
            raise RuntimeError("Isaac Sim could not open the smoke stage")
        app.update()
        stage = ctx.get_stage()
        volumes = [p for p in stage.Traverse() if p.IsA(UsdVol.Volume)]
        if len(volumes) != 1:
            raise ValueError("Expected exactly one active exhaust volume in Kit")
        volume = UsdVol.Volume(volumes[0])
        field = UsdVol.OpenVDBAsset.Get(stage, volume.GetFieldPath("density"))
        if not field or field.GetFieldNameAttr().Get() != "density":
            raise ValueError("The simulated density grid is missing")
        samples = field.GetFilePathAttr().GetTimeSamples()
        if samples != list(range(1, 97)) or stage.GetTimeCodesPerSecond() != 24:
            raise ValueError("Expected 96 density fields at 24 fps")
        ship = stage.GetPrimAtPath("/World/RMS_Titanic")
        sequence = hashlib.sha256()
        for frame in samples:
            path = Path(field.GetFilePathAttr().Get(frame).resolvedPath)
            if not path.is_file() or path.name != f"Exhaust_{int(frame):04d}.vdb":
                raise FileNotFoundError(f"Unresolved density at frame {frame}")
            sequence.update(path.read_bytes())
            xform = UsdGeom.XformCache(frame)
            if xform.GetLocalToWorldTransform(volume.GetPrim()) != xform.GetLocalToWorldTransform(ship):
                raise ValueError(f"Smoke registration differs at frame {frame}")
        result = {"isaac_sim": get_version()[0], "active_volumes": len(volumes), "frames": len(samples),
                  "fps": stage.GetFramesPerSecond(), "grid": field.GetFieldNameAttr().Get(),
                  "vdb_sequence_sha256": sequence.hexdigest(),
                  "stage_sha256": hashlib.sha256(args.stage.read_bytes()).hexdigest(),
                  "checks": ["local VDB asset resolved at all 96 times", "ship transform matched at all 96 times"],
                  "scope": "Kit stage readback of the baked gas density. The optical visibility check is a separate RTX render."}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(json.dumps(result), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
