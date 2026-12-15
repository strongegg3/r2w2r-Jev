"""Repository paths and external resources (override with environment variables)."""
import os
from pathlib import Path

from calibrated_scene_reconstruction.core.environment import setting

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"
SAM3D_DIR = Path(setting("SAM3D_DIR", ROOT / "third_party" / "sam-3d-objects"))
POLYHAVEN_DIR = Path(setting("POLYHAVEN_DIR", ROOT / "assets" / "polyhaven"))
ABO_DIR = Path(setting("ABO_DIR", ROOT / "assets" / "abo"))
# robot / end-effector library (assets/robots/README.md); the Dexmate Vega 1P + Sharpa hands assembly (USD with
# weld-wheels, from MagicDexMate) is the robot this repo simulates
ROBOTS_DIR = ROOT / "assets" / "robots"
VEGA_USD = setting("VEGA_USD", str(ROBOTS_DIR / "assemblies/vega_1p_sharpa/vega_1p_sharpa.usd"))
# YCB object scans (google_16k) used as retrieved cousins / distractors; default assumes a sibling checkout
YCB_ROOT = Path(setting("YCB_ROOT", ROOT / "assets/ycb/models"))


def rel(p) -> str:
    """A path as written into data files (indexes, configurations, records): relative to the repository root when it
    lies inside the repository, so sessions and assets move with it; absolute otherwise. Symlinks are kept as they
    are (assets/ycb/models stays under assets/)."""
    a = os.path.abspath(p)
    r = os.path.relpath(a, ROOT)
    return Path(a).as_posix() if r == ".." or r.startswith("../") else Path(r).as_posix()


def resolve(p) -> Path:
    """A path read from a data file: a relative one is taken from the repository root (not the working directory)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
