"""Measure pendant-first bed contact from the CAD and recorded rigid-body poses."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent


def check(motion):
    with np.load(motion, allow_pickle=False) as take:
        xyz = take["xyz_m"]
        quat = take["quat_xyzw"]
        floor = float(take["floor_z_m"])
        names = take["names"].tolist()
    if names != ["Pendant", *[f"Link_{i:03}" for i in range(84)]]:
        raise ValueError("Unexpected body order")
    clearance = np.empty(xyz.shape[:2])
    with np.load(ROOT / "v2/physics/material_geometry.npz", allow_pickle=False) as cad:
        templates = cad["template_per_body"]
        for template in np.unique(templates):
            ids = np.flatnonzero(templates == template)
            verts = np.unique(cad[f"tri_{template}"].reshape(-1, 3), axis=0)
            hull = verts[ConvexHull(verts).vertices]
            world_up = Rotation.from_quat(quat[:,ids].reshape(-1,4)).as_matrix()[:,2,:]
            lowest = (world_up @ hull.T).min(axis=1).reshape(len(xyz),len(ids))
            clearance[:,ids] = xyz[:,ids,2] + lowest - floor
    hits = clearance <= 0.001
    pendant = np.flatnonzero(hits[:,0])
    links = np.flatnonzero(hits[:,1:].any(axis=1))
    if not len(pendant) or not len(links):
        raise ValueError("This take does not contain both bed approaches")
    print(f"First CAD within 1 mm: pendant sample {pendant[0]}, earliest chain sample {links[0]} (120 Hz)")
    print(f"Smallest clearance {clearance.min()*1000:.3f} mm; {hits[-1,1:].sum()} links within 1 mm at end")
    if motion.resolve() == (ROOT / "v11/water/trial4/motion.npz").resolve():
        if (pendant[0],links[0]) != (172,177):
            raise ValueError("Supplied production cache disagrees with recorded event order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, nargs="?", default=ROOT / "v11/water/trial4/motion.npz")
    check(parser.parse_args().motion)
