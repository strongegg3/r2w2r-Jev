"""Extract only the initial jewel pose and the two grip targets from the public v27.1 kit."""
import argparse
import hashlib
from pathlib import Path
import shutil
import numpy as np


def prepare(kit, out):
    base = kit / "project/v7/physics-96"
    sources = {"handoff.npz": "155f04784feea627619b744039cae6ac66a29937a8c13ed390044cd9881bd0c1",
               "necklace-support.usdc": "5e18807658c18b873b3d67fbaaeb49cc1341dad0632157bf26a4b1acff690f66"}
    for name, digest in sources.items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected v27.1 source: {name}")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base/"necklace-support.usdc",out/"necklace-support.usdc")
    with np.load(base/"handoff.npz", allow_pickle=False) as ref:
        np.savez_compressed(out/"grips.npz", names=ref["names"], xyz_m=ref["xyz_m"][0],
            quat_xyzw=ref["quat_xyzw"][0], targets_m=np.stack([ref["human_pin"],ref["robot_pin"]],axis=1),
            held_links=[int(ref["rose_link"]),int(ref["robot_link"])])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    prepare(args.kit,args.out)
