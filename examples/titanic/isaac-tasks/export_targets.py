"""Sample the bow performance's actor controls as metric world transforms, for Isaac."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def bindings():
    result = {}
    for who in ("Rose", "Jack"):
        result[f"{who}/torso"] = f"{who} torso"
        result[f"{who}/head"] = f"{who} neck rotation"
        for side in ("L", "R"):
            for key, node in (("upperarm", "upper sleeve"), ("forearm", "forearm sleeve"), ("hand", "wrist")):
                result[f"{who}/{side}_{key}"] = f"{who} {side.lower()} {node}"
    return result


def rigid(matrix):
    pos, quat, _ = matrix.decompose()
    result = np.eye(4)
    result[:3,:3] = np.asarray(quat.to_matrix())
    result[:3,3] = pos[:]
    return result


def sample(actors, output):
    names = bindings()
    scene = bpy.context.scene
    palms = []
    for who in ("Rose", "Jack"):
        joints = json.loads((actors / f"{who}-joints.json").read_text())
        for side in ("l", "r"):
            wrist = np.array(joints[side + "-hand"])
            tips = [np.array(joints[f"{side}-finger-{digit}-4"]) - wrist for digit in range(1,6)]
            # The original bow choreography targets a point 56% along the central ray.
            up = np.cross(tips[2], tips[1] - tips[4])
            up /= np.linalg.norm(up)
            palms.append((bpy.data.objects[f"{who} {side} wrist"], .56*tips[2], up*(-1 if side == "r" else 1)))
    poses, centers, normals = [], [], []
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        poses.append([rigid(bpy.data.objects[node].matrix_world) for node in names.values()])
        centers.append([np.asarray(obj.matrix_world)[:3,:3]@offset+np.asarray(obj.matrix_world)[:3,3] for obj,offset,_ in palms])
        normals.append([rigid(obj.matrix_world)[:3,:3]@normal for obj,_,normal in palms])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, names=np.array(list(names)), world_m=np.array(poses),
                        time_s=np.arange(len(poses))/24., palm_m=np.array(centers),
                        palm_normal=np.array(normals), palm_names=np.array(["Rose/L","Rose/R","Jack/L","Jack/R"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    sample(args.actors, args.out)
