"""Attach the released character meshes to measured PhysX body poses in a new USD layer."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils, Vt


def build(assets, motion, output):
    assets, motion, output = assets.resolve(), motion.resolve(), output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        raise FileExistsError(output)
    with np.load(motion, allow_pickle=False) as samples:
        names = samples["names"].astype(str).tolist()
        states = samples["world_m"]
        ref = samples["reference_world_m"]
        seconds = samples["time_s"]
    with np.load(assets/"cloth_binding.npz", allow_pickle=False) as data:
        bind = {n:data[n] for n in data.files}
    rig_names = bind["names"].astype(str).tolist()
    if not set(rig_names)<=set(names) or ref.shape!=(len(names),4,4):
        raise ValueError("Rig names or reference transforms differ from the released cast")
    indices=[names.index(name) for name in rig_names]
    ref, states=ref[indices],states[:,indices]
    if states.shape!=(len(seconds),len(rig_names),4,4) or not np.isfinite(states).all() or np.any(np.diff(seconds)<=0):
        raise ValueError("Invalid rigid-body sample data")
    deltas=states@np.linalg.inv(ref)
    frames=1+(seconds-seconds[0])*24
    stage=Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths=[Path(os.path.relpath(assets/"Cast_Set.usdc",output.parent)).as_posix()]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(24.)
    stage.SetFramesPerSecond(24.)
    stage.SetStartTimeCode(float(frames[0]))
    stage.SetEndTimeCode(float(frames[-1]))
    stage.GetRootLayer().customLayerData={"sourceMotionSHA256":hashlib.sha256(motion.read_bytes()).hexdigest(),
                                         "poseSource":"Recorded bodies from the native Isaac Sim PhysX task"}
    for i,name in enumerate(rig_names):
        node=UsdGeom.Xform.Get(stage,"/World/Portrait/"+name)
        if not node:
            raise ValueError(f"Missing visual group {name}")
        op=node.AddTransformOp(opSuffix="solver")
        for frame,delta in zip(frames,deltas[:,i]):
            op.Set(Gf.Matrix4d(*delta.T.ravel()),float(frame))
    for c,path in enumerate(bind["paths"].astype(str)):
        mesh=UsdGeom.Mesh.Get(stage,path)
        pos=np.asarray(mesh.GetPointsAttr().Get()).copy()
        normals=np.asarray(mesh.GetNormalsAttr().Get()).copy()
        weight,joints=bind[f"weights{c}"],bind[f"joints{c}"]
        for frame,delta in zip(frames,deltas):
            points=np.zeros_like(pos)
            normal=np.zeros_like(pos)
            for b,wi in zip(joints,weight.T):
                rot,offset=delta[b,:3,:3],delta[b,:3,3]
                points+=(pos@rot.T+offset)*wi[:,None]
                normal+=(normals@rot.T)*wi[:,None]
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-10)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points),float(frame))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal),float(frame))
            mesh.GetExtentAttr().Set([Gf.Vec3f(*points.min(axis=0).tolist()),Gf.Vec3f(*points.max(axis=0).tolist())],float(frame))
    camera=UsdGeom.Camera.Get(stage,"/World/Camera")
    mount=camera.GetPrim().GetAttribute("xformOp:transform")
    for frame in frames:
        u=float((frame-frames[0])/(frames[-1]-frames[0])) if len(frames)>1 else 0.
        u=u*u*(3.-2.*u)
        eye=(1-u)*np.array([-1.92,-2.55,1.52])+u*np.array([-2.15,-2.12,1.55])
        target=(1-u)*np.array([0.,-.10,1.23])+u*np.array([0.,-.10,1.36])
        mount.Set(Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*eye.tolist()),Gf.Vec3d(*target.tolist()),
                                          Gf.Vec3d(0,0,1)).GetInverse(),float(frame))
        camera.GetFocalLengthAttr().Set(46.+6*u,float(frame))
    stage.GetRootLayer().Save()
    stage=Usd.Stage.Open(str(output))
    _,_,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(output)))
    if unresolved:
        raise RuntimeError(f"Missing stage dependencies: {unresolved}")
    max_error=0.
    for frame,k in zip(frames,range(len(frames))):
        cache=UsdGeom.XformCache(float(frame))
        for i,n in enumerate(rig_names):
            actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Portrait/"+n))).T@ref[i]
            max_error=max(max_error,float(np.abs(actual-states[k,i]).max()))
    if max_error>1e-6:
        raise ValueError("Visual transforms diverge from the supplied PhysX body motion")
    print(json.dumps({"frames":len(frames),"start":float(frames[0]),"end":float(frames[-1]),"body_links":len(rig_names),
                      "skinned_garments":len(bind["paths"]),"maximum_transform_element_error":max_error,
                      "missing_asset_paths":len(unresolved)},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True,help="Folder produced by export_look.py")
    p.add_argument("--motion",type=Path,required=True,help="Freshly solved motion.npz")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    build(a.assets,a.motion,a.out)
