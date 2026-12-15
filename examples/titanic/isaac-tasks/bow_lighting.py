"""Dress the close-up camera with the project sky and a distant linear gravity-wave surface."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt


def dress(stage, sky, angle=218., intensity=680.):
    dome=UsdLux.DomeLight.Get(stage,"/World/Sunset")
    dome.ClearXformOpOrder()
    dome.AddRotateXYZOp().Set(Gf.Vec3f(0,0,angle))
    dome.GetTextureFileAttr().Set(Sdf.AssetPath(sky))
    dome.GetIntensityAttr().Set(intensity)
    for p in stage.Traverse():
        if p.IsA(UsdLux.RectLight):
            l=UsdLux.RectLight(p)
            if "facial" in p.GetName():
                l.GetIntensityAttr().Set(4300)
                l.GetColorAttr().Set(Gf.Vec3f(1,.84,.72))
            elif "fill" in p.GetName():
                l.GetIntensityAttr().Set(420)
            else:
                l.GetIntensityAttr().Set(l.GetIntensityAttr().Get()*2.)
    cam=UsdGeom.Camera.Get(stage,"/World/Camera")
    cam.GetPrim().GetAttribute("xformOp:transform").Set(Gf.Matrix4d(1).SetLookAt(
        Gf.Vec3d(-2.05,-2.10,1.43),Gf.Vec3d(0,-.1,1.34),Gf.Vec3d(0,0,1)).GetInverse())
    cam.GetFocalLengthAttr().Set(51.)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ship/Atlantic_horizon")).MakeInvisible()
    # A logarithmic radial mesh preserves the broad distant horizon and resolves the
    # specular ripples in the closer water. This scenery uses one spatial wave sample.
    radius=np.geomspace(1.,4500.,275)
    a=np.linspace(0,2*np.pi,560,endpoint=False)
    x=radius[:,None]*np.cos(a); y=radius[:,None]*np.sin(a)
    z=np.full_like(x,-13.); dx=np.zeros_like(x); dy=np.zeros_like(y)
    for amp,length,az,phase in ((.20,15.7,25.,.4),(.13,9.3,63.,.2),(.07,5.7,18.,.9),
                               (.033,3.3,49.,2.6),(.018,1.83,87.,.6),(.014,1.67,41.,2.3)):
        k=2*np.pi/length
        kx,ky=k*np.cos(np.deg2rad(az)),k*np.sin(np.deg2rad(az))
        wave=x*kx+y*ky+phase
        z+=amp*np.sin(wave); dx+=amp*kx*np.cos(wave);dy+=amp*ky*np.cos(wave)
    v=np.stack([x,y,z],axis=-1).reshape(-1,3).astype("f4")
    normal=np.stack([-dx,-dy,np.ones_like(z)],axis=-1).reshape(-1,3)
    normal=(normal/np.linalg.norm(normal,axis=1,keepdims=True)).astype("f4")
    grid=np.arange(len(v),dtype=np.int32).reshape(x.shape)
    quads=np.stack([grid[:-1],grid[1:],np.roll(grid[1:],-1,axis=1),np.roll(grid[:-1],-1,axis=1)],axis=2).reshape(-1,4)
    water=UsdGeom.Mesh.Define(stage,"/World/Ship/DistantWindSea")
    water.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    water.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads),4,np.int32)))
    water.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel()))
    water.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal));water.SetNormalsInterpolation("vertex")
    water.CreateSubdivisionSchemeAttr("none")
    water.CreateExtentAttr([Gf.Vec3f(-4500,-4500,-14),Gf.Vec3f(4500,4500,-12)])
    water.CreateDoubleSidedAttr(True)
    mat=UsdShade.Material.Get(stage,"/World/Looks/Atlantic_waves_at_dusk")
    surf=UsdShade.Shader.Get(stage,str(mat.GetPath())+"/Surface")
    surf.GetInput("diffuseColor").Set(Gf.Vec3f(.012,.025,.032))
    surf.GetInput("metallic").Set(.4);surf.GetInput("roughness").Set(.16)
    UsdShade.MaterialBindingAPI.Apply(water.GetPrim()).Bind(mat)
