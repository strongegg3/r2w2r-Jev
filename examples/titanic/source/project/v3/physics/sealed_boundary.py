"""Water-side numerical bed treatment, exact half-space tank boundaries and native conservation measurements."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

def planes(stage,hx,hy,floor,native_collision):
    from pxr import UsdGeom,Gf
    for name,pos,rx,ry in [('Floor',(0,0,floor),0,0),('XMinus',(-hx,0,0),0,90),('XPlus',(hx,0,0),0,-90),
            ('YMinus',(0,-hy,0),-90,0),('YPlus',(0,hy,0),90,0)]:
        face=UsdGeom.Plane.Define(stage,'/World/Tank/'+name);face.CreateAxisAttr('Z')
        face.CreateWidthAttr(10.);face.CreateLengthAttr(10.)
        face.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if rx:face.AddRotateXOp().Set(rx)
        if ry:face.AddRotateYOp().Set(ry)
        native_collision(face,.00035)

class ResolvedBed:
    """Keep at least the measured support of two liquid layers under the numerical water boundary."""
    def __init__(self,geometry,floor,spacing,mode):
        self.floor=floor;self.spacing=spacing;self.mode=mode
        g=np.load(geometry);ids=g['template_per_body']
        self.vertices={}
        for k in np.unique(ids):
            tri=g[f'tri_{k}'][g[f'slot_{k}']==(2 if k==0 else 1)]
            p=np.unique(tri.reshape(-1,3),axis=0)
            if k==0:
                # Signed extremum of all three actual rectangular bail rails.
                for center,dim in [([-.0021,0,.0184],[.0014,.002,.0082]),([.0021,0,.0184],[.0014,.002,.0082]),([0,0,.0223],[.0052,.002,.0014])]:
                    corners=np.array(np.meshgrid(*[[-.5,.5]]*3)).reshape(3,-1).T*np.array(dim)+center
                    p=np.vstack([p,corners])
            self.vertices[k]=p[ConvexHull(p).vertices],np.flatnonzero(ids==k)
        self.peak=0.;self.last=np.zeros(len(ids));self.minimum_gap=np.inf
    def correct(self,target):
        rotated=Rotation.from_quat(target[:,3:]).as_matrix();low=np.zeros(len(target))
        for p,ids in self.vertices.values():
            low[ids]=target[ids,2]+(rotated[ids,2,:]@p.T).min(1)
        gap=low-self.floor
        # Smooth maximum between the physical lower surface and two original
        # particle spacings. Both the offset and its derivative vanish above 2.5h.
        h=2*self.spacing;band=self.spacing
        s=np.clip((h+.5*band-gap)/band,0,1)
        off=np.where(gap<h-.5*band,h-gap,.5*band*s*s)
        if self.mode=='unmodified':off*=0
        self.peak=max(self.peak,float(off.max()));self.last=off;self.minimum_gap=min(self.minimum_gap,float((gap+off).min()))
        target[:,2]+=off
        return target

class Ledger:
    def __init__(self,hx,hy,floor,mass,dt,out):
        self.hx,self.hy,self.floor,self.mass,self.dt=hx,hy,floor,mass,dt
        self.out=Path(out);self.start=None;self.ref_energy=None;self.bad=0
        self.stream=(self.out/'native-water-ledger.jsonl').open('w',buffering=1)
    def sample(self,t,cloud,vel,jewelry_center):
        if round(t/self.dt)%12:return
        x,y,z=cloud.T;hx,hy,floor=self.hx,self.hy,self.floor
        eps=.005
        out=[x< -hx-eps,x>hx+eps,y< -hy-eps,y>hy+eps,z<floor-eps]
        escaped=np.logical_or.reduce(out)
        if self.start is None:self.start=(~escaped).copy()
        new=escaped&self.start
        edge=np.abs(x)<hx+.0005;edge&=np.abs(y)<hy+.0005;edge&=z>=floor-.0005
        speed=np.einsum('ij,ij->i',vel,vel)
        kinetic=float(np.sum(speed[self.start],dtype='f8')*.5*self.mass)
        retained_energy=float(np.sum(speed[edge&self.start],dtype='f8')*.5*self.mass)
        if self.ref_energy is None:self.ref_energy=kinetic
        roi=np.sum((cloud-jewelry_center)**2,axis=1)<.075**2
        row=dict(time_s=t,all_particles=len(cloud),original_in_tank=int(self.start.sum()),within_05mm=int(edge.sum()),
            below_floor_5mm=int(out[4].sum()),outside_by_face_5mm_xyz=[int(np.count_nonzero(v&self.start)) for v in out],
            new_outside_any_5mm=int(new.sum()),above_recorded_z065=int((z>.065).sum()),mass_kg=len(cloud)*self.mass,
            initial_survivor_z_sum_m=float(np.sum(z[self.start],dtype='f8')),
            total_native_particle_KE_J=kinetic,in_tank_05mm_native_KE_J=retained_energy,
            near_pendant_75mm_native_KE_J=float(np.sum(speed[roi&self.start],dtype='f8')*.5*self.mass),
            native_speed_p99_m_s=float(np.sqrt(np.quantile(speed[::16],.99))),max_particle_speed_m_s=float(np.sqrt(speed.max())),
            spatial_min=cloud.min(0).tolist(),spatial_max=cloud.max(0).tolist())
        self.stream.write(json.dumps(row)+'\n')
        exceeded=(new.sum()>max(20,.0005*self.start.sum()) or retained_energy>self.ref_energy+.55)
        self.bad=(self.bad+1) if exceeded else 0
        if self.bad>=4:
            ids=np.flatnonzero(new)[:12000];np.savez_compressed(self.out/'leak-evidence.npz',time_s=t,id=ids,xyz_m=cloud[ids],velocity_m_s=vel[ids])
            (self.out/'conservation-rejected.json').write_text(json.dumps(row,indent=2))
            raise RuntimeError('Saved native liquid loss or sustained energy amplification before long-tail simulation')
