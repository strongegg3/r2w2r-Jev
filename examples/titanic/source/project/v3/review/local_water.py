"""Vectorised upstream liquid sampling for rigid bodies in the native tank frame (SI)."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def _bracket(axis, x):
    if len(axis)==1:return np.zeros(x.shape,int),np.zeros(x.shape)
    i=np.clip(np.searchsorted(axis,x)-1,0,len(axis)-2)
    return i,np.clip((x-axis[i])/(axis[i+1]-axis[i]),0.,1.)


def _time_bracket(t, t0, interpolate):
    if len(t)==1 or t0<=t[0]:return 0,0,0.
    if t0>=t[-1]:return len(t)-1,len(t)-1,0.
    a=int(np.searchsorted(t,t0,side='right')-1)
    if not interpolate or t0==t[a]:return a,a,0.
    return a,a+1,(t0-t[a])/(t[a+1]-t[a])


@dataclass
class AmbientSample:
    velocity_m_s: np.ndarray
    surface_z_m: np.ndarray
    immersion: np.ndarray         # -1 dry, 0 partial, +1 fully submerged oriented bounding box
    valid: np.ndarray             # measured ambient velocity available
    sample_count: np.ndarray
    method: np.ndarray            # dry, upstream, symmetric, near_surface, missing
    bbox_depth_range_m: np.ndarray  # [least, greatest] surface-minus-corner-Z across oriented corners
    liquid_velocity_rms_m_s: np.ndarray
    source_clock_s: tuple|None=None


def bounds_from_triangles(geometry):
    """Actual local CAD extents, including offsets from URDF origins."""
    with np.load(geometry) as g:
        return np.array([[g[f'tri_{int(k)}'].min((0,1)),g[f'tri_{int(k)}'].max((0,1))] for k in g['template_per_body']])


class LocalWaterEstimator:
    """Inputs use world XYZ metres. Velocities use native int16 mm/s with -32768 empty cells."""
    def __init__(self,x_m,y_m,z_m,surface_x_m,surface_y_m,local_bounds_m,floor_z_m):
        self.grid=tuple(np.asarray(a,float) for a in (x_m,y_m,z_m))
        self.skin=tuple(np.asarray(a,float) for a in (surface_x_m,surface_y_m))
        for a in self.grid+self.skin:
            if a.ndim!=1 or len(a)<1 or not np.isfinite(a).all() or np.any(np.diff(a)<=0):raise ValueError('Expected increasing axes')
        self.cell=np.array([np.median(np.diff(a)) if len(a)>1 else .006 for a in self.grid]);self.d=float(max(self.cell))
        bounds=np.asarray(local_bounds_m,float)
        if bounds.ndim!=3 or bounds.shape[1:]!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>bounds[:,1]):raise ValueError('Expected per-body local min/max XYZ')
        self.mid=bounds.mean(axis=1);self.half=(bounds[:,1]-bounds[:,0])*.5;self.floor=float(floor_z_m)
        self.shape=tuple(len(a) for a in self.grid[::-1])
        self.sign=np.array([(a,b,c) for a in (-1,1) for b in (-1,1) for c in (-1,1)])
        self.horizontal=np.array([(np.cos(k*np.pi/4),np.sin(k*np.pi/4),0) for k in range(8)])

    def _height(self,skin,xy):
        x,y=self.skin;ix,wx=_bracket(x,xy[...,0]);iy,wy=_bracket(y,xy[...,1]);jx=np.minimum(ix+1,len(x)-1);jy=np.minimum(iy+1,len(y)-1)
        return (1-wy)*((1-wx)*skin[iy,ix]+wx*skin[iy,jx])+wy*((1-wx)*skin[jy,ix]+wx*skin[jy,jx])

    def _velocity(self,grid,skin,pts,centres,rotation,active,second=None,alpha=0.):
        query=pts.reshape(-1,3);x,y,z=self.grid;gx,gy,gz=self.cell
        under=self._height(skin,query[:,:2])-query[:,2]
        ok=(under>=0)&(query[:,2]>=self.floor)&np.broadcast_to(active[:,None],pts.shape[:2]).reshape(-1)
        for j,ax in enumerate(self.grid):
            ok&=(query[:,j]>=ax[0]-.5*self.cell[j])&(query[:,j]<=ax[-1]+.5*self.cell[j])
        # Reject points in any current oriented CAD bound. The small allowance
        # accounts for float noise and does not expand small link boxes by a full cell.
        ext=np.einsum('nij,nj->ni',abs(rotation),self.half)+.00015
        for center,rot,half,broad in zip(centres,rotation,self.half,ext):
            ix=np.flatnonzero(ok&np.all(abs(query-center)<=broad,axis=1))
            if len(ix):ok[ix]&=~np.all(abs((query[ix]-center)@rot)<=half+.00015,axis=1)
        selected=np.flatnonzero(ok);answer=np.full((len(query),3),np.nan)
        if not len(selected):return answer.reshape(pts.shape)
        v=query[selected];indices=[];weights=[]
        for j,ax in enumerate(self.grid):
            i,w=_bracket(ax,v[:,j]);indices.append((i,np.minimum(i+1,len(ax)-1)));weights.append((1-w,w))
        total=np.zeros(len(v));value=np.zeros((len(v),3))
        for a,b,c in [(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1)]:
            ix,iy,iz=indices[0][a],indices[1][b],indices[2][c]
            w=weights[0][a]*weights[1][b]*weights[2][c]
            # Exclude disconnected spray above the measured connected-liquid skin.
            below=(z[iz]<=self._height(skin,np.column_stack([x[ix],y[iy]]))+.25*gz)
            for frame,fraction in ((grid,1-alpha),(second,alpha)):
                if frame is None or fraction==0:continue
                raw=frame[iz,iy,ix];good=(raw>-32767).all(axis=1)&np.isfinite(raw).all(axis=1)&below
                tw=w*good*fraction;total+=tw;value+=tw[:,None]*np.where(good[:,None],raw,0)
        usable=total>=.18;answer[selected[usable]]=value[usable]/total[usable,None]*.001
        return answer.reshape(pts.shape)

    def estimate(self,velocity_mm_s,surface_z_m,xyz_m,quat_xyzw,linear_velocity_m_s,previous_ambient_m_s=None,
                 *,next_velocity_mm_s=None,interpolation_weight=0.):
        grid=np.asarray(velocity_mm_s);skin=np.asarray(surface_z_m,float)
        if grid.shape!=self.shape+(3,) or skin.shape!=(len(self.skin[1]),len(self.skin[0])):raise ValueError('Expected native velocity[z,y,x,xyz], skin[y,x]')
        if next_velocity_mm_s is not None and np.shape(next_velocity_mm_s)!=grid.shape:raise ValueError('Velocity bracketing grids differ')
        if not 0<=interpolation_weight<=1 or (interpolation_weight and next_velocity_mm_s is None):raise ValueError('Invalid time interpolation')
        p=np.asarray(xyz_m,float);body=np.asarray(linear_velocity_m_s,float);quat=np.asarray(quat_xyzw,float)
        if p.shape!=self.half.shape or body.shape!=p.shape or quat.shape!=(len(p),4) or not np.isfinite(body).all():raise ValueError('Expected one pose and velocity per CAD body')
        rot=Rotation.from_quat(quat).as_matrix();c=p+np.einsum('nij,nj->ni',rot,self.mid)
        corners=c[:,None,:]+np.einsum('nij,nkj->nki',rot,self.half[:,None,:]*self.sign[None])
        hc=self._height(skin,c[:,:2]);depths=self._height(skin,corners[:,:,:2])-corners[:,:,2]
        extremes=np.column_stack([depths.min(1),depths.max(1)])
        immersion=np.where(extremes[:,1]<=0,-1,np.where(extremes[:,0]>=0,1,0)).astype('i1')
        active=immersion>=0
        def span(d):
            return np.sum(abs(np.einsum('nki,nij->nkj',d,rot))*self.half[:,None,:],axis=2)
        def values(pts):return self._velocity(grid,skin,pts,c,rot,active,next_velocity_mm_s,interpolation_weight)
        def reduce(v):
            good=np.isfinite(v).all(2);n=good.sum(1)
            mean=np.where(good[:,:,None],v,0).sum(1)/np.maximum(n,1)[:,None]
            rms=np.sqrt(np.sum(np.where(good[:,:,None],v,0)**2,axis=(1,2))/np.maximum(n,1))
            return mean,n,rms
        horiz=np.broadcast_to(self.horizontal,(len(p),8,3))
        sides=c[:,None,:]+horiz*(span(horiz)+1.6*self.d)[:,:,None]
        side_h=self._height(skin,sides[:,:,:2]);lo=corners[:,:,2].min(1);hi=corners[:,:,2].max(1)
        wet_mid=(np.maximum(lo,self.floor)+np.minimum(hi,hc))*.5
        sides[:,:,2]=np.maximum(self.floor+.55*self.cell[2],np.minimum(wet_mid[:,None],side_h-.55*self.cell[2]))
        sv=values(sides);side,nside,rs=reduce(sv)
        reference=side
        if previous_ambient_m_s is not None:
            prev=np.asarray(previous_ambient_m_s,float)
            if prev.shape!=p.shape:raise ValueError('Prior ambient velocity needs one XYZ per body')
            reference=np.where(np.isfinite(prev).all(1)[:,None],prev,side)
        relative=body-reference;speed=np.linalg.norm(relative,axis=1)
        direction=relative/np.maximum(speed[:,None],1e-12)
        base=np.eye(3)[np.argmin(abs(direction),axis=1)]
        tangent=np.cross(direction,base);tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-12)
        normal=np.cross(direction,tangent)
        support=span(direction[:,None,:])[:,0]
        up=c+(support+1.6*self.d)[:,None]*direction
        # Two axial stations plus eight oblique upstream probes. Keep the
        # unprojected geometry; partial submersion falls back to liquid-side probes.
        ray=np.stack([tangent,-tangent,normal,-normal],axis=1)
        width=.55*span(ray)+.70*self.d
        front=up[:,None,:]+(width[:,:,None]*ray)
        farther=up+1.5*self.d*direction
        pts=np.concatenate([up[:,None,:],front,farther[:,None,:],farther[:,None,:]+ray*width[:,:,None]],axis=1)
        uv=values(pts);u,nu,ru=reduce(uv)
        upstream=(speed>.015)&(nu>=2)&active;fallback=(~upstream)&(nside>=2)&active
        vel=np.where(upstream[:,None],u,side);n=np.where(upstream,nu,nside)
        valid=upstream|fallback;vel[~valid]=np.nan;vel[~active]=0.
        method=np.full(len(p),'missing',dtype='<U12');method[~active]='dry';method[upstream]='upstream'
        method[fallback]=np.where(immersion[fallback]==0,'near_surface','symmetric')
        return AmbientSample(vel,hc,immersion,valid,n,method,extremes,np.where(valid,np.where(upstream,ru,rs),np.nan))


class NativeAmbientArchive:
    """Native NPZ reader. Causal frame hold by default; opt in to offline interpolation."""
    def __init__(self,flow_path,motion_path,local_bounds_m):
        self.flow=np.load(Path(flow_path));self.motion=np.load(Path(motion_path))
        self.flow_time=self.flow['time_s'];self.skin_time=self.motion['time_s'];self.skins=self.motion['surface_z_m']
        if not len(self.flow_time) or not len(self.skin_time):raise ValueError('Empty source timeline')
        self.estimator=LocalWaterEstimator(*[self.flow[n] for n in ('x_m','y_m','z_m')],self.motion['surface_x_m'],self.motion['surface_y_m'],local_bounds_m,float(self.motion['floor_z_m']))
        self._frames={}
    def _frame(self,i):
        if i not in self._frames:
            if len(self._frames)>=2:self._frames.pop(next(iter(self._frames)))
            self._frames[i]=self.flow[f'velocity_mm_s_{i:04d}']
        return self._frames[i]
    def estimate(self,t_s,xyz_m,quat_xyzw,linear_velocity_m_s,previous_ambient_m_s=None,*,interpolate=False):
        t=float(t_s);i,j,a=_time_bracket(self.flow_time,t,interpolate);k,h,b=_time_bracket(self.skin_time,t,interpolate)
        surface=self.skins[k] if k==h else self.skins[k]*(1-b)+self.skins[h]*b
        result=self.estimator.estimate(self._frame(i),surface,xyz_m,quat_xyzw,linear_velocity_m_s,previous_ambient_m_s,next_velocity_mm_s=self._frame(j) if i!=j else None,interpolation_weight=float(a))
        result.source_clock_s=(float(self.flow_time[i]),float(self.flow_time[j]),float(self.skin_time[k]),float(self.skin_time[h]))
        return result
    def close(self):self.flow.close();self.motion.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
