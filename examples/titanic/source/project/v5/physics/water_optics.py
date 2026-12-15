"""Reconstruct the water body and ID-certified flight droplets at the actual PhysX clock."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v3/air'))
from full_tank import make_shell
spec=importlib.util.spec_from_file_location('baseline_air',ROOT/'v2/air/reconstruct.py')
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
H=.00125


def volume(v,f):
    a,b,c=(v[f[:,i]].astype('f8') for i in range(3))
    return float(np.einsum('ij,ij->',a,np.cross(b,c))/6)


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def particle_density(points,axes,particle_volume):
    dims=tuple(len(a) for a in axes[::-1]);lo=np.asarray([a[0] for a in axes])
    pos=(points-lo)/H;ii=np.floor(pos).astype('i4')
    ok=np.all((ii>=0)&(ii<np.array(dims[::-1])-1),axis=1)
    ii=ii[ok];delta=(pos[ok]-ii).astype('f4');counts=np.zeros(dims,np.float32)
    base=(ii[:,2]*dims[1]+ii[:,1])*dims[2]+ii[:,0]
    for dz in (0,1):
        for dy in (0,1):
            for dx in (0,1):
                coeff=(delta[:,0] if dx else 1-delta[:,0])*(delta[:,1] if dy else 1-delta[:,1])*(delta[:,2] if dz else 1-delta[:,2])
                ind=base+dx+dy*dims[2]+dz*dims[2]*dims[1]
                np.add.at(counts.ravel(),ind,coeff)
    return ndi.gaussian_filter(counts,.00178/H,mode='nearest')*(particle_volume/H**3)


def upper(f,z):
    positive=f>=0;k=len(z)-1-np.argmax(positive[::-1],axis=0)
    k=np.clip(k,0,len(z)-2);y,x=np.indices(k.shape)
    a,b=f[k,y,x],f[k+1,y,x]
    return z[k]+H*np.clip(a/np.maximum(a-b,1e-12),0,1)


def signed_mm(f):
    grad=np.sqrt(sum(a*a for a in np.gradient(f,H)))
    return np.clip(1000*f/np.maximum(grad,66.),-10,10).astype('f4')


def separate_main(f,near):
    air=f<0;seed=np.zeros_like(air);seed[-1]=air[-1]
    open_air=ndi.binary_propagation(seed,mask=air);label,n=ndi.label(air&~open_air)
    size=np.bincount(label.ravel(),minlength=n+1);retain=size>=28;retain[0]=False
    adjacent=np.zeros(n+1,bool);adjacent[np.unique(label[near])]=True
    edge=np.unique(np.r_[label[0].ravel(),label[:,0,:].ravel(),label[:,-1,:].ravel(),label[:,:,0].ravel(),label[:,:,-1].ravel()])
    retain[edge]=False;f[air&~open_air&~(retain&adjacent)[label]]=.035
    wet=f>=0;seed[:]=False;seed[0]=wet[0]
    root=ndi.binary_propagation(seed,mask=wet);f[wet&~root]=-.06
    return f


def cohort_surface(local,axes,points,ml_per_particle,track,final_scalar_calibration):
    # The component's volume is fixed by its native membership. Solve the optical
    # threshold against the volume of its triangulated kernel isosurface in metres.
    xmin=points.min(0)-.010;xmax=points.max(0)+.010
    slices=tuple(slice(max(0,a.searchsorted(lo)-1),min(len(a),a.searchsorted(hi)+1)) for a,lo,hi in zip(axes,xmin,xmax))
    if any(s.stop-s.start<4 for s in slices):raise ValueError(('Certified drop beyond recording window',track))
    xx,yy,zz=[a[s] for a,s in zip(axes,slices)]
    z,y,x=np.meshgrid(zz,yy,xx,indexing='ij',sparse=True)
    potential=np.zeros((len(zz),len(yy),len(xx)),'f4');sigma=.00178
    for px,py,pz in points:potential+=np.exp(-.5*((x-px)**2+(y-py)**2+(z-pz)**2)/sigma**2)
    target=len(points)*ml_per_particle*1e-6
    lo=.005;hi=float(potential.max())*.995
    for j in range(12):
        iso=(lo+hi)*.5
        if final_scalar_calibration:
            as_rendered=signed_mm(potential-iso)
            q=np.rint(as_rendered*64).astype('i2');zeros=q==0;q[zeros]=np.where(as_rendered[zeros]>=0,1,-1)
            v,t,_,_=marching_cubes(q.astype('f4'),0,spacing=(H,H,H),allow_degenerate=False)
        else:
            v,t,_,_=marching_cubes(potential,iso,spacing=(H,H,H),allow_degenerate=False)
        observed=abs(volume(v,t))
        if observed>target:lo=iso
        else:hi=iso
    sl=slices[::-1];field=signed_mm(potential-iso)
    # Suppress far-away negative lobes to leave all other water unaffected.
    field[potential<.015]=-10.
    local[sl]=np.maximum(local[sl],field)
    return dict(track_id=track,n_native_ids=int(len(points)),native_volume_ml=target*1e6,isolated_optical_volume_ml=observed*1e6,
                threshold=float(iso),world_native_com_m=points.mean(0).tolist())


class Builder:
    def __init__(self,case,tracks,quiet,out):
        self.case=case;self.out=out;self.raw=case/'particles';self.tracks=json.loads(tracks.read_text())
        self.final_scalar_calibration=case.name not in ('b-full','trial-b')
        f=case/'motion.npz'
        if not f.is_file():f=case/'preview-motion.npz'
        self.motion=np.load(f);self.sub=np.load(case/'submotion.npz');self.lookup={int(t):i for i,t in enumerate(self.sub['tick'])}
        self.ref=self.motion['tank_bounds_xyz_m'];self.floor=float(self.ref[0,2])
        self.z0=float(self.motion['water_z_m']);self.center=np.array(self.tracks['search_center_xy_m'])
        self.particle_volume=float(self.tracks['nominal_particle_volume_m3'])
        self.axes=[np.arange(c-n,c+n+.00001,H) for c,n in zip(self.center,(.10125,.110))]+[np.arange(-.14125,.101251,H)]
        self.x,self.y,self.z=self.axes;self.fx,self.fy=np.meshgrid(self.x,self.y)
        self.radial=np.hypot(self.fx-self.center[0],self.fy-self.center[1])
        def extend(a,l,r):return np.r_[np.arange(a[0]-.005,l,-.005)[::-1],a,np.arange(a[-1]+.005,r,.005)]
        self.xx=extend(self.x,*self.ref[:,0]);self.yy=extend(self.y,*self.ref[:,1]);self.gx,self.gy=np.meshgrid(self.xx,self.yy)
        self.r=np.hypot(self.gx-self.center[0],self.gy-self.center[1])
        self.inside=(slice(self.yy.searchsorted(self.y[0]),self.yy.searchsorted(self.y[0])+len(self.y)),slice(self.xx.searchsorted(self.x[0]),self.xx.searchsorted(self.x[0])+len(self.x)))
        self.edge=smooth(np.minimum.reduce([self.fx-self.x[0],self.x[-1]-self.fx,self.fy-self.y[0],self.y[-1]-self.fy])/.010)
        self.solids=v2.Solids(ROOT/'v2/physics/material_geometry.npz')
        self.quiet=quiet;self.bg=None
        self.drops={}
        for tr in self.tracks['tracks']:
            if tr['qualified']:
                for g in tr['samples']:self.drops.setdefault(int(g['tick']),[]).append((tr['track_id'],g['native_ids']))
        self.bodyvol=np.array([x['volume_m3'] for x in json.loads((ROOT/'v2/physics/materials.json').read_text())['records']])
        self.num=np.array([len(self.x),len(self.y),len(self.z)])
        self.xyarea=np.prod(self.ref[1,:2]-self.ref[0,:2])
        self.initial_mean=float(self.motion['surface_z_m'][0].mean())
        for dest in ('surface480','surface','fields','metrics'):(out/dest).mkdir(parents=True,exist_ok=True)

    def raw_quiet(self,tick):
        sel=(self.quiet/'particles'/f'tick_{tick:04d}.npz') if self.quiet else None
        if sel is None or not sel.is_file():
            if self.bg is None:
                with np.load(self.raw/'tick_0000.npz') as data:self.bg=upper(particle_density(data['xyz_m'],self.axes,self.particle_volume)-.48,self.z)
            return self.bg,'matching_physical_release_before_entry'
        with np.load(sel) as data:return upper(particle_density(data['xyz_m'],self.axes,self.particle_volume)-.48,self.z),'same_tick_empty_native'

    def render(self,tick):
        k=tick//4;frac=(tick%4)/4.;sub=self.lookup[tick]
        p=self.sub['xyz_m'][sub];q=self.sub['quat_xyzw'][sub]
        with np.load(self.raw/f'tick_{tick:04d}.npz') as raw:
            xyz,ids,vel=raw['xyz_m'],raw['id'],raw['velocity_m_s']
        groups=self.drops.get(tick,[]);drop_ids=np.asarray(sorted(set(v for _,g in groups for v in g)),dtype='i4')
        retained=~np.isin(ids,drop_ids) if len(drop_ids) else np.ones(len(ids),bool)
        f=particle_density(xyz[retained],self.axes,self.particle_volume)-.48
        solid=self.solids.mask(self.axes,p,q,.002)
        f=v2.fill_solid(f,solid)
        near=ndi.maximum_filter(solid.astype('u1'),size=(13,13,13))>0
        f=separate_main(f,near)
        qheight,scope=self.raw_quiet(tick);wet=upper(f,self.z)
        calm=ndi.gaussian_filter(wet,5.6);diff=abs(ndi.gaussian_filter(wet-qheight,2.0))
        activity=smooth((diff-.00055)/.00155)*smooth((.104-self.radial)/.021)
        # Surface deviations with local native velocity survive the calm-background denoising.
        moving=xyz[(np.abs(xyz[:,2]-self.z0)<.026)&(np.linalg.norm(vel,axis=1)>.095)]
        if len(moving):
            ix=np.rint((moving[:,0]-self.x[0])/H).astype(int);iy=np.rint((moving[:,1]-self.y[0])/H).astype(int)
            ok=(ix>=0)&(ix<len(self.x))&(iy>=0)&(iy<len(self.y));a=np.zeros_like(calm);a[iy[ok],ix[ok]]=1
            activity=np.maximum(activity,smooth(ndi.gaussian_filter(a,2.8)/.25))
        base=calm+activity*(wet-calm)
        essential=smooth((self.z0-self.z-.004)/.007)[:,None,None]
        weight=np.maximum(activity[None],essential)
        ls=weight*signed_mm(f)+(1-weight)*np.clip(1000*(base[None]-self.z[:,None,None]),-10,10)
        # A positive guard band within the actual recorded wet slab prevents
        # a cropped, unconfirmed gas voxel connecting to the deep tank wall.
        protect=smooth((self.z-self.z[0]-.0025)/.0045)[:,None,None]
        ls=ls*protect+10*(1-protect)
        dropreport=[]
        for track,g in groups:
            indices=np.searchsorted(ids,g)
            assert np.all(ids[indices]==g)
            dropreport.append(cohort_surface(ls,self.axes,xyz[indices],self.particle_volume*1e6,track,self.final_scalar_calibration))
        h0=self.motion['surface_z_m'][k];h1=self.motion['surface_z_m'][min(k+1,len(self.motion['time_s'])-1)]
        h=ndi.gaussian_filter((1-frac)*h0+frac*h1,(.95,1.50))
        interp=RegularGridInterpolator((self.motion['surface_y_m'],self.motion['surface_x_m']),h,bounds_error=False,fill_value=None)
        far=interp((self.gy,self.gx));far+=self.z0-float(np.median(far[self.r>.115]))
        liquid_mid=np.clip((self.z0-p[:,2])/.006+.5,0,1)
        target=self.xyarea*(self.initial_mean-self.floor)+np.dot(self.bodyvol,liquid_mid)
        correction=0.;boundary=[*self.ref[:,0],*self.ref[:,1],self.floor]
        for _ in range(3):
            zfield=(1000*(far[None]+correction*smooth((self.r-.073)/.026)[None]-self.z[:,None,None])).clip(-10,10).astype('f4')
            sy,sx=self.inside
            zfield[:,sy,sx]=zfield[:,sy,sx]*(1-self.edge)+ls*self.edge
            quant=np.rint(zfield*64).astype('i2');zero=quant==0;quant[zero]=np.where(zfield[zero]>=0,1,-1)
            signed=quant.astype('f4')/64
            guard=np.array([self.z[0]-.006,self.z[0]-.003]);zz=np.r_[guard,self.z];extended=np.pad(signed,((2,0),(0,0),(0,0)),constant_values=10)
            v,tri,mat=make_shell(extended,(self.xx,self.yy,zz),boundary,self.floor)
            observed=volume(v,tri);err=target-observed
            if abs(err)*1e6<.18:break
            compens=smooth((self.r-.073)/.026);compens[sy,sx]*=1-self.edge
            correction+=err/np.trapz(np.trapz(compens,self.xx,axis=1),self.yy)
        if abs(err)*1e6>1.2 or abs(correction)>.004:raise ValueError(('Volume',tick,1e6*err,correction))
        path=self.out/'surface480'/f'frame_{tick:04d}.npz'
        np.savez_compressed(path,xyz_m=v,tri=tri,material_group=mat,time_s=tick/480.)
        if tick%4==0:
            import shutil
            shutil.copyfile(path,self.out/'surface'/f'frame_{tick//4:04d}.npz')
        field=self.out/'fields'/f'tick_{tick:04d}.npz'
        np.savez_compressed(field,phi_mm=np.rint(extended*64).astype('i2'),scale_mm=1/64.,x_m=self.xx,y_m=self.yy,z_m=zz,
            floor_m=self.floor,tank_bounds_xyz_m=self.ref,time_s=tick/480.)
        stat=dict(tick=tick,time_s=tick/480.,quiet_reference=scope,closed_main_and_certified_drops=True,captured_drops=dropreport,
            source_case=self.case.name,mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),field_sha256=hashlib.sha256(field.read_bytes()).hexdigest(),
            liquid_optical_volume_m3=observed,volume_target_m3=target,error_ml=err*1e6,calm_outer_correction_mm=correction*1000,
            finite=np.isfinite(v).all().item(),bottom_guard_positive=bool((extended[:3]>0).all()))
        (self.out/'metrics'/f'tick_{tick:04d}.json').write_text(json.dumps(stat,indent=2))
        print(tick,[(g['track_id'],g['n_native_ids']) for g in dropreport],round(1e6*err,4),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('case',type=Path);ap.add_argument('tracks',type=Path)
    ap.add_argument('out',type=Path);ap.add_argument('ticks');ap.add_argument('--quiet',type=Path);a=ap.parse_args()
    b=Builder(a.case.resolve(),a.tracks.resolve(),a.quiet.resolve() if a.quiet else None,a.out.resolve())
    for t in map(int,a.ticks.split(',')):b.render(t)


if __name__=='__main__':main()
