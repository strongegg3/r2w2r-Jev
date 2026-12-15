"""Reconstruct entrained air from time-aligned native particle density and velocity.

Positive scalar means water. Closed liquid-air interfaces come from density, with
solid occupancy masked. Secondary bubbles represent a bounded fraction of the
volume lost when a measured, atmosphere-connected cavity refills. They are
optical tracers that do not feed pressure back into the native solver.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes


def limits(axis, lo, hi):
    return slice(max(0, int(np.searchsorted(axis, lo, side="left"))),
                 min(len(axis), int(np.searchsorted(axis, hi, side="right"))))


def shape_template(tri, step):
    """Rasterize the actual triangles once in body-local coordinates."""
    lo = tri.min(axis=(0, 1)) - .006
    hi = tri.max(axis=(0, 1)) + .006
    shape = tuple(np.ceil((hi - lo) / step).astype(int) + 1)
    mask = np.zeros(shape, bool)
    edges = np.linalg.norm(np.roll(tri, 1, axis=1) - tri, axis=-1).max(axis=1)
    n = np.maximum(1, np.ceil(edges / (step*.65)).astype(int))
    for size in np.unique(n):
        a,b = np.triu_indices(size+1)
        a,b = a/size, (b-a)/size
        bary = np.column_stack((1-a-b, a, b))
        ts = tri[n == size]
        for chunk in np.array_split(ts, max(1,int(np.ceil(len(ts)*len(bary)/250000)))):
            points = np.einsum('vj,tjk->tvk', bary, chunk).reshape(-1,3)
            index = np.rint((points-lo)/step).astype(int)
            mask[tuple(index.T)] = True
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=1))
    distance = ndi.distance_transform_edt(~mask).astype('f')*step
    return lo,hi,distance


class Solids:
    def __init__(self, geometry):
        data = np.load(geometry)
        self.ids = data['template_per_body']
        self.steps, self.templates = {}, {}
        for i in np.unique(self.ids):
            self.steps[i]=.00055 if i==self.ids[0] else .00035
            self.templates[i] = shape_template(data[f'tri_{i}'],self.steps[i])

    def mask(self, axes, centers, quaternions, margin):
        x,y,z = axes
        out = np.zeros((len(z),len(y),len(x)),bool)
        for i, center, quat in zip(self.ids,centers,quaternions):
            lo,hi,distance = self.templates[i]
            rot=Rotation.from_quat(quat).as_matrix()
            mid=center+rot@((lo+hi)*.5)
            half=np.abs(rot)@((hi-lo)*.5)
            sx,sy,sz = (limits(a,l,h) for a,l,h in zip(axes,mid-half,mid+half))
            if any(s.start==s.stop for s in (sx,sy,sz)):
                continue
            zz,yy,xx=np.meshgrid(z[sz],y[sy],x[sx],indexing='ij')
            local=(np.stack((xx,yy,zz),axis=-1)-center)@rot
            inds=np.moveaxis((local-lo)/self.steps[i],-1,0)
            dist=ndi.map_coordinates(distance,inds,order=1,mode='constant',cval=.01)
            out[sz,sy,sx]|=dist<margin
        return out


def fill_solid(field, mask):
    """Extend neighboring liquid/air into the excluded solid (no false gas shell)."""
    if not mask.any():
        return field
    box=ndi.find_objects(mask.astype(np.uint8))[0]
    box=tuple(slice(max(0,b.start-3),min(n,b.stop+3)) for b,n in zip(box,mask.shape))
    loc=mask[box]
    nn=ndi.distance_transform_edt(loc,return_distances=False,return_indices=True)
    crop=field[box]
    crop[loc]=crop[tuple(nn[:,loc])]
    return field


def closed_mesh(field, axes, floor):
    x,y,z=axes
    d=float(np.median(np.diff(z)))
    # Extend only when the recorded subdomain ends above the real tank floor.
    if z[0]-floor>d*.8:
        field=np.concatenate((np.ones_like(field[:1]),field),axis=0)
        z=np.r_[floor+d*.5,z]
    volume=np.pad(field,1,mode='constant',constant_values=-1.)
    verts,tri,_,_=marching_cubes(volume,0.,allow_degenerate=False)
    v=verts[:,::-1]
    maps=(np.r_[x[0]-d,x,x[-1]+d],np.r_[y[0]-d,y,y[-1]+d],np.r_[floor-d*.5,z,z[-1]+d])
    xyz=np.column_stack([np.interp(v[:,i],np.arange(len(a)),a) for i,a in enumerate(maps)]).astype('f')
    # The analytic observation window is a plane. Do not let particle noise vary
    # the optics of the synthetic cut domain along the left/right/front/back walls.
    for j,axis in enumerate((x,y)):
        xyz[v[:,j]<1.,j]=axis[0]-.5*d
        xyz[v[:,j]>len(axis),j]=axis[-1]+.5*d
    xyz[v[:,2]<1.,2]=floor
    centroid=xyz[tri].mean(axis=1)
    wall=((centroid[:,0]<x[0]+d*.15)|(centroid[:,0]>x[-1]-d*.15)|
          (centroid[:,1]<y[0]+d*.15)|(centroid[:,1]>y[-1]-d*.15)|(centroid[:,2]<floor+d*.3))
    signed=np.einsum('ij,ij->i',xyz[tri[:,0]],np.cross(xyz[tri[:,1]],xyz[tri[:,2]])).sum()
    if signed<0:
        tri=tri[:,[0,2,1]]
    return xyz,tri.astype('i'),wall.astype('B')


def terminal_velocity(radius):
    """Buoyancy equals form drag for a small isolated bubble, with an immobilized interface."""
    v=np.full_like(radius,.12)
    for _ in range(14):
        re=np.maximum(.05,2*radius*v/1.0e-6)
        drag=24/re*(1+.15*re**.687)
        v=np.sqrt((8/3)*9.81*radius/drag)
    return np.minimum(v,.29)


class Tracker:
    def __init__(self, rng_seed, capture_fraction, tension):
        self.rng=np.random.default_rng(rng_seed)
        self.fraction=capture_fraction
        self.tension=tension
        self.xyz=np.empty((0,3))
        self.r=np.empty(0)
        self.ids=np.empty(0,int)
        self.next_id=0
        self.allocated=0.
        self.born_volume=0.
        self.vented_volume=0.
        self.merged_volume=0.
        self.wall_loss=0.
        self.outputs=[]
        self.birth_steps=[]
        self.previous=None

    def update(self, *, dt, axes, tstep, selected, sealed, field, solid, d, flow, z0, previous_centers,centers):
        x,y,z=axes
        viscosity=1e-6
        def voxel(points):
            return np.array([(points[:,j]-a[0])/(a[1]-a[0]) for j,a in [(2,z),(1,y),(0,x)]])
        if len(self.xyz) and dt>0:
            # The measured Eulerian liquid velocity carries small bubbles with the solid wake.
            uv=flow(self.xyz)
            self.xyz+=(uv+np.column_stack((np.zeros((len(self.r),2)),terminal_velocity(self.r))))*dt
            cell=voxel(self.xyz)
            in_bounds=np.all((cell>=0)&(cell<(np.array(field.shape)[:,None]-1)),axis=0)
            collide=ndi.map_coordinates(solid.astype('B'),cell,order=0,mode='constant',cval=0)>0
            if collide.any():
                # Project a crossing tracer to the nearest liquid-side point, if locally reachable.
                # A candidate outward relative to the nearest moving solid is sufficient at this scale.
                for k in np.flatnonzero(collide):
                    nearest=centers[np.argmin(np.linalg.norm(centers-self.xyz[k],axis=1))]
                    direction=self.xyz[k]-nearest
                    direction/=max(np.linalg.norm(direction),1e-8)
                    for h in (1.,2.,3.):
                        candidate=self.xyz[k]+h*d*direction
                        if not ndi.map_coordinates(solid.astype('B'),voxel(candidate[None]),order=0,mode='constant',cval=0)[0]:
                            self.xyz[k]=candidate
                            collide[k]=False
                            break
            cell=voxel(self.xyz)
            liquid=ndi.map_coordinates(field,cell,order=1,mode='constant',cval=-1)>-.03
            resolved_cavity=ndi.map_coordinates(sealed.astype('B'),cell,order=0,mode='constant',cval=0)>0
            air_or_vent=(~liquid|resolved_cavity)&in_bounds&~collide
            vol=(4*np.pi/3)*self.r**3
            self.vented_volume+=vol[air_or_vent].sum()
            self.wall_loss+=vol[(~in_bounds)|collide].sum()
            keep=in_bounds&~collide&~air_or_vent
            self.xyz,self.r,self.ids=self.xyz[keep],self.r[keep],self.ids[keep]
        if self.previous is not None and dt>0:
            # Refilled cavity voxels next to new liquid are potential bubble fragments. Do not
            # allocate vanished air inside solid geometry or air which is still resolved.
            candidates=self.previous&~selected&~sealed&(field>.04)&~solid
            q=np.argwhere(candidates)
            if len(q):
                pts=np.column_stack((x[q[:,2]],y[q[:,1]],z[q[:,0]]))
                vel=flow(pts)
                speed=np.linalg.norm(vel,axis=1)
                # Gravity-only static noise has no cavity and fails the inertia/capillarity gate.
                we=1000.*speed**2*(2*d)/self.tension
                re=speed*d/viscosity
                eligible=(we>1.)&(re>50.)&(pts[:,2]<z0-1.8*d)
                q=q[eligible];pts=pts[eligible];we=we[eligible]
                budget=self.fraction*len(q)*d**3
                self.allocated+=budget
                if budget>0 and len(q):
                    limit=min(220,int(np.ceil(budget/((4*np.pi/3)*(.00058**3)))))
                    radii=np.clip(self.rng.lognormal(np.log(.00068),.40,size=limit),.00033,.0014)
                    vol=(4*np.pi/3)*radii**3
                    radii=radii[np.cumsum(vol)<=budget]
                    if len(radii):
                        # Favor strongly strained refill; short-range position jitter lies within source voxel.
                        weights=np.sqrt(we);weights/=weights.sum()
                        idx=self.rng.choice(len(q),size=len(radii),replace=True,p=weights)
                        sample=pts[idx]+self.rng.uniform(-.31*d,.31*d,(len(idx),3))
                        cell=voxel(sample)
                        valid=(ndi.map_coordinates(field,cell,order=1,mode='nearest')>.02)&(ndi.map_coordinates(solid.astype('B'),cell,order=0,mode='nearest')==0)
                        sample,radii=sample[valid],radii[valid]
                        self.born_volume+=(4*np.pi/3)*(radii**3).sum()
                        self.xyz=np.vstack((self.xyz,sample)); self.r=np.r_[self.r,radii]
                        self.ids=np.r_[self.ids,np.arange(self.next_id,self.next_id+len(radii))]
                        if len(radii): self.birth_steps.append((tstep,len(radii)))
                        self.next_id+=len(radii)
        self.previous=selected
        self.outputs.append((self.ids.copy(),self.xyz.copy(),self.r.copy()))

    def save(self,path,t):
        n=np.array([len(o[0]) for o in self.outputs])
        ids,xyz,radii=(np.concatenate([o[k] for o in self.outputs]) for k in range(3))
        np.savez_compressed(path,time_s=t,offsets=np.r_[0,np.cumsum(n)],id=ids,xyz_m=xyz.astype('f'),r_m=radii.astype('f'),
                            axes_m=np.column_stack((radii,radii,radii)).astype('f'))
        return dict(births=self.next_id,peak_active=int(max(n)),active_final=int(n[-1]),capture_fraction=self.fraction,
                    eligible_gas_budget_ml=self.allocated*1e6,secondary_gas_born_ml=self.born_volume*1e6,
                    secondary_gas_vented_or_rejoined_ml=self.vented_volume*1e6,secondary_gas_lost_to_bounds_ml=self.wall_loss*1e6,
                    final_active_ml=float(4*np.pi/3*(self.r**3).sum()*1e6),birth_steps=self.birth_steps)


def velocity_sampler(flow, frame):
    vv=flow[f'velocity_mm_s_{frame:04d}'].astype(np.float32)
    valid=vv[:,:,:,0]>-32760
    vv[~valid]=0.
    axes=[flow[k] for k in ('z_m','y_m','x_m')]
    weights=ndi.gaussian_filter(valid.astype('f'),.8)
    interp=np.stack([ndi.gaussian_filter(vv[:,:,:,c],.8)/np.maximum(weights,.001)*.001 for c in range(3)],axis=-1)
    def sample(xyz):
        p=np.array([(xyz[:,c]-a[0])/(a[1]-a[0]) for a,c in zip(axes,[2,1,0])])
        return np.column_stack([ndi.map_coordinates(interp[:,:,:,c],p,order=1,mode='nearest') for c in range(3)])
    return sample


def reconstruct(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    surfaces=out/'surface'
    if not args.no_mesh: surfaces.mkdir(exist_ok=True)
    hist=np.load(args.density)
    motion=np.load(args.motion)
    probe=np.load(args.probe_motion) if getattr(args,'probe_motion',None) else None
    flow=np.load(args.flow) if args.flow else None
    axes=[hist[k] for k in ('x_m','y_m','z_m')]
    x,y,z=axes;d=float(np.mean(np.diff(x)))
    all_times=hist['time_s']
    last=getattr(args,'last_frame',None)
    times=all_times if last is None else all_times[:last+1]
    aligned=np.array([int(np.argmin(abs(motion['time_s']-t))) for t in times])
    if np.max(abs(motion['time_s'][aligned]-times))>1e-5: raise ValueError('Unsynchronized motion/density')
    if flow is not None and not np.allclose(all_times,flow['time_s'],rtol=0,atol=1e-5): raise ValueError('Unsynchronized flow')
    if not np.allclose(np.diff(y),d,atol=1e-6) or not np.allclose(np.diff(z),d,atol=1e-6):raise ValueError('Expected isotropic histogram grid')
    z0=float(motion['water_z_m']);floor=float(motion['floor_z_m'])
    solids=Solids(args.geometry)
    tracker=Tracker(7109,args.capture_fraction,getattr(args,'surface_tension',.072))
    metrics=[]; last_centers=None; prior_sealed=None
    for i,t in enumerate(times):
        counts=hist[f'density_counts_{i:04d}']
        density=ndi.gaussian_filter(counts.astype('f'),args.sigma_m/d,mode='nearest')
        inner=density[(z>z0-.075)&(z<z0-.034),4:-4,4:-4]
        bulk=float(np.median(inner))
        if bulk < .07: raise ValueError(f'Insufficient water samples at {i}: {bulk}')
        field=np.clip(density/bulk,0,2)-.48
        centers=motion['xyz_m'][aligned[i]]
        solid=solids.mask(axes,centers,motion['quat_xyzw'][aligned[i]],args.solid_margin_m)
        if probe is None:
            roi_solid=solid
        else:
            j=int(np.argmin(abs(probe['time_s']-t)))
            roi_solid=solids.mask(axes,probe['xyz_m'][j],probe['quat_xyzw'][j],args.solid_margin_m)
        field=fill_solid(field,solid)
        empty=(field<0)&~solid
        seed=np.zeros_like(empty); seed[-1]=empty[-1]
        outside=ndi.binary_propagation(seed,mask=empty)
        interior=empty&~outside
        # Ignore seams touching crop walls and reject tiny isolated interparticle holes.
        lb,num=ndi.label(interior)
        sizes=np.bincount(lb.ravel(),minlength=num+1)
        good=sizes>=args.min_voxels
        good[0]=False
        boundary=np.unique(np.concatenate((lb[0].ravel(),lb[-1].ravel(),lb[:,:,0].ravel(),lb[:,:,-1].ravel(),lb[:,0].ravel(),lb[:,-1].ravel())))
        good[boundary]=False
        sealed=good[lb]
        # Discard orphan atmospheric voids unrelated to the falling body and static density pores.
        if np.any(sealed):
            near=ndi.binary_dilation(roi_solid,iterations=max(2,int(.024/d)))
            if prior_sealed is not None: near|=ndi.binary_dilation(prior_sealed,iterations=3)
            retained=np.unique(lb[sealed&near]); good[:]=False; good[retained]=True;good[0]=False
            sealed=good[lb]
        field[interior&~sealed]=.04
        near_liquid=outside&(z[:,None,None] < z0-args.cavity_depth_m)
        near_liquid[:,:,:4]=False;near_liquid[:,:,-4:]=False
        near_liquid[:,:4]=False;near_liquid[:,-4:]=False
        lc,nc=ndi.label(near_liquid)
        sizes=np.bincount(lc.ravel(),minlength=nc+1)
        good=sizes>=args.min_voxels
        good[0]=False
        # Keep an incursion that intersects the body or its immediate wake. Every proposed
        # source must still have a continuous topological route to the atmosphere.
        near=ndi.binary_dilation(roi_solid,iterations=max(2,int(.011/d)))
        touched=np.unique(lc[near&near_liquid]);allow=np.zeros(len(good),bool);allow[touched]=True
        selected=(good&allow)[lc]
        selected&=~solid
        if flow is not None: sampler=velocity_sampler(flow,i)
        else:
            if not args.control: raise ValueError('Wet runs require a native liquid velocity grid')
            sampler=lambda xyz:np.zeros_like(xyz)
        tracker.update(dt=float(t-times[i-1]) if i else 0.,axes=axes,tstep=i,selected=selected,sealed=sealed,
                       field=field,solid=solid,d=d,flow=sampler,z0=z0,previous_centers=last_centers,centers=centers)
        depth=float(z0-z[np.nonzero(selected)[0]].min()) if selected.any() else 0.
        sealed_cc=ndi.label(sealed)[1]
        metrics.append(dict(frame=i,t_s=float(t),bulk=bulk,open_cavity_ml=float(selected.sum()*d**3*1e6),
                            open_cavity_depth_mm=depth*1e3,closed_air_ml=float(sealed.sum()*d**3*1e6),
                            closed_air_components=int(sealed_cc),active_secondary_bubbles=len(tracker.r)))
        if not args.no_mesh:
            xyz,tri,wall=closed_mesh(field,axes,floor)
            np.savez_compressed(surfaces/f'frame_{i:04d}.npz',xyz_m=xyz,tri=tri,material_group=wall,time_s=t)
        prior_sealed=sealed;last_centers=centers
        if i%15==0 or i==len(times)-1:
            print('AIR_FRAME',i,len(times),metrics[-1],flush=True)
            tracker.save(out/'bubbles_preview.tmp.npz',times[:i+1])
            (out/'bubbles_preview.tmp.npz').replace(out/'bubbles_preview.npz')
    stats=tracker.save(out/'bubbles.npz',times)
    report=dict(frames=len(times),grid_m=d,iso_relative_to_bulk=.48,smoothing_sigma_m=args.sigma_m,
                cavity_cutoff_below_water_m=args.cavity_depth_m,cavity_min_voxels=args.min_voxels,
                    solid_mask_margin_m=args.solid_margin_m,optical_weber_surface_tension_n_m=tracker.tension,quiet_control=args.control,
                    control_uses_wet_path_for_region_only=probe is not None,secondary=stats,series=metrics)
    (out/'air_report.json').write_text(json.dumps(report,indent=2))
    hist.close();motion.close()
    if flow is not None:flow.close()
    if probe is not None:probe.close()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('density','geometry','motion','out'):p.add_argument('--'+s,required=True)
    p.add_argument('--flow')
    p.add_argument('--probe-motion',help='Use this path only as the quiet-control search region; physical solids remain those of --motion.')
    p.add_argument('--last-frame',type=int,help='Inclusive last frame for a short sensitivity study.')
    p.add_argument('--control',action='store_true')
    p.add_argument('--no-mesh',action='store_true')
    p.add_argument('--sigma-m',type=float,default=.0018)
    p.add_argument('--solid-margin-m',type=float,default=.0020)
    p.add_argument('--capture-fraction',type=float,default=.045)
    p.add_argument('--surface-tension',type=float,default=.072,help='Optical Weber-number gate, N/m; clean room-temperature water prior.')
    p.add_argument('--min-voxels',type=int,default=10)
    p.add_argument('--cavity-depth-m',type=float,default=.0045)
    reconstruct(p.parse_args())
