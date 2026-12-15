"""Density-derived interfaces plus conservative finite-radius optical bubble closures."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from tracker import Tracker, BodyField
from full_tank import FullTank
v2path=Path(__file__).resolve().parents[2]/'v2/air/reconstruct.py'
spec=importlib.util.spec_from_file_location('v2_native_surface',v2path)
v2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
Solids,fill_solid,closed_mesh=v2.Solids,v2.fill_solid,v2.closed_mesh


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
    tank=None
    if args.coarse_density:
        ext=motion['tank_bounds_xyz_m']
        if ext.shape!=(2,3) or abs(ext[0,2]-floor)>1e-5:raise ValueError('Native physical bounds required for deep optical domain')
        tank=FullTank(args.coarse_density,axes,[ext[0,0],ext[1,0],ext[0,1],ext[1,1],floor])
    solids=Solids(args.geometry)
    obstacles=BodyField(solids)
    tracker=Tracker(7109,args.capture_fraction,getattr(args,'surface_tension',.072),args.min_resolved_radius_m)
    metrics=[]; last_centers=None; last_quat=None; prior_sealed=None
    poses=motion['xyz_m'];orientations=motion['quat_xyzw']
    wanted=set(args.mesh_frames) if args.mesh_frames is not None else None
    if probe is not None:probe_t=probe['time_s'];probe_p=probe['xyz_m'];probe_q=probe['quat_xyzw']
    for i,t in enumerate(times):
        counts=hist[f'density_counts_{i:04d}']
        density=ndi.gaussian_filter(counts.astype('f'),args.sigma_m/d,mode='nearest')
        inner=density[(z>z0-.075)&(z<z0-.034),4:-4,4:-4]
        bulk=float(np.median(inner))
        if bulk < .07: raise ValueError(f'Insufficient water samples at {i}: {bulk}')
        field=np.clip(density/bulk,0,2)-.48
        centers=poses[aligned[i]]
        quat=orientations[aligned[i]]
        solid=solids.mask(axes,centers,quat,args.solid_margin_m)
        if probe is None:
            roi_solid=solid
        else:
            j=int(np.argmin(abs(probe_t-t)))
            roi_solid=solids.mask(axes,probe_p[j],probe_q[j],args.solid_margin_m)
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
        level=tank.far_surface(t,z0) if tank is not None else z0
        near_liquid=outside&(z[:,None,None] < level-args.cavity_depth_m)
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
        needs_flow=bool(selected.any() or sealed.any() or len(tracker.r) or (tracker.previous is not None and tracker.previous.any()) or (prior_sealed is not None and prior_sealed.any()))
        if flow is not None: sampler=velocity_sampler(flow,i) if needs_flow else lambda xyz:np.zeros_like(xyz)
        else:
            if not args.control: raise ValueError('Wet runs require a native liquid velocity grid')
            sampler=lambda xyz:np.zeros_like(xyz)
        tracker.update(dt=float(t-times[i-1]) if i else 0.,axes=axes,tstep=i,selected=selected,sealed=sealed,
                       field=field,solid=solid,d=d,flow=sampler,z0=level,previous_centers=last_centers,centers=centers,
                       quat=quat,last_quat=last_quat,obstacles=obstacles,outside=outside)
        depth=float(level-z[np.nonzero(selected)[0]].min()) if selected.any() else 0.
        sealed_cc=ndi.label(sealed)[1]
        metrics.append(dict(frame=i,t_s=float(t),bulk=bulk,far_waterline_m=level,open_cavity_ml=float(selected.sum()*d**3*1e6),
                            open_cavity_depth_mm=depth*1e3,closed_air_ml=float(sealed.sum()*d**3*1e6),
                            closed_air_components=int(sealed_cc),active_secondary_bubbles=len(tracker.r)))
        write_mesh=not args.no_mesh and (wanted is None or i in wanted)
        if tank is not None:
            geometry,depth_metrics=tank.sample(i,t,field,centers,quat,solids,z0,write_mesh)
            metrics[-1].update(depth_metrics)
        elif write_mesh:geometry=closed_mesh(field,axes,floor)
        if write_mesh:
            xyz,tri,wall=geometry
            np.savez_compressed(surfaces/f'frame_{i:04d}.npz',xyz_m=xyz,tri=tri,material_group=wall,time_s=t)
        prior_sealed=sealed;last_centers=centers;last_quat=quat
        if i%15==0 or i==len(times)-1:
            print('AIR_FRAME',i,len(times),metrics[-1],flush=True)
            tracker.save(out/'bubbles_preview.tmp.npz',times[:i+1])
            (out/'bubbles_preview.tmp.npz').replace(out/'bubbles_preview.npz')
    stats=tracker.save(out/'bubbles.npz',times)
    report=dict(frames=len(times),grid_m=d,iso_relative_to_bulk=.48,smoothing_sigma_m=args.sigma_m,
                cavity_cutoff_below_water_m=args.cavity_depth_m,cavity_min_voxels=args.min_voxels,
                    solid_mask_margin_m=args.solid_margin_m,optical_weber_surface_tension_n_m=tracker.tension,quiet_control=args.control,
                    control_uses_wet_path_for_region_only=probe is not None,secondary=stats,series=metrics)
    if tank is not None:
        report['native_tank_bounds_xyz_m']=motion['tank_bounds_xyz_m'].tolist()
        report['fine_centers_minmax_xyz_m']=[[float(a[0]),float(a[-1])] for a in axes]
        report['coarse_centers_minmax_xyz_m']=[[float(a[0]),float(a[-1])] for a in tank.coarse]
        report['coarse_dt_s']=float(np.median(np.diff(tank.times)))
        tank.archive.close()
    (out/'air_report.json').write_text(json.dumps(report,indent=2))
    hist.close();motion.close()
    if flow is not None:flow.close()
    if probe is not None:probe.close()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('density','geometry','motion','out'):p.add_argument('--'+s,required=True)
    p.add_argument('--flow')
    p.add_argument('--coarse-density',help='Synchronized full physical tank density for the optical exterior and deep void audit.')
    p.add_argument('--probe-motion',help='Use this path only as the quiet-control search region; physical solids remain those of --motion.')
    p.add_argument('--last-frame',type=int,help='Inclusive last frame for a short sensitivity study.')
    p.add_argument('--control',action='store_true')
    p.add_argument('--no-mesh',action='store_true')
    p.add_argument('--mesh-frames',type=int,nargs='+',help='Save just these diagnostic meshes while still processing every physics and bubble state.')
    p.add_argument('--sigma-m',type=float,default=.0018)
    p.add_argument('--solid-margin-m',type=float,default=.0020)
    p.add_argument('--capture-fraction',type=float,default=.045)
    p.add_argument('--surface-tension',type=float,default=.072,help='Optical Weber-number gate, N/m; clean room-temperature water prior.')
    p.add_argument('--min-resolved-radius-m',type=float,help='Track physical daughter radii above this cutoff. Unresolved budget is withheld; no small radius is promoted.')
    p.add_argument('--min-voxels',type=int,default=10)
    p.add_argument('--cavity-depth-m',type=float,default=.0045)
    reconstruct(p.parse_args())
