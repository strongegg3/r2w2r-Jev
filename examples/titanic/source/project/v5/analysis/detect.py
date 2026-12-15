"""Find returning airborne water bodies using native particle identity, connectivity and velocity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'v3/review'))
from bubble_contacts import distance_from_triangles, inside_solid, templates


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def spacing_links(p,radius):
    tree=cKDTree(p)
    edges=tree.query_pairs(radius,output_type='ndarray')
    matrix=coo_matrix((np.ones(len(edges),dtype='u1'),edges.T),shape=(len(p),len(p))).tocsr()
    return connected_components(matrix,directed=False,return_labels=True)


class Cad:
    def __init__(self,path):
        self.source=path
        geo=np.load(ROOT/'v2/physics/material_geometry.npz')
        self.geometries=templates(geo);self.which=geo['template_per_body']
        with np.load(path) as s:
            ticks=np.rint(s['time_s']*480).astype(int)
            self.lookup={int(t):i for i,t in enumerate(ticks)}
            self.xyz=s['xyz_m'];self.q=s['quat_xyzw']

    def gap(self,tick,points,radius):
        if tick not in self.lookup:return None
        idx=self.lookup[tick];p=self.xyz[idx];q=self.q[idx]
        best=.025+radius
        for body,kind in enumerate(self.which):
            tri,tc,tr,tree,bound,max_tr,basis,projected,projection_lo,projection_hi=self.geometries[kind]
            d=points-p[body];prox=np.flatnonzero(np.linalg.norm(d,axis=1)<bound+best)
            if not len(prox):continue
            rot=Rotation.from_quat(q[body]).as_matrix()
            for local in d[prox]@rot:
                if inside_solid(local@basis,projected,projection_lo,projection_hi):
                    return -radius
                near=tree.query_ball_point(local,best+max_tr)
                if not near:continue
                near=np.asarray(near)
                near=near[np.linalg.norm(tc[near]-local,axis=1)<=best+tr[near]]
                if len(near):best=min(best,float(distance_from_triangles(tri[near],local).min()))
        return best-radius


def analyze_frame(path,opt,cad):
    tick=int(path.stem.split('_')[-1])
    with np.load(path) as z:
        t=float(z['time_s']);p=z['xyz_m'];ids=z['id'];vel=z['velocity_m_s']
    assert abs(t*480-tick)<2e-5
    ell=opt.cell;rad=opt.radius
    region=np.linalg.norm(p[:,:2]-opt.focus_xy,axis=1)<opt.roi+.020
    active=region&(p[:,2]>opt.waterline-5.2*ell)
    pt=p[active];native=ids[active];v=vel[active]
    if not len(pt):return tick,np.empty(0,int),[],dict(tick=tick,particle_count=0)
    count,lbl=spacing_links(pt,opt.connection*ell)
    deep=pt[:,2]<opt.waterline-3.5*ell
    # Liquid comp penetrating the lower surface band is connected to the reservoir.
    main=np.zeros(count,bool);main[np.unique(lbl[deep])]=True
    bulk=main[lbl];poly=pt[bulk]
    if not len(poly):raise ValueError(f'No continuous reservoir in {path}')
    wallbounds=np.asarray(opt.bounds,float)
    tree=cKDTree(poly);tree2=cKDTree(poly[:,:2]);size=np.bincount(lbl,minlength=count)
    branches=[];isolated=Counter()
    candidates=np.flatnonzero(~main)
    for k in candidates:
        idx=np.flatnonzero(lbl==k);xyz=pt[idx];n=len(idx)
        if xyz[:,2].max()<=opt.waterline+ell*.35:continue
        center=xyz.mean(0)
        if np.linalg.norm(center[:2]-opt.focus_xy)>opt.roi:continue
        wallgap=min(xyz[:,0].min()-wallbounds[0],wallbounds[1]-xyz[:,0].max(),xyz[:,1].min()-wallbounds[2],wallbounds[3]-xyz[:,1].max())
        if wallgap<.012:continue
        isolated[str(min(4,n))]+=1
        if n<2 or n>1600:continue
        separation=float(tree.query(xyz,k=1)[0].min()-2*rad)
        # Project the upper envelope of the connected water underneath every material point.
        # A submerged void, or a cavity seen through an overhanging water lip, fails this test.
        plane=[]
        for xy in xyz[:,:2]:
            nbr=tree2.query_ball_point(xy,1.35*ell)
            local=poly[nbr] if nbr else poly[tree2.query(xy,k=3)[1]]
            plane.append(float(local[:,2].max()+rad))
        clearance=xyz[:,2]-rad-np.asarray(plane)
        vgap=float(clearance.min());head=min(float(center[2]-opt.waterline),float(np.median(clearance)))
        if head<=0 or separation<0:continue
        solid=cad.gap(tick,xyz,rad) if cad is not None and n>=opt.min_core else None
        branches.append(dict(tick=tick,time_s=t,id=native[idx].astype(int),p=xyz.astype(float),v=v[idx].astype(float),
            center=center.astype(float),velocity=v[idx].mean(0).astype(float),gap=separation,vertical=vgap,
            solid=solid,wall=float(wallgap),peak_z=float(xyz[:,2].max()),footprint_near_wet=float(np.median(plane))))
    main_ids=np.unique(np.r_[native[bulk],ids[region & ~active & (p[:,2]<=opt.waterline)]])
    stats=dict(tick=tick,particle_count=len(native),objects_by_size_1_2_3_4plus=isolated,qualified_geometry_candidates=len(branches),
               highest_center_over_water_mm=float(1000*(pt[:,2].max()-opt.waterline)))
    return tick,main_ids,branches,stats


def tracks_by_id(frames,maxstep):
    tracks=[];open_indices={}
    for tick in sorted(frames):
        groups=frames[tick];new=[]
        for j,g in enumerate(groups):
            current=set(g['id'].tolist());g['set']=current;links=[]
            for i in open_indices:
                old=tracks[i][-1];shared=len(current&old['set'])
                if tick-old['tick']<=maxstep and shared>=2 and shared/max(1,min(len(current),len(old['set'])))>=.45:
                    links.append((shared/(len(current|old['set'])),shared,i))
            for ratio,n,i in links:new.append((ratio,n,i,j))
        used_i=set();used_j=set();nxt=[]
        # Best identity correspondence resolves joining/splitting components without duplicating material.
        for _,_,i,j in sorted(new,reverse=True):
            if i in used_i or j in used_j:continue
            tracks[i].append(groups[j]);used_i.add(i);used_j.add(j);nxt.append(i)
        for j,g in enumerate(groups):
            if j not in used_j:nxt.append(len(tracks));tracks.append([g])
        open_indices={i:True for i in nxt}
    return tracks


def summarize(track,main_ids,opt,trackid):
    core=set.intersection(*(g['set'] for g in track));first,last=track[0],track[-1]
    fallback=not core
    samples=[];pos=[];vel=[]
    for g in track:
        take=np.isin(g['id'],list(core)) if core else np.ones(len(g['id']),bool)
        c=g['p'][take].mean(0);u=g['v'][take].mean(0);pos.append(c);vel.append(u)
        r=opt.radius
        samples.append(dict(tick=g['tick'],time_s=g['time_s'],id=trackid,native_ids=g['id'].tolist(),
            xyz_m=c.tolist(),velocity_m_s=u.tolist(),component_com_m=g['center'].tolist(),
            component_com_velocity_m_s=g['velocity'].tolist(),equivalent_radius_m=float(r*np.cbrt(len(g['id']))),
            bounds_xyz_m=[(g['p'].min(0)-r).tolist(),(g['p'].max(0)+r).tolist()],
            gap_to_main_liquid_m=g['gap'],vertical_gap_m=g['vertical'],cad_surface_gap_m=g['solid'],
            wall_clearance_m=g['wall'],surface_upper_envelope_m=g['footprint_near_wet']))
    pos=np.asarray(pos);vel=np.asarray(vel);time=np.asarray([g['time_s'] for g in track]);ticks=[g['tick'] for g in track]
    apex=int(pos[:,2].argmax());stable=np.asarray(sorted(core),dtype=int)
    def seen_bulk(t):
        if t not in main_ids or not len(stable):return 0
        return int(np.isin(stable,main_ids[t],assume_unique=True).sum())
    wet_need=max(2,int(np.ceil(.70*len(core))))
    prior=[t for t in range(first['tick']-8,first['tick']) if seen_bulk(t)>=wet_need]
    after=[t for t in range(last['tick']+1,last['tick']+10) if seen_bulk(t)>=wet_need]
    return_tick=after[0] if len(after)>=2 else None
    before_tick=prior[-1] if len(prior)>=2 else None
    elapsed=time-time[0]
    dz_up=float(pos[apex,2]-pos[0,2]);dz_down=float(pos[apex,2]-pos[-1,2])
    gfit=float(2*np.polyfit(elapsed,pos[:,2],2)[0]) if len(track)>=4 else None
    fidelity=float(np.sqrt(np.mean((np.diff(pos,axis=0)/np.diff(time)[:,None]-(vel[:-1]+vel[1:])*.5)**2))) if len(track)>1 else None
    pitch=np.diff(ticks);visible=np.array([(x['gap']>=.35*opt.cell and x['vertical']>=.20*opt.cell) for x in track])
    vv=np.flatnonzero(visible)
    cad_clear=[x['solid'] for x in track if x['solid'] is not None]
    tests={
        'stable_four_native_ids':len(core)>=opt.min_core,
        'multi_tick_material_arc':len(track)>=7 and (not len(pitch) or max(pitch)<=opt.max_tick_gap),
        'connected_liquid_before':before_tick is not None,
        'same_native_ids_rejoined_connected_liquid':return_tick is not None,
        'air_gap_at_least_one_native_diameter':max(s['gap'] for s in track)>=opt.cell,
        'resolved_air_gap_three_or_more_ticks':len(vv)>=3,
        'apex_above_water':float(pos[apex,2]-opt.waterline)>=1.5*opt.cell,
        'resolved_ascent_then_descent':1<=apex<len(track)-1 and min(dz_up,dz_down)>=.65*opt.cell,
        'native_vertical_velocity_changes_sign':bool(apex and apex<len(track)-1 and max(vel[:apex,2])>.055 and min(vel[apex+1:,2])<-.055),
        'downward_center_of_mass_acceleration':gfit is not None and -27<=gfit<=-1,
        'independent_native_velocity_consistency':fidelity is not None and fidelity<.14,
        'detached_from_actual_jewelry':len(cad_clear)==len(track) and min(cad_clear,default=-1)>=.15*opt.cell}
    tests={k:bool(v) for k,v in tests.items()}
    fail=[k for k,v in tests.items() if not v]
    lo=np.min([s['bounds_xyz_m'][0] for s in samples],axis=0);hi=np.max([s['bounds_xyz_m'][1] for s in samples],axis=0)
    return dict(track_id=trackid,qualified=not fail,criteria=tests,failed=fail,stable_native_ids=stable.tolist(),
        fallback_com=fallback,depart_tick=first['tick'],last_connected_tick=before_tick,apex_tick=track[apex]['tick'],
        last_detached_tick=last['tick'],reentry_tick=return_tick,world_bounds_m=[lo.tolist(),hi.tolist()],
        duration_s=float(elapsed[-1]),apex_above_local_reference_m=float(pos[apex,2]-opt.waterline),
        max_gap_m=max(g['gap'] for g in track),max_vertical_gap_m=max(g['vertical'] for g in track),
        rise_from_departure_m=dz_up,fall_to_reentry_m=dz_down,fit_vertical_acceleration_m_s2=gfit,
        observed_velocity_chord_rms_m_s=fidelity,peak_stable_volume_ml=len(core)*opt.volume*1e6,
        samples=samples)


def evidence(best, particles, main_ids, out):
    """Capture the same material before launch, throughout free flight and after merger."""
    reverse={}
    for track in best:
        core=np.array(track['stable_native_ids'],dtype=int)
        already={s['tick']:s for s in track['samples']};new=[]
        for tick in range(track['last_connected_tick']-1,track['reentry_tick']+3):
            raw=particles/f'tick_{tick:04d}.npz'
            if not raw.exists():continue
            with np.load(raw) as d:
                ids=d['id'];take=np.searchsorted(ids,core)
                assert np.all(take<len(ids)) and np.array_equal(ids[take],core)
                wp=d['xyz_m'][take];wv=d['velocity_m_s'][take]
            s=already.get(tick,dict(tick=tick,time_s=tick/480,id=track['track_id'],native_ids=core.tolist(),
                xyz_m=wp.mean(0).tolist(),velocity_m_s=wv.mean(0).tolist(),component_com_m=None,
                equivalent_radius_m=None,bounds_xyz_m=[wp.min(0).tolist(),wp.max(0).tolist()]))
            if tick<track['depart_tick']:phase='connected_before'
            elif tick==track['depart_tick']:phase='detached'
            elif tick<track['apex_tick']:phase='rising'
            elif tick==track['apex_tick']:phase='apex'
            elif tick<track['reentry_tick']:phase='falling'
            elif tick==track['reentry_tick']:phase='reentered'
            else:phase='merged'
            joined=np.isin(core,main_ids.get(tick,[]))
            s.update(phase=phase,stable_xyz_m=wp.tolist(),stable_velocity_m_s=wv.tolist(),
                     n_stable_ids_connected_to_reservoir=int(joined.sum()))
            new.append(s)
            reverse.setdefault(str(tick),[]).append(dict(cohort_id=track['track_id'],phase=phase,
                native_ids=s['native_ids'],stable_native_ids=track['stable_native_ids'],xyz_m=s['xyz_m'],
                bounds_xyz_m=s['bounds_xyz_m'],n_stable_ids_connected_to_reservoir=s['n_stable_ids_connected_to_reservoir']))
        track['samples']=new
        used=[particles/f"tick_{s['tick']:04d}.npz" for s in new]
        track['native_frame_sha256']={p.name:digest(p) for p in used}
    (out/'droplet_ticks.json').write_text(json.dumps(dict(time_base_hz=480,tracks_by_tick=reverse),indent=2))


def run(opt):
    case=opt.case.resolve();out=opt.out.resolve();out.mkdir(parents=True,exist_ok=True)
    release=case/'release.json'
    if opt.focus_xy is None:
        opt.focus_xy=json.loads(release.read_text())['release_origin_world_m'][:2] if release.exists() else [-.025,-.03]
    for name in ('motion.npz','preview-motion.npz'):
        state=case/name
        if not state.exists():continue
        with np.load(state) as native:
            if opt.waterline is None:opt.waterline=float(native['water_z_m'])
            if opt.bounds is None and 'tank_bounds_xyz_m' in native:
                ext=native['tank_bounds_xyz_m'];opt.bounds=[ext[0,0],ext[1,0],ext[0,1],ext[1,1]]
        break
    if opt.waterline is None:opt.waterline=-.01823
    if opt.bounds is None:opt.bounds=(-.145,.145,-.26,.26)
    opt.cell=opt.volume**(1/3);opt.radius=(3*opt.volume/(4*np.pi))**(1/3);opt.focus_xy=np.asarray(opt.focus_xy)
    particles=case/'particles';files=sorted(particles.glob('tick_*.npz'))
    if opt.begin is not None:files=[p for p in files if int(p.stem[5:])>=opt.begin]
    if opt.end is not None:files=[p for p in files if int(p.stem[5:])<=opt.end]
    if not files:raise ValueError(f'No captured particles in {case}')
    cad=Cad(case/'submotion.npz') if (case/'submotion.npz').is_file() and not opt.quiet else None
    frames={};main={};series=[]
    for i,p in enumerate(files):
        tick,bulk,objects,stats=analyze_frame(p,opt,cad);main[tick]=bulk;frames[tick]=objects;series.append(stats)
        if i%40==0:print('NATIVE',tick,'branch',len(objects),flush=True)
    tracks=tracks_by_id(frames,opt.max_tick_gap)
    outrows=[summarize(tr,main,opt,j) for j,tr in enumerate(tracks) if len(tr)>=2]
    best=[x for x in outrows if x['qualified']]
    rejected=[x for x in outrows if not x['qualified']]
    rejected.sort(key=lambda r:(len(r['failed']),-len(r['samples']),-r['max_gap_m']))
    evidence(best,particles,main,out)
    provenance={p.name:digest(p) for p in (case/'submotion.npz',case/'motion.npz',case/'physics-report.json',case/'capture.json',case/'release-verified.json',case/'release.json',case/'source.sha256') if p.is_file()}
    meta=dict(case=case.name,world_units='metres; right handed XYZ with gravity along -Z; tick480 = 480 * native time in seconds',
        earliest_tick=min(frames),latest_tick=max(frames),samples_processed=len(frames),nominal_particle_volume_m3=opt.volume,
        equivalent_native_particle_radius_m=opt.radius,graph_connection_radius_m=opt.connection*opt.cell,
        search_center_xy_m=opt.focus_xy.tolist(),search_radius_m=opt.roi,waterline_m=opt.waterline,
        code_sha256=digest(Path(__file__)),source_assets_sha256=provenance,
        graph_policy='Use persistent water particle identities. Connect native neighbours; the reservoir reaches material over 3.5 cube-root-volume lengths below the reference. Measure an air gap and vertical clearance above the local connected liquid, finite CAD clearance, a resolved rise/apex/fall and subsequent rejoining by the same material.',
        qualified=len(best),tracked_components=len(outrows),rejected_count=len(rejected))
    (out/'drops.json').write_text(json.dumps(dict(**meta,tracks=best,rejected=rejected[:30],series=series),indent=2))
    (out/'trajectories.json').write_text(json.dumps(dict(**meta,tracks=best),indent=2))
    print('RESULT',meta['case'],len(best),len(outrows),[(r['track_id'],r['depart_tick'],r['apex_tick'],r['reentry_tick'],len(r['stable_native_ids'])) for r in best],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--focus-xy',nargs=2,type=float);p.add_argument('--roi',type=float,default=.125)
    p.add_argument('--bounds',nargs=4,type=float);p.add_argument('--waterline',type=float)
    p.add_argument('--volume',type=float,default=2.9969e-8);p.add_argument('--connection',type=float,default=1.65)
    p.add_argument('--min-core',type=int,default=4);p.add_argument('--max-tick-gap',type=int,default=1);p.add_argument('--begin',type=int)
    p.add_argument('--end',type=int);p.add_argument('--quiet',action='store_true')
    run(p.parse_args())
