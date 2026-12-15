"""Compose one advancing perspective orbit around measured, airborne liquid."""
import json
from pathlib import Path

import numpy as np


def unit(value):
    return value/np.maximum(np.linalg.norm(value,axis=-1,keepdims=True),1.e-15)


def smooth(values,width):
    weight=np.convolve(np.ones(width),np.ones(width));weight/=weight.sum()
    edge=width-1
    return np.column_stack([np.convolve(np.pad(c,(edge,edge),mode='edge'),weight,'valid') for c in values.T])


def axes(azimuth,elevation):
    az,el=np.radians([azimuth,elevation]);out=np.array([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)])
    right=np.array([np.cos(az),np.sin(az),0.]);return right,np.cross(out,right),out


def droplets_at(tracks,tick):
    return [(t['track_id'],s) for t in tracks for s in t['samples'] if s['tick']==tick and s.get('equivalent_radius_m') is not None]


def frame_data(track):
    detached=[s for s in track['samples'] if s.get('equivalent_radius_m') is not None]
    return np.asarray([s['xyz_m'] for s in detached]),np.asarray([s['equivalent_radius_m'] for s in detached])


def select_flights(document):
    real=[t for t in document['tracks'] if t['qualified'] and t.get('reentry_tick') is not None
          and t['depart_tick']<t['apex_tick']<t['reentry_tick']]
    if not real:raise ValueError('No verified same-track departure, apex and return for filming')
    def value(t):
        _,r=frame_data(t)
        return np.quantile(r,.75)*max(s['gap_to_main_liquid_m'] for s in t['samples'] if s.get('gap_to_main_liquid_m') is not None)
    groups=[]
    for lead in real:
        here=[]
        for t in sorted(real,key=value,reverse=True):
            if t is lead:continue
            overlap=min(t['reentry_tick'],lead['reentry_tick'])-max(t['depart_tick'],lead['depart_tick'])
            if overlap<=0:continue
            if np.linalg.norm(np.median(frame_data(t)[0],axis=0)[:2]-np.median(frame_data(lead)[0],axis=0)[:2])>.085:continue
            here.append(t)
        group=[lead]+here[:2]
        groups.append((sum(value(t) for t in group),-min(t['depart_tick'] for t in group),group))
    return max(groups,key=lambda x:x[:2])[2]


def sampling(tracks,available,contact_tick,kind):
    earliest=min(t['depart_tick'] for t in tracks);latest=max(t['reentry_tick'] for t in tracks)
    grid=np.asarray(sorted(set(map(int,available))))
    start=max(grid[0],min(earliest-6,max(contact_tick,earliest-24)) if kind=='orbit' else contact_tick-20)
    end=min(grid[-1],latest+(7 if kind=='orbit' else 12))
    if start>earliest or end<latest:raise ValueError(('Physical camera clock excludes the full documented flight',start,earliest,end,latest))
    candidates=grid[(grid>=start)&(grid<=end)]
    if kind=='entry':return candidates[::max(1,round(4/np.median(np.diff(grid))))] if len(candidates)>80 else candidates
    # Every exposure is an actual time sample. Give fast breakaway and return
    # enough frames without holding/morphing any material point.
    n=min(len(candidates),73);c=np.linspace(0,1,len(candidates));mass=np.ones_like(c)
    for t in tracks:
        for event in (t['depart_tick'],t['reentry_tick']):
            mass+=.30*np.exp(-.5*((candidates-event)/5.)**2)
    weights=np.cumsum(mass);weights=(weights-weights[0])/(weights[-1]-weights[0])
    pos=np.interp(np.linspace(0,1,n),weights,np.arange(len(weights))).round().astype(int)
    for i in range(1,n):pos[i]=max(pos[i],pos[i-1]+1)
    for i in range(n-2,-1,-1):pos[i]=min(pos[i],pos[i+1]-1)
    pos[-1]=len(candidates)-1
    selected=set(map(int,candidates[pos]));must={int(candidates[0]),int(candidates[-1])}
    available=set(map(int,candidates))
    for t in tracks:
        for event in (t['depart_tick'],t['apex_tick'],t['reentry_tick']):
            for delta in (-1,0,1):
                if event+delta in available:must.add(int(event+delta))
    selected.update(must)
    while len(selected)>n:
        ordered=sorted(selected);options=[]
        for j,k in enumerate(ordered[1:-1],1):
            if k not in must:options.append((ordered[j+1]-ordered[j-1],-min(k-ordered[j-1],ordered[j+1]-k),k))
        if not options:break
        selected.remove(min(options)[-1])
    return np.asarray(sorted(selected))


def orbit_phase(ticks,tracks):
    ticks=np.asarray(ticks);u=np.linspace(0,1,len(ticks));ramp=.42+.58*np.clip(np.minimum(u,1-u)/.10,0.,1.)
    peak=np.median([t['apex_tick'] for t in tracks]);half=max(8,(ticks[-1]-ticks[0])*.15)
    speed=ramp*(1-.30*np.exp(-.5*((ticks-peak)/half)**2))
    arc=np.r_[0,np.cumsum(.5*(speed[1:]+speed[:-1]))]
    return 360*arc/arc[-1]


def best_yaw(tracks,phase,ticks,impact):
    # Place side-by-side drops and the center of the issuing crown on distinct
    # horizontal rays. Sparse physical measurements are never interpolated here.
    scores=[]
    for start in np.arange(-175,181,5):
        gaps=[]
        for tick,az in zip(ticks,phase):
            pts=[np.array(s['xyz_m']) for _,s in droplets_at(tracks,tick)]
            if not pts:continue
            r,_,_=axes(start+az,0.)
            x=np.sort(np.array([p@r for p in pts]+[np.asarray(impact)@r]))
            gaps.append(min(.02,max(np.diff(x)))+.35*min(.012,min(np.diff(x))))
        scores.append((float(np.mean(gaps)) if gaps else 0.,float(start)))
    return max(scores)[1]


def screen(points,eye,aim,scope,distance):
    forward=unit(aim-eye);right=unit(np.cross(forward,[0.,0.,1.]));up=np.cross(right,forward)
    rays=points-eye;z=rays@forward
    return np.column_stack((.5+distance/scope*(rays@right)/z,.5+.8*distance/scope*(rays@up)/z)),z


def compose(tracks,ticks,impact,wl,kind,body_centers=None,contact_tick=None):
    phase=orbit_phase(ticks,tracks) if kind=='orbit' else np.zeros(len(ticks))
    start=best_yaw(tracks,phase,ticks,impact);radius=.62 if kind=='orbit' else .66
    # Static anchor includes the launch and landing marks as well as the true
    # crown. The camera moves around this point, rather than following one bead.
    all_xyz=np.vstack([frame_data(t)[0] for t in tracks]);spread=np.ptp(all_xyz[:,:2],axis=0)
    pivot=np.r_[.64*np.median(all_xyz[:,:2],axis=0)+.36*np.asarray(impact[:2]),wl]
    issuing=np.linalg.norm(pivot[:2]-impact[:2])<.055
    samples=[];centers=[];eyes=[]
    for i,(tick,angular) in enumerate(zip(ticks,phase)):
        u=i/max(len(ticks)-1,1)
        el=.35+1.2*np.sin(2*np.pi*u)**2 if kind=='orbit' else .8
        right,up,out=axes(start+angular,el);eye=pivot+radius*out
        meas=droplets_at(tracks,int(tick));points=[];rads=[]
        # Keep the real local liquid level and issuing patch visible at all times.
        for x,y in ((-.017,0),(.017,0),(0,-.017),(0,.017)):
            points.append(pivot+[x,y,.004]);rads.append(.007)
        if issuing or kind=='entry':points.extend([impact+[0,0,-.014],impact+[0,0,.007]]);rads.extend([.008,.008])
        if kind=='entry' and body_centers is not None and tick<=contact_tick+12:
            points.append(body_centers[int(tick)]);rads.append(.018)
        for _,s in meas:
            points.append(s['xyz_m']);rads.append(s['equivalent_radius_m']*1.24)
        data=np.asarray(points);rr=np.asarray(rads)
        along_sides=np.column_stack((data@right,data@up))
        center=.5*((along_sides-rr[:,None]).min(0)+(along_sides+rr[:,None]).max(0))
        aim=pivot+right*(center[0]-pivot@right)+up*(center[1]-pivot@up)
        samples.append((meas,data,rr));eyes.append(eye);centers.append(aim)
    centers=smooth(np.array(centers),4);eyes=np.array(eyes)
    if kind=='orbit':eyes[-1]=eyes[0]
    widths=[]
    for eye,center,(_,data,rr) in zip(eyes,centers,samples):
        normalized,z=screen(data,eye,center,1.,radius);offset=abs(normalized-.5)
        largest=np.max(offset+radius/z[:,None]*rr[:,None]*[1.,.8]);widths.append(2.20*largest)
    scope=max(.051 if kind=='orbit' else .058,max(widths));rows=[]
    for i,(t,angle,eye,aim,(meas,_,_)) in enumerate(zip(ticks,phase,eyes,centers,samples)):
        drops=[]
        for track,s in meas:
            uv,z=screen(np.array([s['xyz_m']]),eye,aim,scope,radius);dia=2*s['equivalent_radius_m']*360*radius/(z[0]*scope)
            drops.append(dict(track_id=track,world_xyz_m=s['xyz_m'],mobile_xy_px=[360*uv[0,0],450*(1-uv[0,1])],
                              mobile_diameter_px=float(dia),measured_surface_gap_m=s['gap_to_main_liquid_m']))
        rows.append(dict(output_frame=i,source_tick480=int(t),source_time_s=float(t/480),orbit_phase_deg=float(angle),
                         azimuth_deg=float(start+angle),eye_xyz_m=eye.tolist(),aim_xyz_m=aim.tolist(),lens_mm=36*radius/scope,
                         scope_m=scope,tracked_liquid_drops=drops))
    return rows
