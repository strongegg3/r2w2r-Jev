"""Secondary optical gas released by measured, contracting native air cavities."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

V3 = Path(__file__).resolve().parents[2] / 'v3/air'
sys.path.insert(0, str(V3))
from tracker import Tracker, BUFFER, RHO, G, NU, VOL, terminal


class Plume(Tracker):
    def __init__(self, seed, fraction, tension, min_resolved_radius):
        super().__init__(seed, fraction, tension, min_resolved_radius)
        self.rng = np.random.default_rng(seed)
        self.waiting = []
        self.packet = 0
        self.optical_unspent = Counter()
        self.reserve_events = []
        self.sub = []
        self.sub_t = []
        self.clock = 0.

    def break_packet(self, radius, critical, age=0., depth=0):
        """An asymmetric binary capillary cascade. Conserve the cubic radius exactly."""
        if radius <= critical * np.exp(self.rng.normal(0., .30)) or depth >= 9:
            return [(radius,age)]
        fraction = .055 + .89*self.rng.beta(.78, .78)
        lag = np.sqrt(RHO*radius**3/self.tension) * self.rng.uniform(.55,1.7)
        children = []
        for share in (fraction,1-fraction):
            children.extend(self.break_packet(radius*np.cbrt(share),critical,
                             age+lag*self.rng.uniform(.7,1.3),depth+1))
        return children

    def contract(self, field, solid, current, lower, spacing, dt, d, z0, flow, frame, sample):
        last = self.previous | self.prev_sealed
        contraction = int(last.sum())-int(current.sum())
        if contraction<=0:
            return
        refilled = last & ~current & ~solid & (field>.075)
        idx=np.argwhere(refilled)
        if not len(idx): return
        xyz = lower + idx[:,::-1]*spacing
        speed = np.linalg.norm(flow(xyz),axis=1)
        we = RHO*speed**2*(2*d)/self.tension
        valid = (we>1)&(speed*d/NU>50)&(xyz[:,2]<z0-2*d)
        idx=idx[valid];xyz=xyz[valid];speed=speed[valid];we=we[valid]
        if not len(idx):return
        evidence=np.zeros_like(refilled);evidence[tuple(idx.T)]=True
        connected,_=ndimage.label(evidence,structure=np.ones((3,3,3),int))
        components=connected[tuple(idx.T)]
        unit_budget=self.fraction*min(contraction,len(idx))*d**3/len(idx)
        self.budget+=unit_budget*len(idx)
        for component in np.unique(components):
            sel=np.flatnonzero(components==component)
            # Each site owns only its actual nearby cells; pockets never lend air to one another.
            component_volume=unit_budget*len(sel)
            sites=min(len(sel),max(1,int(np.ceil(component_volume/(VOL*(.74*d)**3)))))
            anchors=self.rng.choice(sel,size=sites,replace=False)
            group=cKDTree(xyz[anchors]).query(xyz[sel])[1]
            for j in range(sites):
                cells=sel[group==j]
                if not len(cells):continue
                packet_volume=unit_budget*len(cells)
                radius=np.cbrt(packet_volume/VOL)
                # Inertial versus capillary pressure scale from the measured local liquid speed.
                typical=np.sqrt(np.mean(speed[cells]**2))
                critical=np.clip(1.35*self.tension/(RHO*typical**2),.00018,.00170)
                children=self.break_packet(radius,critical)
                self.packet+=1
                self.reserve_events.append(dict(frame=frame,packet=self.packet,component=int(component),
                    cells=len(cells),volume_ml=packet_volume*1e6,we=float(np.mean(we[cells])),
                    rms_liquid_speed_m_s=float(typical),daughter_count=len(children)))
                # Continuous positions within each measured refill, with a different closure time at each point.
                # Try several locations per daughter. Account for every rejected cubic radius.
                weights=np.sqrt(we[cells]);weights/=weights.sum()
                for r,lag in children:
                    vol=VOL*r**3
                    if r<self.min_resolved_radius:
                        self.unrepresented_budget+=vol
                        continue
                    choices=self.rng.choice(cells,size=12,p=weights)
                    trial=xyz[choices]+self.rng.uniform(-.499,.499,(len(choices),3))*spacing
                    old=sample(self.prev_field,trial);new=sample(field,trial)
                    candidates=np.flatnonzero((old<0)&(new>.025))
                    if not len(candidates):
                        self.optical_unspent['no_continuous_crossing']+=vol
                        continue
                    k=candidates[0];cell=choices[k]
                    crossing=float(np.clip(-old[k]/(new[k]-old[k]),0,1))
                    initial=self.clock-dt+crossing*dt
                    # Keep each daughter unresolved for its finite packet breakup clock.
                    delay=lag+np.sqrt(RHO*r**3/self.tension)*self.rng.uniform(.4,1.5)
                    anchor=trial[k].copy()
                    self.waiting.append(dict(p=anchor.copy(),anchor=anchor,r=r,created=initial,due=initial+delay,
                        packet=self.packet,cell=idx[cell].tolist(),source_frame=frame,we=float(we[cell]),
                        source='collapsed_pocket' if self.prev_sealed[tuple(idx[cell])] else 'refilled_open_cavity'))

    def water_motion(self, pts, flow):
        """Six-millimetre velocity increments supply resolved vorticity and local fluctuation scale."""
        if not len(pts):return np.empty((0,3)),np.empty((0,3)),np.empty(0)
        h=.003
        stacked=np.concatenate([pts+h*u for u in np.eye(3)]+[pts-h*u for u in np.eye(3)])
        water=flow(stacked).reshape(6,len(pts),3)
        delta=water[:3]-water[3:]
        grad=np.moveaxis(delta/(2*h),0,-1)
        curl=np.column_stack((grad[:,2,1]-grad[:,1,2],grad[:,0,2]-grad[:,2,0],grad[:,1,0]-grad[:,0,1]))
        increments=np.sqrt(np.sum(delta**2,axis=(0,2))/3)
        return flow(pts),curl,increments

    @staticmethod
    def perturb(pts, time, increments):
        # Bounded divergence-free Fourier modes. The local RMS is tied to measured liquid velocity increments.
        # Waves vary smoothly in time and space, and their contribution vanishes in uniform water.
        a=2*np.pi*(pts/.012);t=time*16
        wav=np.column_stack((np.sin(a[:,1]+.65*a[:,2]+t+.7),np.sin(a[:,2]-.35*a[:,0]-t*.82+2.3),
                             np.sin(a[:,0]+.52*a[:,1]+.66*t+4.1)))
        return .35*increments[:,None]*wav/np.sqrt(1.5)

    def seed_due(self,t,h,frac,frame,flow,obstacle,liquid):
        if not self.waiting:return
        groups=[g for g in self.waiting if g['created']<=t]
        if not groups:return
        p=np.array([g['p'] for g in groups]);elapsed=np.array([min(h,t-g['created']) for g in groups])
        p+=flow(p)*elapsed[:,None]
        dist=obstacle(p);wet=liquid(p)
        spatial=cKDTree(self.xyz) if len(self.r) else None
        support=self.shape()[:,0] if len(self.r) else np.empty(0)
        accepted=[];newborn=[]
        for j,g in enumerate(groups):
            g['p']=p[j];r=g['r'];vol=VOL*r**3
            if t<g['due']:continue
            if dist[j]<r+BUFFER or not wet[j]:
                if t-g['due']>.012:
                    self.optical_unspent['unresolved_at_phase_or_solid']+=vol;g['done']=True
                continue
            blocked=False
            if spatial:
                near=spatial.query_ball_point(p[j],float(support.max()+r+.00005))
                if near:
                    blocked=np.any(np.linalg.norm(self.xyz[near]-p[j],axis=1)<support[near]+r+.00005)
            if not blocked and accepted:
                blocked=any(np.linalg.norm(q-p[j])<s+r+.00005 for q,s in accepted)
            if blocked:
                if t-g['due']>.012:
                    self.optical_unspent['unresolved_neighbor']+=vol;g['done']=True
                continue
            accepted.append((p[j],r));newborn.append(g);g['done']=True
        if accepted:
            coords=np.array([p for p,r in accepted]);water,curl,inc=self.water_motion(coords,flow)
            water+=self.perturb(coords,t,inc)
            for (p,r),u,g in zip(accepted,water,newborn):
                k=self.append(p,r,u,np.zeros(3));vol=VOL*r**3
                self.source[g['source']]+=vol;self.births[g['source']]+=1;self.emitted+=vol
                self.events.append(dict(kind='entrained',source=g['source'],id=k,frame=frame,fraction=float(frac),
                    t_s=float(t),source_frame=g['source_frame'],cell_zyx=g['cell'],packet=g['packet'],
                    source_xyz_m=g['anchor'].tolist(),xyz_m=p.tolist(),radius_m=float(r),volume_ml=float(vol*1e6),we=g['we']))
            self.birth_steps.append((frame,len(accepted)))
        self.waiting=[g for g in self.waiting if not g.get('done')]

    def snapshot(self):
        return (self.ids.copy(),self.xyz.copy(),self.r.copy(),self.shape(),self.axis.copy(),self.v.copy(),self.rel.copy())

    def update(self,*,dt,axes,tstep,selected,sealed,field,solid,d,flow,z0,previous_centers,centers,quat,last_quat,obstacles,outside):
        self.clock+=dt
        lo=np.array([a[0] for a in axes]);hi=np.array([a[-1] for a in axes]);ds=np.array([a[1]-a[0] for a in axes])
        def sample(grid,p):
            return ndimage.map_coordinates(grid,((p-lo)/ds).T[::-1],order=1,mode='nearest',prefilter=False)
        def liquid(p):return sample(field,p)>.015
        if self.previous is not None and (self.previous.any() or self.prev_sealed.any()):
            self.contract(field,solid,selected|sealed,lo,ds,dt,d,z0,flow,tstep,sample)
        record=23*4<=tstep*4<=55*4
        if self.waiting or len(self.r) or record:
            major_step=np.max(np.linalg.norm(centers-previous_centers,axis=1)) if tstep else 0.
            n=4*max(1,int(np.ceil(major_step/.0044)));h=dt/n
            qq=np.where((quat*last_quat).sum(1)[:,None]<0,-quat,quat) if tstep else quat
            air=outside.astype('f',copy=False);gas=sealed.astype('f',copy=False);op=selected.astype('f',copy=False)
            for k in range(n):
                f=(k+1)/n;t=self.clock-dt+f*dt
                if self.waiting or len(self.r):
                    cc=previous_centers+(centers-previous_centers)*f
                    q=last_quat*(1-f)+qq*f;q/=np.linalg.norm(q,axis=1)[:,None]
                    obstacle=lambda pts:obstacles.distance(pts,cc,q)
                    if len(self.r):
                        old=self.xyz.copy();prev_by_id=dict(zip(self.ids.tolist(),old))
                        u1,curl,inc=self.water_motion(old,flow)
                        u=(1-f)*self.prev_flow(old)+f*u1+self.perturb(old,t,inc)
                        rise=terminal(self.r,self.tension);tau=rise/(2*G)
                        lift=.5*tau[:,None]*np.cross(u-self.v,curl)
                        lift*=np.minimum(1.,inc/np.maximum(1e-12,np.linalg.norm(lift,axis=1)))[:,None]
                        target=u+lift;target[:,2]+=rise
                        self.v=target+(self.v-target)*np.exp(-h/tau[:,None])
                        self.xyz+=h*self.v;self.rel=self.v-u
                        self.relax_shape(h);major=self.shape()[:,0]
                        self.substep_dist=max(self.substep_dist,float(np.linalg.norm(self.xyz-old,axis=1).max()))
                        gap=obstacle(self.xyz)-major-BUFFER;hit=np.flatnonzero(gap<0)
                        why=np.full(len(self.r),'',dtype=object)
                        if len(hit):
                            p=self.xyz[hit];eps=.00025
                            direction=np.column_stack([obstacle(p+eps*e)-obstacle(p-eps*e) for e in np.eye(3)])
                            direction/=np.maximum(1e-12,np.linalg.norm(direction,axis=1)[:,None])
                            proposed=p.copy()
                            for _ in range(5):
                                proposed+=np.maximum(0.,major[hit]+BUFFER+.00006-obstacle(proposed))[:,None]*direction
                            good=obstacle(proposed)>major[hit]+BUFFER
                            self.xyz[hit[good]]=proposed[good];why[hit[~good]]='unresolved_solid'
                        why[(why=='')&np.any((self.xyz<lo)|(self.xyz>hi),axis=1)]='crop_exit'
                        in_gas=sample(gas,self.xyz)>.5;in_air=sample(air,self.xyz)>.5
                        why[(why=='')&in_gas]='resolved_pocket'
                        why[(why=='')&in_air&(sample(op,self.xyz)>.4)]='open_cavity_rejoin'
                        why[(why=='')&in_air]='free_surface_vent'
                        self.end(why,tstep,f)
                        if len(self.r):self.contacts(tstep,f,obstacle,liquid,prev_by_id)
                    self.seed_due(t,h,f,tstep,flow,obstacle,liquid)
                if record and (k+1)%(n//4)==0:
                    self.sub_t.append(t);self.sub.append(self.snapshot())
        self.previous=selected;self.prev_sealed=sealed;self.prev_flow=flow;self.prev_field=field
        snap=self.snapshot();self.frames.append(snap)
        if len(self.r):
            overlaps=self.pairs(self.xyz,snap[3][:,0])[1]
            if len(overlaps):self.max_overlap=max(self.max_overlap,float(max(overlaps)))
            self.solid_margin=min(self.solid_margin,float(np.min(obstacles.distance(self.xyz,centers,quat)-snap[3][:,0])))

    def save(self,path,t):
        stats=super().save(path,t)
        if path.name=='bubbles.npz':
            other=self.frames;self.frames=self.sub
            try:super().save(path.parent/'subframes.npz',np.asarray(self.sub_t))
            finally:self.frames=other
            (path.parent/'source_packets.json').write_text(json.dumps(self.reserve_events,separators=(',',':')))
            stats['unresolved_optical_ml']={k:v*1e6 for k,v in self.optical_unspent.items()}
            stats['pending_optical_ml']=sum(VOL*g['r']**3 for g in self.waiting)*1e6
            stats['source_budget_closure_ml']=stats['eligible_gas_budget_ml']-stats['secondary_gas_born_ml']-stats['unresolved_subcutoff_budget_ml']-sum(stats['unresolved_optical_ml'].values())-stats['pending_optical_ml']
            stats['source_packets']=len(self.reserve_events)
        return stats
