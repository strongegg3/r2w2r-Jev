"""Finite-radius secondary air with volume ledgers, contact history, and sub-frame transport."""
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

G = 9.81
RHO = 998.2
NU = 1.004e-6
VOL = 4 * np.pi / 3
BUFFER = .00045


def terminal(r, tension=.072):
    """Tomiyama contaminated-interface branch, including its deformation-drag floor."""
    r = np.asarray(r, dtype=float)
    eo = RHO * G * (2*r)**2 / tension
    u = np.full_like(r, .15)
    for _ in range(17):
        re = np.maximum(1e-8, 2*r*u/NU)
        cd = np.maximum(24/re*(1 + .15*re**.687), 8*eo/(3*(eo+4)))
        u = np.sqrt((8/3)*G*r/cd)
    return u


def axes_of(r, rel, tension):
    speed = np.linalg.norm(rel, axis=1)
    we = 2*r*RHO*speed**2/tension
    # First-order expansion of the major/minor ratio in Weber number.
    # Positive continuation without a hard flattening plateau.
    ratio = 1/(1+9/64*we)
    major = r/np.cbrt(ratio)
    direction = rel/np.maximum(speed[:,None],1e-12)
    direction[speed < 1e-7] = (0,0,1)
    return np.column_stack((major,major,major*ratio)), direction


class BodyField:
    """Actual triangle templates in local space with submillimetre distance queries."""
    def __init__(self, shapes):
        self.shapes = shapes
        self.template_ids=np.asarray(shapes.ids)
        self.reach=np.array([np.maximum(abs(shapes.templates[i][0]),abs(shapes.templates[i][1])) for i in self.template_ids])
        self.radius=np.linalg.norm(self.reach,axis=1)

    def distance(self, pts, centers, quats):
        best=np.full(len(pts), .025)
        if not len(pts): return best
        # Bounding sphere then local voxel distance. Keep the original modelling units.
        for j in np.flatnonzero(np.all((centers+self.radius[:,None]+.006>=pts.min(0)) &
                                         (centers-self.radius[:,None]-.006<=pts.max(0)),axis=1)):
            sub=np.flatnonzero(np.linalg.norm(pts-centers[j],axis=1)<self.radius[j]+.006)
            if not len(sub):continue
            key=self.template_ids[j];lo,_,dist=self.shapes.templates[key]
            local=(pts[sub]-centers[j])@Rotation.from_quat(quats[j]).as_matrix()
            coords=((local-lo)/self.shapes.steps[key]).T
            hits=ndi.map_coordinates(dist,coords,order=1,mode='constant',cval=.025)
            best[sub]=np.minimum(best[sub],hits)
        return best


class Tracker:
    def __init__(self, rng_seed, capture_fraction, tension, min_resolved_radius=None):
        self.fraction=capture_fraction
        self.tension=tension
        self.min_resolved_radius=min_resolved_radius;self.unrepresented_budget=0.
        self.xyz=np.empty((0,3));self.r=np.empty(0);self.v=np.empty((0,3));self.rel=self.v.copy()
        self.ids=np.empty(0,int);self.next_id=0
        self.short=np.empty(0);self.axis=np.empty((0,3))
        self.previous=None;self.prev_sealed=None;self.prev_flow=None;self.prev_field=None
        self.events=[];self.frames=[];self.budget=0.;self.emitted=0.
        self.loss=Counter();self.source=Counter();self.births=Counter();self.stats=Counter()
        self.birth_steps=[];self.max_overlap=0.;self.solid_margin=1.;self.substep_dist=0.

    def subset(self, good):
        self.xyz,self.r,self.ids,self.v,self.rel,self.short,self.axis=(a[good] for a in (self.xyz,self.r,self.ids,self.v,self.rel,self.short,self.axis))

    def append(self, p, r, v, rel, short=1., axis=(0,0,1)):
        k=self.next_id;self.next_id+=1
        self.xyz=np.vstack((self.xyz,p));self.r=np.append(self.r,r);self.ids=np.append(self.ids,k)
        self.v=np.vstack((self.v,v));self.rel=np.vstack((self.rel,rel))
        self.short=np.append(self.short,short);self.axis=np.vstack((self.axis,axis))
        return k

    def shape(self):
        major=self.r/np.cbrt(self.short)
        return np.column_stack((major,major,major*self.short))

    def relax_shape(self,h):
        equilibrium,direction=axes_of(self.r,self.rel,self.tension)
        target=equilibrium[:,2]/equilibrium[:,0]
        tau=np.sqrt(RHO*self.r**3/self.tension)
        self.short+=(target-self.short)*(-np.expm1(-h/tau))
        # An axis and its negative describe the same ellipsoid.
        direction=np.where(np.sum(direction*self.axis,axis=1)[:,None]<0,-direction,direction)
        alpha=(-np.expm1(-h/(2*tau)))*(target<.997)
        self.axis+=(direction-self.axis)*alpha[:,None]
        self.axis/=np.maximum(np.linalg.norm(self.axis,axis=1)[:,None],1e-12)

    def end(self, reasons, frame, frac):
        if not len(self.r):return
        keep=np.equal(reasons,'')
        for j in np.flatnonzero(~keep):
            vol=VOL*self.r[j]**3
            why=reasons[j];self.loss[why]+=vol
            self.events.append(dict(frame=frame,fraction=round(frac,6),kind=why,id=int(self.ids[j]),volume_ml=float(vol*1e6)))
        self.subset(keep)

    def pairs(self, pos, support):
        if len(pos)<2:return np.empty((0,2),int),np.empty(0)
        pairs=cKDTree(pos).query_pairs(float(2*max(support)+1e-6),output_type='ndarray')
        if not len(pairs):return pairs,np.empty(0)
        i,j=pairs.T;over=support[i]+support[j]-np.linalg.norm(pos[i]-pos[j],axis=1)
        return pairs[over>0],over[over>0]

    def contacts(self, frame, frac, obstacle, in_liquid, prev_by_id):
        # Use circumscribing spheres for ellipsoid exclusion. Volume-weighted
        # centroid and velocities conserve the air volume through coalescence.
        for _ in range(80):
            axes=self.shape()
            support=axes[:,0]+.000012
            pairs,over=self.pairs(self.xyz,support)
            if len(over):self.stats['max_predicted_penetration_um']=max(self.stats['max_predicted_penetration_um'],round(float(max(over))*1e6,3))
            normal=None
            if not len(pairs) and len(self.r)>1:
                old=np.array([prev_by_id.get(int(j),p) for j,p in zip(self.ids,self.xyz)])
                step=self.xyz-old
                sweep=self.pairs((self.xyz+old)*.5,support+np.linalg.norm(step,axis=1)*.5)[0]
                if len(sweep):
                    aa,bb=sweep.T;dr=old[aa]-old[bb];dv=step[aa]-step[bb]
                    speed2=np.einsum('ij,ij->i',dv,dv)
                    closest=np.clip(-np.einsum('ij,ij->i',dr,dv)/np.maximum(speed2,1e-20),0.,1.)
                    interval=support[aa]+support[bb]-np.linalg.norm(dr+dv*closest[:,None],axis=1)
                    hit=np.flatnonzero((interval>2e-7)&(closest>1e-5)&(closest<.99999))
                    if len(hit):
                        h=hit[0];i,j=sweep[h]
                        t0=closest[h]-np.sqrt(max(0.,(support[i]+support[j])**2-np.linalg.norm(dr[h]+dv[h]*closest[h])**2)/max(speed2[h],1e-20))
                        normal=dr[h]+dv[h]*np.clip(t0,0,1);normal/=max(1e-12,np.linalg.norm(normal))
                        pairs=sweep[h:h+1];over=np.array([support[i]+support[j]-np.dot(self.xyz[i]-self.xyz[j],normal)])
                        self.stats['swept_contacts']+=1
            if not len(pairs):return
            i,j=pairs[np.argmax(over)]
            weight=self.r[[i,j]]**3;w=weight/weight.sum();new_r=float(np.cbrt(weight.sum()))
            pos=w@self.xyz[[i,j]];vel=w@self.v[[i,j]];rel=w@self.rel[[i,j]]
            short=float(w@self.short[[i,j]])
            axis1,axis2=self.axis[[i,j]]
            axis=w[0]*axis1+w[1]*(axis2 if np.dot(axis1,axis2)>=0 else -axis2)
            axis/=max(1e-12,np.linalg.norm(axis))
            major=new_r/np.cbrt(short)
            rel_speed=np.linalg.norm(self.v[i]-self.v[j])
            impact_we=RHO*2*min(self.r[i],self.r[j])*rel_speed**2/self.tension
            parents=self.ids[[i,j]].tolist()
            if (impact_we<1 and new_r<=.0022 and obstacle(pos[None])[0]>major+BUFFER and in_liquid(pos[None])[0]):
                keep=np.ones(len(self.r),bool);keep[[i,j]]=False;self.subset(keep)
                child=self.append(pos,new_r,vel,rel,short,axis)
                self.events.append(dict(kind='bubble_merge',frame=frame,fraction=round(frac,6),parents=parents,
                                        child=child,volume_ml=float(VOL*new_r**3*1e6),impact_we=float(impact_we)))
                self.stats['bubble_merges']+=1
                continue
            delta=self.xyz[i]-self.xyz[j];n=normal if normal is not None else delta/max(np.linalg.norm(delta),1e-12)
            if not np.any(n): n=np.array([1.,0,0])
            amount=over.max()+.000025
            trial=self.xyz[[i,j]]+np.array([w[1],-w[0]])[:,None]*amount*n
            if np.all(obstacle(trial)>axes[[i,j],0]+BUFFER) and np.all(in_liquid(trial)):
                self.xyz[[i,j]]=trial
                inward=np.dot(self.v[i]-self.v[j],n)
                if inward<0:
                    self.v[i]-=inward*w[1]*n;self.v[j]+=inward*w[0]*n
                prev_by_id[int(self.ids[i])]=self.xyz[i];prev_by_id[int(self.ids[j])]=self.xyz[j]
                self.stats['pair_deflections']+=1
                continue
            # Try to move only the less confined bubble.
            moved=False
            for k,direction in ((i,n),(j,-n)):
                trial=self.xyz[k]+direction*amount
                if obstacle(trial[None])[0]>axes[k,0]+BUFFER and in_liquid(trial[None])[0]:
                    self.xyz[k]=trial;prev_by_id[int(self.ids[k])]=trial;moved=True;break
            if moved:continue
            raise RuntimeError('Unable to resolve finite-radius pair contact at frame '+str(frame))
        raise RuntimeError('Contact iteration limit at frame '+str(frame))

    def update(self, *,dt,axes,tstep,selected,sealed,field,solid,d,flow,z0,previous_centers,centers,quat,last_quat,obstacles,outside):
        lower=np.array([a[0] for a in axes]);upper=np.array([a[-1] for a in axes]);spacing=np.array([a[1]-a[0] for a in axes])
        def sample(grid,pts):
            return ndi.map_coordinates(grid,((pts-lower)/spacing).T[::-1],order=1,mode='nearest',prefilter=False)
        def liquid(pts):return sample(field,pts)>.015
        current=selected|sealed
        as_float=lambda a:a.astype('f',copy=False)
        if len(self.r) and dt>0:
            air=as_float(outside);gas=as_float(sealed);open_cavity=as_float(selected)
            # Sweep the finite bubble against interpolated rigid poses, maximum
            # 1.1 mm of centre travel per substep. Use native flow at both times.
            travel=np.max(np.linalg.norm(centers-previous_centers,axis=1))
            steps=int(max(4,np.ceil(max(travel,np.max(np.linalg.norm(self.v,axis=1))*dt)/.0011)))
            h=dt/steps;qq=np.where((quat*last_quat).sum(1)[:,None]<0,-quat,quat)
            for k in range(steps):
                if not len(self.r):break
                frac=(k+1)/steps;cc=previous_centers+(centers-previous_centers)*frac
                q=last_quat*(1-frac)+qq*frac;q/=np.linalg.norm(q,axis=1)[:,None]
                obstacle=lambda pts:obstacles.distance(pts,cc,q)
                prev=self.xyz.copy()
                prev_by_id=dict(zip(self.ids.tolist(),prev))
                u0=self.prev_flow(prev);u1=flow(prev);u=(1-frac)*u0+frac*u1
                vs=terminal(self.r,self.tension)
                tau=vs/(2*G)  # added mass of a sphere is half the displaced water mass
                target=u.copy();target[:,2]+=vs
                self.v=target+(self.v-target)*np.exp(-h/tau[:,None])
                self.xyz+=self.v*h;self.rel=self.v-u
                self.relax_shape(h)
                self.substep_dist=max(self.substep_dist,float(np.linalg.norm(self.xyz-prev,axis=1).max()))
                shape=self.shape()[:,0]
                dist=obstacle(self.xyz)
                collision=np.flatnonzero(dist<shape+BUFFER)
                reasons=np.full(len(self.r),'',dtype=object)
                if len(collision):
                    p=self.xyz[collision];eps=.00025
                    grad=np.column_stack([(obstacle(p+eps*e)-obstacle(p-eps*e))/(2*eps) for e in np.eye(3)])
                    grad/=np.maximum(np.linalg.norm(grad,axis=1)[:,None],1e-10)
                    proposal=p+grad*(shape[collision]+BUFFER+.00010-dist[collision])[:,None]
                    for _ in range(3):
                        remain=shape[collision]+BUFFER-obstacle(proposal)
                        if np.all(remain<=0):break
                        proposal+=np.maximum(remain+.00006,0)[:,None]*grad
                    good=obstacle(proposal)>=shape[collision]+BUFFER
                    self.xyz[collision[good]]=proposal[good]
                    self.stats['solid_slides']+=int(good.sum())
                    reasons[collision[~good]]='unresolved_solid'
                escaped=np.any((self.xyz<lower)|(self.xyz>upper),axis=1)
                reasons[(reasons=='')&escaped]='crop_exit'
                in_gas=sample(gas,self.xyz)>.5;in_air=sample(air,self.xyz)>.5
                reasons[(reasons=='')&in_gas]='resolved_pocket'
                rejoins_open=in_air&(sample(open_cavity,self.xyz)>.4)
                reasons[(reasons=='')&rejoins_open]='open_cavity_rejoin'
                reasons[(reasons=='')&in_air]='free_surface_vent'
                self.end(reasons,tstep,frac)
                if len(self.r):
                    self.contacts(tstep,frac,obstacle,liquid,prev_by_id)
        if self.previous is not None and dt>0:
            # A rigidly translated or expanding cavity may sweep a large volume
            # of voxels. Only actual NET contraction can finance daughter bubbles.
            prior=self.previous|self.prev_sealed
            contraction=max(0,int(prior.sum())-int(current.sum()))
            refilled=prior&~current&~solid&(field>.075)
            cells=np.argwhere(refilled)
            if contraction and len(cells):
                pos=cells[:,::-1]*spacing+lower;vel=flow(pos);speed=np.linalg.norm(vel,axis=1)
                we=RHO*speed**2*2*d/self.tension
                eligible=(we>1)&(speed*d/NU>50)&(pos[:,2]<z0-2*d)
                cells=cells[eligible];pos=pos[eligible];speed=speed[eligible];we=we[eligible];vel=vel[eligible]
                available=self.fraction*min(contraction,len(pos))*d**3
                self.budget+=available
                if len(pos) and available:
                    old_closed=self.prev_sealed[tuple(cells.T)]
                    # Recover an interface point inside the recorded 2mm voxel.
                    # A midpoint linear estimate along the normal of phi=(old+new)/2
                    # and fractional liquid advection locate young gas away from a cubic lattice.
                    prev_phi=self.prev_field[tuple(cells.T)];cur_phi=field[tuple(cells.T)]
                    mid_phi=(cur_phi+prev_phi)*.5
                    grad=[]
                    for dim in (2,1,0):
                        a=cells.copy();b=cells.copy()
                        a[:,dim]=np.maximum(a[:,dim]-1,0);b[:,dim]=np.minimum(b[:,dim]+1,field.shape[dim]-1)
                        grad.append((field[tuple(b.T)]-field[tuple(a.T)]+self.prev_field[tuple(b.T)]-self.prev_field[tuple(a.T)])/(4*d))
                    grad=np.column_stack(grad);norm=np.linalg.norm(grad,axis=1)
                    direction=grad/np.maximum(norm[:,None],1e-6)
                    crossing=np.clip(-prev_phi/np.maximum(cur_phi-prev_phi,1e-8),0,1)
                    shift=-direction*np.clip(mid_phi/np.maximum(norm,1e-6),-.48*d,.48*d)[:,None]
                    shift+=vel*(dt*(1-crossing))[:,None]
                    shift*=np.minimum(1.,.7*d/np.maximum(np.linalg.norm(shift,axis=1),1e-12))[:,None]
                    pos=pos+shift
                    valid_liquid=liquid(pos)
                    # Local curvature length from the capillary-inertial balance;
                    # high-energy refills generate smaller fragments. Accept complete
                    # spheres in descending evidence order, once per source voxel.
                    raw_radius=self.tension/(RHO*speed**2)
                    if self.min_resolved_radius is None:
                        minimum=.00038;radii=np.clip(raw_radius,minimum,.00165)
                        represent=np.ones(len(radii),bool)
                    else:
                        minimum=self.min_resolved_radius
                        represent=raw_radius>=minimum;radii=np.minimum(raw_radius,.00165)
                        # Every eligible cell supplies the same refilled-volume
                        # budget. Do not transfer its sub-cutoff share to larger bubbles.
                        hidden=available*np.mean(~represent)
                        self.unrepresented_budget+=hidden;available-=hidden
                    lengths=np.maximum(.001,speed*dt)
                    strength=we*np.clip(lengths/(2*d),.2,1.)*(1+.20*old_closed)
                    order=np.argsort(-strength,kind='stable')
                    clearance=obstacles.distance(pos,centers,quat)
                    accepted=0
                    for idx in order:
                        r=radii[idx];vol=VOL*r**3
                        if not represent[idx] or vol>available or not valid_liquid[idx] or clearance[idx]<r+BUFFER:continue
                        p=pos[idx]
                        ax=self.shape()[:,0]
                        if len(ax) and np.any(np.linalg.norm(self.xyz-p,axis=1)<ax+r+.00011):continue
                        k=self.append(p,r,vel[idx],np.zeros(3))
                        why='collapsed_pocket' if old_closed[idx] else 'refilled_open_cavity'
                        self.events.append(dict(kind='entrained',source=why,id=k,frame=tstep,cell_zyx=cells[idx].tolist(),volume_ml=float(vol*1e6),we=float(we[idx])))
                        self.source[why]+=vol;self.births[why]+=1
                        available-=vol;self.emitted+=vol;accepted+=1
                        if available < VOL*minimum**3:break
                    if accepted:self.birth_steps.append((tstep,accepted))
        self.previous=selected;self.prev_sealed=sealed;self.prev_flow=flow;self.prev_field=field
        shape,direction=self.shape(),self.axis
        pairs,over=self.pairs(self.xyz,shape[:,0])
        if len(over):self.max_overlap=max(self.max_overlap,float(over.max()))
        if len(self.r):
            self.solid_margin=min(self.solid_margin,float((obstacles.distance(self.xyz,centers,quat)-shape[:,0]).min()))
        self.frames.append((self.ids.copy(),self.xyz.copy(),self.r.copy(),shape,direction.copy(),self.v.copy(),self.rel.copy()))

    def save(self,path,t):
        n=[len(f[0]) for f in self.frames];cols=[np.concatenate([f[j] for f in self.frames]) for j in range(7)]
        names=['id','xyz_m','r_m','axes_m','axis_dir_xyz','velocity_m_s','slip_m_s']
        np.savez_compressed(path,time_s=t,offsets=np.r_[0,np.cumsum(n)].astype('i8'),**dict(zip(names,[cols[0],*[a.astype('f') for a in cols[1:]]])))
        if path.name=='bubbles.npz':
            import json
            (path.parent/'bubble_events.json').write_text(json.dumps(self.events,separators=(',',':')))
        ledger={k:float(self.loss[k]*1e6) for k in ('free_surface_vent','open_cavity_rejoin','resolved_pocket','unresolved_solid','crop_exit')}
        stats=dict(births=sum(self.births.values()),total_ids=self.next_id,peak_active=max(n),active_final=n[-1],capture_fraction=self.fraction,
           source_count=dict(self.births),source_volume_ml={k:float(v*1e6) for k,v in self.source.items()},eligible_gas_budget_ml=self.budget*1e6,
           secondary_gas_born_ml=self.emitted*1e6,sinks_ml=ledger,stats=dict(self.stats),finite_support_max_pair_overlap_mm=self.max_overlap*1e3,
           minimum_rendered_surface_to_solid_mm=self.solid_margin*1e3 if self.solid_margin<1 else None,
           unresolved_subcutoff_budget_ml=self.unrepresented_budget*1e6,min_resolved_daughter_radius_m=self.min_resolved_radius,
           max_integrated_substep_mm=self.substep_dist*1e3,
           secondary_gas_vented_or_rejoined_ml=ledger['free_surface_vent']+ledger['open_cavity_rejoin']+ledger['resolved_pocket'],
           secondary_gas_lost_to_bounds_ml=ledger['unresolved_solid']+ledger['crop_exit'],
           final_active_ml=float(VOL*(self.r**3).sum()*1e6),birth_steps=self.birth_steps)
        return stats
