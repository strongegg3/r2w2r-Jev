"""Independent optical contact audit for saved bubble observations, in physical metres."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def distance_from_triangles(triangles, point):
    """Exact point–triangle distance, including degenerate edge triangles."""
    a, b, c = (triangles[:, i] - point for i in range(3))
    e, f = b - a, c - a
    normal = np.cross(e, f)
    nn = dot(normal, normal)
    safe = np.maximum(nn, 1e-35)
    u = dot(np.cross(-a, f), normal) / safe
    v = dot(np.cross(e, -a), normal) / safe
    inside = (nn > 1e-35) & (u >= 0) & (v >= 0) & (u+v <= 1)
    best = np.where(inside, dot(normal, a)**2 / safe, np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        edge = y-x
        h = np.clip(-dot(x, edge) / np.maximum(dot(edge, edge),1e-35), 0., 1.)
        near = x + h[:,None]*edge
        best = np.minimum(best, dot(near, near))
    return np.sqrt(best)


def templates(geo):
    result = {}
    for template in np.unique(geo['template_per_body']):
        tri = geo[f'tri_{template}'].astype(np.float64)
        centers = tri.mean(axis=1)
        radius = np.linalg.norm(tri - centers[:,None,:], axis=2).max(axis=1)
        # A fixed oblique ray avoids repeatedly following mesh rings or coplanar facets.
        basis=Rotation.from_rotvec([.613,-.917,.427]).as_matrix()
        projected=tri@basis
        result[int(template)] = (tri, centers, radius, cKDTree(centers),
                                 np.linalg.norm(tri,axis=2).max(), radius.max(),basis,
                                 projected,projected.min(axis=1),projected.max(axis=1))
    return result


def inside_solid(point,tri,lo,hi):
    """Signed ray crossings on outward-oriented solids, including overlapping settings."""
    if (point<lo.min(axis=0)).any() or (point>hi.max(axis=0)).any():return False
    selected=(hi[:,0]>point[0])&(lo[:,1:]<=point[1:]).all(axis=1)&(hi[:,1:]>=point[1:]).all(axis=1)
    origin,e,f=(x-point for x in tri[selected].transpose(1,0,2))
    e=e-origin;f=f-origin
    det=e[:,1]*f[:,2]-e[:,2]*f[:,1]
    good=np.abs(det)>1e-18
    if not good.any():return False
    e,f,origin,det=e[good],f[good],origin[good],det[good]
    u=(-origin[:,1]*f[:,2]+origin[:,2]*f[:,1])/det
    v=(-e[:,1]*origin[:,2]+e[:,2]*origin[:,1])/det
    hit=(u>=0)&(v>=0)&(u+v<1)&(origin[:,0]+u*e[:,0]+v*f[:,0]>0)
    return abs(np.sign(det[hit]).sum())>=.5


def ellipsoid_contact(delta, shape_i, shape_j):
    """Squared separation scale, via the bracketed Perram–Wertheim maximum for each pair."""
    def value(fraction):
        f=fraction[:,None,None]
        s=(1-f)*shape_i+f*shape_j
        solution=np.linalg.solve(s,delta[:,:,None])[:,:,0]
        return fraction*(1-fraction)*dot(delta,solution)
    lo=np.zeros(len(delta));hi=np.ones(len(delta))
    for _ in range(32):
        left=(2*lo+hi)/3;right=(lo+2*hi)/3
        inc=value(left)<value(right)
        lo=np.where(inc,left,lo);hi=np.where(inc,hi,right)
    return np.sqrt(value((hi+lo)/2))


def swept_chords(ids, positions, radii, bounds):
    """Check constant-velocity playback between stored frames for persistent pairs."""
    deepest=0.;total=0;bad=None
    for k in range(len(bounds)-2):
        a,b,c=map(int,bounds[k:k+3])
        common,u,v=np.intersect1d(ids[a:b],ids[b:c],return_indices=True)
        if len(common)<2:continue
        start=positions[a+u].astype(float);end=positions[b+v].astype(float)
        rad=np.minimum(radii[a+u],radii[b+v])
        change=end-start
        bound=rad+np.linalg.norm(change,axis=1)*.5
        centers=(start+end)*.5
        pairs=cKDTree(centers).query_pairs(2*bound.max(),output_type='ndarray')
        if not len(pairs):continue
        i,j=pairs.T
        delta=start[i]-start[j]; velocity=change[i]-change[j]
        frac=np.clip(-dot(delta,velocity)/np.maximum(1e-20,dot(velocity,velocity)),0,1)
        depths=rad[i]+rad[j]-np.linalg.norm(delta+frac[:,None]*velocity,axis=1)
        # Report interior-only events that would not be found by the endpoint audit.
        at_ends=np.maximum(rad[i]+rad[j]-np.linalg.norm(delta,axis=1),
                           rad[i]+rad[j]-np.linalg.norm(delta+velocity,axis=1))
        kept=np.flatnonzero((depths>.0001)&(at_ends<=.0001))
        total+=len(kept)
        if len(kept):
            idx=kept[depths[kept].argmax()]
            if depths[idx]>deepest:
                deepest=float(depths[idx]);bad=dict(frame=k,phase=float(frac[idx]),ids=common[pairs[idx]].tolist())
    return dict(interior_only_pair_intervals_above_01mm=total,max_interior_only_mm=deepest*1000,worst=bad,
                note='Straight interpolation of saved points; the substep tracker may take a curved path.')


def run(motion_path, bubble_path, geometry_path):
    motion, bubbles = np.load(motion_path), np.load(bubble_path)
    ticks = bubbles['time_s']
    assert np.allclose(ticks, motion['time_s'], rtol=0, atol=1e-7)
    p, axes, ids, bounds = (bubbles[s] for s in ('xyz_m','axes_m','id','offsets'))
    assert bounds[-1] == len(p) and np.isfinite(p).all() and (axes>0).all()
    geom = np.load(geometry_path)
    kind = geom['template_per_body']
    library=templates(geom)
    centers=motion['xyz_m']
    orient=motion['quat_xyzw']
    motions=Rotation.from_quat(orient.reshape(-1,4)).as_matrix().reshape(*orient.shape[:2],3,3)
    rigid_ids=motion['names']
    minimum_axes = axes.min(axis=1)
    shape=np.zeros((len(axes),3,3),dtype=float)
    for j in range(3):
        shape[:,j,j]=axes[:,j].astype(float)**2
    if 'axis_dir_xyz' in bubbles and len(axes):
        n=bubbles['axis_dir_xyz'].astype(float)
        if not np.allclose(np.linalg.norm(n,axis=1),1.,atol=5e-4):
            raise ValueError('Bubble orientation is not a unit vector')
        if not np.allclose(axes[:,0],axes[:,1],rtol=1e-5,atol=1e-8):
            raise ValueError('One symmetry axis cannot describe a triaxial ellipsoid')
        n=n/np.linalg.norm(n,axis=1,keepdims=True)
        aa=axes[:,0,None,None].astype(float)**2
        cc=axes[:,2,None,None].astype(float)**2
        shape=aa*np.eye(3)[None]+(cc-aa)*n[:,:,None]*n[:,None,:]
    elif 'quat_xyzw' in bubbles and len(axes):
        orientation=Rotation.from_quat(bubbles['quat_xyzw']).as_matrix()
        shape=orientation@shape@orientation.transpose(0,2,1)
    pair_observations, pair_ids = set(), set()
    solid_obs,solid_ids=set(),set()
    pair_count, solid_count=0,0
    deepest_pair,deepest_solid={},{}
    ellipsoid_hits=0;worst_scale=1.;ellipsoid_solid_hits=0;inside_count=0
    max_solid_contraction=0.
    for frame,(start,stop) in enumerate(zip(bounds[:-1],bounds[1:])):
        if start==stop: continue
        pos=p[start:stop].astype(float)
        radius=minimum_axes[start:stop].astype(float)
        pairs=cKDTree(pos).query_pairs(2*axes[start:stop].max(),output_type='ndarray')
        if len(pairs):
            i,j=pairs.T
            distance=np.linalg.norm(pos[i]-pos[j],axis=1)
            relevant=distance < axes[start+i].max(axis=1)+axes[start+j].max(axis=1)
            if relevant.any():
                ia,ja=i[relevant],j[relevant]
                scale=ellipsoid_contact(pos[ia]-pos[ja],shape[start+ia],shape[start+ja])
                ellipsoid_hits+=int((scale<.95).sum())
                worst_scale=min(worst_scale,float(scale.min()))
            penetration=radius[i]+radius[j]-distance
            keep=penetration>.00010
            for ii,jj in pairs[keep]:
                pair_observations.update((int(start+ii),int(start+jj)))
                pair_ids.update((int(ids[start+ii]),int(ids[start+jj])))
            pair_count+=int(keep.sum())
            best=int(penetration.argmax())
            if penetration[best]*1000 > deepest_pair.get('mm',0):
                deepest_pair=dict(mm=float(penetration[best]*1000),time_s=float(ticks[frame]),
                                  ids=ids[start+pairs[best]].astype(int).tolist())
        for body,k in enumerate(kind):
            tri,centers_local,rad,tree,body_bound,max_rad,basis,proj,plo,phi=library[k]
            d=pos-centers[frame,body]
            outer=axes[start:stop].max(axis=1)
            candidates=np.flatnonzero(np.linalg.norm(d,axis=1)<=body_bound+outer)
            for idx in candidates:
                local=d[idx]@motions[frame,body]
                inside_count+=int(inside_solid(local@basis,proj,plo,phi))
                possible=tree.query_ball_point(local,outer[idx]+max_rad)
                if not possible:continue
                possible=np.array(possible)
                within=np.linalg.norm(centers_local[possible]-local,axis=1)<=outer[idx]+rad[possible]
                candidates_tri=possible[within]
                if not len(candidates_tri):continue
                gap=radius[idx]-distance_from_triangles(tri[candidates_tri],local).min()
                # Affinely map the world ellipsoid to the unit sphere. The minimum
                # transformed point–triangle distance is its exact tangency scale.
                chol=np.linalg.cholesky(shape[start+idx])
                delta_world=(tri[candidates_tri]-local)@motions[frame,body].T
                unit=np.linalg.solve(chol,delta_world.reshape(-1,3).T).T.reshape(-1,3,3)
                contraction=max(0.,1.-distance_from_triangles(unit,np.zeros(3)).min())
                ellipsoid_solid_hits+=int(contraction>.05)
                max_solid_contraction=max(max_solid_contraction,contraction)
                if gap>.00010:
                    solid_count+=1
                    solid_obs.add(int(start+idx));solid_ids.add(int(ids[start+idx]))
                if gap*1000 > deepest_solid.get('mm',0):
                    deepest_solid=dict(mm=float(gap*1000),id=int(ids[start+idx]),
                                       body=str(rigid_ids[body]),time_s=float(ticks[frame]))
    aspect=axes.max(axis=1)/minimum_axes if len(p) else np.array([1.])
    max_depth=max(0.,float(motion['water_z_m'])-float(p[:,2].min())) if len(p) else 0.
    relative_volume_error=np.max(abs(axes.astype(float).prod(axis=1)/bubbles['r_m'].astype(float)**3-1)) if len(p) else 0.
    return dict(motion_sha256=hashlib.sha256(motion_path.read_bytes()).hexdigest(),
                bubbles_sha256=hashlib.sha256(bubble_path.read_bytes()).hexdigest(),
                observations=len(p),ids=len(np.unique(ids)),frames=len(ticks),threshold_mm=.10,
                pair_frames_deeper_than_threshold=pair_count,pair_observations=len(pair_observations),
                pair_observations_fraction=len(pair_observations)/max(1,len(p)),pair_ids=len(pair_ids),
                deepest_pair_intrusion=deepest_pair,body_contacts_deeper_than_threshold=solid_count,
                center_inside_solid_frame_pairs=inside_count,
                ellipsoid_solid_surface_frame_pairs_over_5pct_contraction=ellipsoid_solid_hits,
                maximum_uniform_ellipsoid_contraction_to_separate_from_solid_surface_pct=100*max_solid_contraction,
                ellipsoid_pair_frames_over_5pct_contraction=ellipsoid_hits,
                maximum_uniform_contraction_to_remove_overlap_pct=100*(1-worst_scale),
                deepest_secondary_bubble_center_below_undisturbed_plane_m=max_depth,
                hydrostatic_max_ideal_gas_radius_change_pct=100*(1-(101325/(101325+1000*9.81*max_depth))**(1/3)),
                max_ellipsoid_volume_error_relative_to_equivalent_sphere=float(relative_volume_error),
                linear_interframe_check=swept_chords(ids,p,minimum_axes,bounds),
                body_observations=len(solid_obs),body_ids=len(solid_ids),deepest_body_intrusion=deepest_solid,
                aspect_ratio_percentiles_50_95_100=np.percentile(aspect,[50,95,100]).tolist(),
                method='Absolute intrusion uses the inscribed sphere. Independent oriented ellipsoid tangency uses Perram–Wertheim for pairs and affine unit-sphere distance for triangles. Closed oriented jewelry solids are also tested for embedded bubble centers by signed ray crossings.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('motion','bubbles','geometry','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.motion,a.bubbles,a.geometry),indent=2))
