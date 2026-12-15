"""Independent, orientation-sensitive water-load reference for the 85-body necklace.

This reduced-order engineering model is a comparator for resolved PhysX forces.
It uses a locally planar interface, displaced CAD volume, wetted pressure panels
and skin drag. It does not resolve ventilation, impact pressure or added mass.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def surface_panels(geometry, kind):
    tri=geometry[f'tri_{kind}'].astype(float)
    signed=dot(tri[:,0],np.cross(tri[:,1],tri[:,2]))/6
    buoyancy_center=np.einsum('i,ij->j',signed,tri.sum(axis=1))/(4*signed.sum())
    vertices=np.unique(tri.reshape(-1,3),axis=0)
    hull=ConvexHull(vertices)
    triangles=vertices[hull.simplices]
    directions=hull.equations[:,:3]
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    centers=triangles.mean(axis=1)
    # Coalesce neighboring panel normals so a 480 Hz reference has bounded cost.
    # Keep the original face centroids and oriented areas through area-weighted averaging.
    i=np.arange(128); z=1-2*(i+.5)/len(i); phi=i*np.pi*(3-np.sqrt(5))
    bins=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    groups=np.argmax(directions@bins.T,axis=1)
    panels=[]
    for j in np.unique(groups):
        sel=groups==j; a=areas[sel]
        normal=np.average(directions[sel],axis=0,weights=a)
        normal/=np.linalg.norm(normal)
        panels.append((np.average(centers[sel],axis=0,weights=a),normal,a.sum()))
    return panels,buoyancy_center


class WaterLoads:
    def __init__(self, geometry_path, materials_path, normal_coefficient=1.15, density=1000.):
        records=json.loads(Path(materials_path).read_text())['records']
        self.com=np.array([r['com_m'] for r in records])
        self.volume=np.array([r['volume_m3'] for r in records])
        self.mass=np.array([r['mass_kg'] for r in records])
        self.rho=density
        self.cn=normal_coefficient
        with np.load(geometry_path) as g:
            tags=g['template_per_body']
            templates={k:surface_panels(g,k) for k in np.unique(tags)}
        entries=[(j,*face) for j,k in enumerate(tags) for face in templates[k][0]]
        self.body=np.array([e[0] for e in entries],int)
        self.point=np.stack([e[1] for e in entries])
        self.normal=np.stack([e[2] for e in entries])
        self.area=np.array([e[3] for e in entries])
        self.cob=np.stack([templates[k][1] for k in tags])
        self.length=np.array([max(2*np.linalg.norm(self.point[self.body==i],axis=1)) for i in range(len(tags))])
        projected=np.array([.5*(np.abs(self.normal[self.body==i])*self.area[self.body==i,None]).sum(axis=0)
                            for i in range(len(tags))])
        self.broadside_normal=np.eye(3)[np.argmax(projected,axis=1)]
        self.disk_added_mass=(8./3.)*density*(projected.max(axis=1)/np.pi)**1.5
        self.wet_fraction=np.zeros(len(tags))

    def at(self, origin, quat_xyzw, velocities, angular_velocities, water_velocity, surface):
        """All input vectors are world-space SI. Linear velocity is at the mass center."""
        rot=Rotation.from_quat(quat_xyzw).as_matrix()
        j=self.body
        center=origin+np.einsum('nij,nj->ni',rot,self.com)
        arm=np.einsum('nij,nj->ni',rot[j],self.point-self.com[j])
        normal=np.einsum('nij,nj->ni',rot[j],self.normal)
        point=center[j]+arm
        width=np.maximum(.0001,.6*np.sqrt(self.area))
        wet=np.clip(.5+(surface[j]-point[:,2])/width,0.,1.)
        relative=velocities[j]+np.cross(angular_velocities[j],arm)-water_velocity[j]
        vn=dot(relative,normal)
        tangential=relative-vn[:,None]*normal
        tangential_speed=np.linalg.norm(tangential,axis=1)
        re=np.maximum(tangential_speed*self.length[j]/1.0e-6,1.)
        cf=np.minimum(1.328/np.sqrt(re),.45)
        pressure=self.cn*np.maximum(vn,0.)[:,None]**2*normal
        shear=(cf*tangential_speed)[:,None]*tangential
        face_force=-.5*self.rho*(wet*self.area)[:,None]*(pressure+shear)
        def accumulate(a):
            return np.column_stack([np.bincount(j,weights=a[:,k],minlength=len(origin)) for k in range(3)])
        drag=accumulate(face_force)
        moment=accumulate(np.cross(arm,face_force))
        # Exact closed-body displaced volume at full immersion. In partial immersion
        # interpolate according to the current hull's vertical extent, separately per setting.
        lo=np.full(len(origin),np.inf);hi=np.full(len(origin),-np.inf)
        np.minimum.at(lo,j,point[:,2]);np.maximum.at(hi,j,point[:,2])
        volume_fraction=np.clip((surface-lo)/np.maximum(hi-lo,1.e-8),0.,1.)
        self.wet_fraction=volume_fraction
        buoy=np.zeros_like(drag);buoy[:,2]=self.rho*9.81*self.volume*volume_fraction
        buoy_arm=np.einsum('nij,nj->ni',rot,self.cob-self.com)
        return drag+buoy,moment+np.cross(buoy_arm,buoy),drag
