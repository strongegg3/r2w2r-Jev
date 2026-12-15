"""Join the actual full-tank coarse field to the 2 mm observation window."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes


def _regular_axis(fine, coarse, low, high):
    fine=fine[(fine>low)&(fine<high)]
    step=float(np.median(np.diff(fine)))
    out=np.r_[coarse[(coarse>low)&(coarse<fine[0]-.55*step)],fine,
              coarse[(coarse<high)&(coarse>fine[-1]+.55*step)]]
    return np.unique(out), np.searchsorted(out,fine[0]),np.searchsorted(out,fine[-1])+1


def _axis_weights(x, old):
    ind=np.clip(np.searchsorted(old,x)-1,0,len(old)-2)
    w=np.clip((x-old[ind])/(old[ind+1]-old[ind]),0,1).astype('f')
    return ind,w


def fold(a,i,w,dim):
    sh=[1]*a.ndim;sh[dim]=len(i);w=w.reshape(sh)
    return np.take(a,i,axis=dim)*(1-w)+np.take(a,i+1,axis=dim)*w


def make_shell(field,axes,bounds,surface_floor):
    # A homogeneous liquid section may span the interval between the native
    # near-surface window and real floor. Its only optical surface is at the floor.
    x,y,z=axes
    bottom=bounds[4]
    if z[0]>bottom+1e-5:
        field=np.concatenate([np.ones_like(field[:1]),field])
        z=np.r_[bottom+min(.001,(z[0]-bottom)*.25),z]
    pad=np.pad(field,1,constant_values=-1.)
    vert,tri,_,_=marching_cubes(pad,0,allow_degenerate=False)
    uvw=vert[:,::-1]
    extended=(np.r_[bounds[0],x,bounds[1]],np.r_[bounds[2],y,bounds[3]],np.r_[bottom,z,z[-1]+(z[-1]-z[-2])])
    xyz=np.column_stack([np.interp(uvw[:,i],np.arange(len(a)),a) for i,a in enumerate(extended)]).astype('f')
    plane=np.zeros((len(xyz),5),bool)
    for i,bidx in ((0,0),(1,2)):
        for high in (0,1):
            sel=uvw[:,i]>len(axes[i]) if high else uvw[:,i]<1
            xyz[sel,i]=bounds[bidx+high];plane[sel,bidx+high]=True
    sel=uvw[:,2]<1;xyz[sel,2]=bottom;plane[sel,4]=True
    groups=np.any(np.all(plane[tri],axis=1),axis=1).astype('B')
    signed=np.einsum('ij,ij->i',xyz[tri[:,0]],np.cross(xyz[tri[:,1]],xyz[tri[:,2]])).sum()
    if signed<0:tri=tri[:,[0,2,1]]
    return xyz,tri.astype('i'),groups


class FullTank:
    def __init__(self, path, fine_axes, bounds):
        self.archive=np.load(path)
        self.coarse=[self.archive[n] for n in ('x_m','y_m','z_m')]
        self.fine=fine_axes
        self.bounds=np.array(bounds,float)
        xx,x1,x2=_regular_axis(fine_axes[0],self.coarse[0],*bounds[:2])
        yy,y1,y2=_regular_axis(fine_axes[1],self.coarse[1],*bounds[2:4])
        fx0=np.searchsorted(fine_axes[0],xx[x1]);fy0=np.searchsorted(fine_axes[1],yy[y1])
        self.fine_xy=(slice(fy0,fy0+y2-y1),slice(fx0,fx0+x2-x1))
        self.insert=(slice(y1,y2),slice(x1,x2))
        self.xy=[xx,yy]
        self.xw=_axis_weights(xx,self.coarse[0]);self.yw=_axis_weights(yy,self.coarse[1])
        iy,ix=np.meshgrid(np.arange(y2-y1),np.arange(x2-x1),indexing='ij')
        edge=np.minimum(np.minimum(ix,x2-x1-1-ix),np.minimum(iy,y2-y1-1-iy))
        self.blend=np.clip(edge/3,0,1).astype('f')
        self.last_deep=None
        self.dc=float(np.median(np.diff(self.coarse[2])))
        self.times=self.archive['time_s']
        self.frame_cache={};self.last_deep_ci=-1;self.deep_summary=None;self.confirmed=None

    def coarse_field(self,idx,z0):
        if idx not in self.frame_cache:
            cz=self.coarse[2]
            counts=self.archive[f'density_counts_{idx:04d}'].astype('f')
            arr=ndi.gaussian_filter(counts,.80,mode='nearest')
            b=float(np.median(arr[(cz>z0-.15)&(cz<z0-.045),3:-3,3:-3]))
            if b<=2:raise ValueError('Insufficient coarse liquid bulk samples')
            self.frame_cache[idx]=(arr/b-.48,b)
            for j in list(self.frame_cache):
                if j<idx-2:del self.frame_cache[j]
        return self.frame_cache[idx]

    def far_surface(self,t,z0):
        j=int(np.clip(np.searchsorted(self.times,t),1,len(self.times)-1));i=j-1
        w=np.clip((t-self.times[i])/(self.times[j]-self.times[i]),0,1)
        cz=self.coarse[2];zsel=(cz>z0-.10)&(cz<z0+.09)
        zz=cz[zsel]
        a=self.coarse_field(i,z0)[0][zsel,3:-3,3:-3]
        b=self.coarse_field(j,z0)[0][zsel,3:-3,3:-3]
        level=a*(1-w)+b*w
        # Median of measured column crossings keeps broad water-level drift out
        # of a local impact cavity. The pendant occupies a small tank-area fraction.
        below=level>0
        idx=len(zz)-1-np.argmax(below[::-1],axis=0)
        ok=(idx<len(zz)-1)&np.any(below,axis=0)
        iy,ix=np.nonzero(ok);k=idx[iy,ix]
        h=zz[k]+(zz[k+1]-zz[k])*level[k,iy,ix]/np.maximum(level[k,iy,ix]-level[k+1,iy,ix],1e-8)
        if not len(h):raise ValueError('No bulk free-surface crossing')
        return float(np.median(h))

    def sample(self,i,t,field,centers,quat,solids,z0,write_mesh=True):
        cj=int(np.clip(np.searchsorted(self.times,t),1,len(self.times)-1));ck=cj-1
        blend=np.clip((t-self.times[ck])/(self.times[cj]-self.times[ck]),0,1)
        ci=cj if blend>=1-1e-6 else ck
        if t<self.times[0]-1e-5 or t>self.times[-1]+np.median(np.diff(self.times))+1e-5:raise ValueError('Coarse and fine clocks do not overlap')
        caxes=self.coarse;cx,cy,cz=caxes;d=self.dc
        native,b=self.coarse_field(ci,z0)
        # Diagnostic deep void thresholds are stricter than the near-surface
        # iso. Exclude the uncertain water/solid and tank contact-shell region.
        if ci!=self.last_deep_ci:
            raw=(native<-.20)&(cz[:,None,None]<self.fine[2][0]-d)&(cz[:,None,None]>self.bounds[4]+2*d)
            raw[:,:,:2]=False;raw[:,:,-2:]=False;raw[:,:2]=False;raw[:,-2:]=False
            rawcount=int(raw.sum())
            if rawcount:
                solid=solids.mask(caxes,centers,quat,.85*d+.002)
                raw &= ~solid
            lbl,nc=ndi.label(raw);sizes=np.bincount(lbl.ravel(),minlength=nc+1)
            allowed=(sizes>=4);allowed[0]=False;deep=allowed[lbl]
            if self.last_deep is None:confirmed=np.zeros_like(deep)
            else:
                keep=np.zeros(nc+1,bool);keep[np.unique(lbl[ndi.binary_dilation(self.last_deep,iterations=2)&deep])]=True;keep[0]=False
                confirmed=keep[lbl]
            self.last_deep=deep;self.last_deep_ci=ci;self.confirmed=confirmed
            self.deep_summary=dict(coarse_frame=ci,coarse_bulk_count=b,deep_raw_low_density_cells=rawcount,deep_supported_components=int(ndi.label(confirmed)[1]),
                                   deep_supported_volume_ml=float(confirmed.sum()*d**3*1e6))
        confirmed=self.confirmed;s=self.deep_summary.copy()
        if not write_mesh:return None,s
        cf=(1-blend)*self.coarse_field(ck,z0)[0]+blend*self.coarse_field(cj,z0)[0]
        # Coarse water-top scalar outside the high-resolution window. Extrapolate
        # interior values solely through the numerically depleted wall skin.
        cf[:,:,:2]=cf[:,:,2:3];cf[:,:,-2:]=cf[:,:,-3:-2]
        cf[:,:2,:]=cf[:,2:3,:];cf[:,-2:,:]=cf[:,-3:-2,:]
        top_air=cf<0;seed=np.zeros_like(top_air);seed[-1]=top_air[-1]
        outer=ndi.binary_propagation(seed,mask=top_air)
        cf[top_air&~outer]=.05
        fy,fx=self.fine_xy;local=field[:,fy,fx]
        has_air=np.flatnonzero(np.any(local<0,axis=(1,2)))
        first=max(0,(has_air[0]-3) if len(has_air) else 0)
        z=self.fine[2][first:];zw=_axis_weights(z,cz)
        composite=fold(cf,*zw,dim=0)
        composite=fold(composite,*self.yw,dim=1)
        composite=fold(composite,*self.xw,dim=2)
        wy,wx=self.insert;zone=composite[:,wy,wx]
        zone*=1-self.blend
        zone+=local[first:]*self.blend
        xx,yy=self.xy
        xyz,tri,group=make_shell(composite,(xx,yy,z),self.bounds,self.bounds[4])
        if np.any(confirmed):
            # Independently closed gas skins have normals facing into air. The
            # native coarse grid cannot support sub-voxel shape information.
            extra_verts=[];extra_tris=[]
            ll,nn=ndi.label(confirmed)
            for label,box in enumerate(ndi.find_objects(ll),1):
                if box is None:continue
                box=tuple(slice(max(0,q.start-1),min(size,q.stop+1)) for q,size in zip(box,ll.shape))
                f=np.pad((ll[box]==label).astype('f'),1)
                vv,ff,_,_=marching_cubes(f,.5,allow_degenerate=False)
                origins=np.array([q.start-1 for q in box]);coord=(vv+origins)[:,::-1]
                v=np.column_stack([np.interp(coord[:,j],np.arange(len(a)),a) for j,a in enumerate(caxes)]).astype('f')
                signed=np.einsum('ij,ij->i',v[ff[:,0]],np.cross(v[ff[:,1]],v[ff[:,2]])).sum()
                if signed>0:ff=ff[:,[0,2,1]]
                extra_tris.append(ff+len(xyz)+sum(len(x) for x in extra_verts));extra_verts.append(v)
            xyz=np.vstack([xyz,*extra_verts]);tri=np.vstack([tri,*extra_tris]);group=np.r_[group,np.zeros(sum(len(a) for a in extra_tris),'B')]
        return (xyz,tri,group),s
