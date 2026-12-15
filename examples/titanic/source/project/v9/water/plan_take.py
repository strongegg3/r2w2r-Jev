"""One upright camera through native liquid, measured necklace descent, bed and title."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

R=Path(__file__).resolve().parents[2]
def s(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def camera_basis(theta,pitch):
 y,e=np.radians([theta,pitch])
 r=np.array([np.cos(y),np.sin(y),0.]);b=np.array([np.sin(y)*np.cos(e),-np.cos(y)*np.cos(e),np.sin(e)])
 return np.stack([r,np.cross(b,r),b],axis=1)
def camera_for_uv(g,basis,scope,uv,lens):
 depth=scope*lens/36
 local=np.r_[(uv[0]-540)*scope/1080,(675-uv[1])*scope/1080,-depth]
 m=np.eye(4);m[:3,:3]=basis;m[:3,3]=g-basis@local
 return m
def project(p,m,lens):
 local=(np.atleast_2d(p)-m[:3,3])@m[:3,:3];z=-local[:,2]
 return np.c_[540+1080*lens/36*local[:,0]/z,675-1080*lens/36*local[:,1]/z]
def build(a):
 f=np.arange(348,677)
 ar=json.loads((R/'v9/air/water-entry.json').read_text())['records'];last,prev=ar[-1],ar[-2]
 m=np.load(a.motion);sub=np.load(R/'v9/water/palm-extended/submotion.npz')
 ev=json.loads((a.motion.parent/'measure.json').read_text())['events'];bed=ev['pendant_contact'];chain=ev['last_chain_contact']
 keys=[348,354,370,386,400,421,452,487,517,546,562,593,617,676]
 # C1 optical-time reparameterization. Native samples are drawn from a single ordered take.
 ticks=PchipInterpolator(keys,[0,22,53,80,108,164,280,400,bed*4-95,bed*4,bed*4+29,chain*4,1090,2408])(f)
 t=np.where(ticks<=312,np.rint(ticks),ticks)
 assert (np.diff(t)>0).all()
 k=t/4;ids=np.clip(k.astype(int),0,601);w=(k-ids)[:,None,None]
 p=m['xyz_m'][ids]*(1-w)+m['xyz_m'][ids+1]*w
 q0=m['quat_xyzw'][ids];q1=m['quat_xyzw'][ids+1]
 q=q0*(1-w)+q1*w*np.sign((q0*q1).sum(axis=-1,keepdims=True));q/=np.linalg.norm(q,axis=-1,keepdims=True)
 early=t<=312
 p[early]=sub['xyz_m'][t[early].astype(int)];q[early]=sub['quat_xyzw'][t[early].astype(int)]
 gem=p[:,0];mat=np.array(last['camera_matrix_world']);m0=np.array(prev['camera_matrix_world'])
 theta=np.degrees(np.arctan2(mat[1,0],mat[0,0]));thprev=np.degrees(np.arctan2(m0[1,0],m0[0,0]))
 phi=last['elevation_deg'];headwidth=last['scope_at_gem_m'];lens0=last['lens_mm']
 def tr(ks,vs,initial=None):
  c=PchipInterpolator(ks,vs);sv=c.derivative()(ks);sv[-1]=0
  if initial is not None:sv[0]=initial
  return CubicHermiteSpline(ks,vs,sv)(f)
 delta=gem[-1,:2]-np.mean(p[-1,1:,:2],axis=0)
 orientation=np.degrees(np.arctan2(delta[1],delta[0]))
 end=theta+((orientation-theta+180)%360-180)+7
 yaw=tr([348,355,380,404,450,510,553,610,676],[theta,theta-2,theta-17,theta-20,theta-8,theta+17,(theta+end)/2,end,end],theta-thprev)
 pitch=tr([348,355,369,377,384,390,396,401,407,418,434,455,500,530,557,605,676],
          [phi,phi+.1,12.8,18,38,58,73,71,53,25,8,5,7,13,25,49,49],phi-prev['elevation_deg'])
 lenses=tr([348,359,370,378,384,390,396,401,408,419,435,470,522,580,633,676],
           [lens0,49,55,52,39,29,23,20,25,39,55,66,71,76,80,80],lens0-prev['lens_mm'])
 base=tr([348,356,370,385,401,420,451,490,525,552,590,635,676],[headwidth,.241,.213,.220,.207,.19,.177,.183,.167,.153,.15,.15,.15],headwidth-prev['scope_at_gem_m'])
 u=tr([348,355,376,398,433,502,549,600,676],[last['gem_px'][0],562,567,567,553,560,601,650,650],last['gem_px'][0]-prev['gem_px'][0])
 v=tr([348,354,369,386,394,402,423,460,501,539,560,604,676],[last['gem_px'][1],880,1000,910,762,765,915,900,920,915,900,762,762],last['gem_px'][1]-prev['gem_px'][1])
 bases=np.array([camera_basis(y,el) for y,el in zip(yaw,pitch)])
 roll=tr([348,375,386,395,404,418,676],[0,0,2.4,6.5,5.0,0,0],0)
 for i,z in enumerate(roll):
  bases[i]=bases[i]@Rotation.from_rotvec([0,0,np.deg2rad(z)]).as_matrix()

 geom=np.load(R/'v2/physics/material_geometry.npz');temp=geom['template_per_body']
 lo=np.array([geom[f'tri_{k}'].reshape(-1,3).min(0) for k in np.unique(temp)]);hi=np.array([geom[f'tri_{k}'].reshape(-1,3).max(0) for k in np.unique(temp)])
 local=np.array([[(lo[k]+.5*(i+1)*(hi[k]-lo[k])) for i in np.array(np.meshgrid(*[[-1,1]]*3)).T.reshape(-1,3)] for k in range(len(lo))])
 rot=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(len(f),85,3,3)
 vv=(rot@local[temp].transpose(0,2,1)).transpose(0,1,3,2)+p[:,:,None,:]
 aims=[];scopes=[];bounds=[]
 for i in range(len(f)):
  b=bases[i];vs=vv[i].reshape(-1,3);h=vs@b;mid=(h.min(0)+h.max(0))/2
  target=b@mid
  scope=1.30*max(np.ptp(h[:,0]),.8*np.ptp(h[:,1]))
  bounds.append(scope)
  aims.append(target)
 scopes=np.asarray(bounds)
 targets=gaussian_filter1d(np.array(aims),3,axis=0,mode='nearest')
 scopes=np.maximum(scopes,gaussian_filter1d(scopes,4,mode='nearest'))*1.05
 follow=s((f-394)/44)
 width=(1-follow)*base+follow*np.maximum(scopes,.103)
 stable=s((f-574)/36)
 width=width*(1-stable)+stable*(max(scopes[-1]*.79,.101))
 track=json.loads((R/'v9/water/flight/trajectories.json').read_text())['tracks'][0]
 ds=np.array([s['xyz_m'] for s in track['samples']]);dt=np.array([s['tick'] for s in track['samples']])
 drop=np.column_stack([np.interp(t,dt,ds[:,a]) for a in range(3)])
 rows=[]
 for i,num in enumerate(f):
  b=bases[i];w=width[i];L=lenses[i];g=gem[i]
  source=camera_for_uv(g,b,w,(u[i],v[i]),L)
  handoff=s((num-351)/16)*(1-s((num-379)/18))
  xy=project(np.vstack([drop[i],g]),source,L)[:,0]
  depth=-((np.vstack([drop[i],g])-source[:3,3])@b)[:,2]
  ww=np.array([.53,.47])
  source[:3,3]+=b[:,0]*((ww@xy-540)/(30*L*np.sum(ww/depth))*handoff)
  aim=targets[i];dest=b[:,2]*w*L/36+aim
  source[:3,3]=(1-follow[i])*source[:3,3]+follow[i]*dest
  if i==0:source=mat.copy()
  uv=project(p[i],source,L);saf=project(vv[i].reshape(-1,3),source,L)
  rows.append(dict(frame=int(num),tick480=float(t[i]),camera_matrix_world=source.tolist(),lens_mm=float(L),extent_m=float(w),yaw_deg=float(yaw[i]),pitch_deg=float(pitch[i]),gem_px=uv[0].tolist(),bodies_xy_px=uv.tolist(),cad_bounds_px=[*saf.min(0),*saf.max(0)],eye_height=float(source[2,3]),floor_z_m=float(m['floor_z_m'])))
 np.savez_compressed(a.out.with_suffix('.npz'),xyz_m=p.astype('f4'),quat_xyzw=q.astype('f4'),tick480=t)
 a.out.write_text(json.dumps(dict(records=rows,motion_cache=str(a.motion.resolve().relative_to(R)),native_water='v9/water/palm-extended/particles',air_handoff_tick=1108,full_frames=[348,676],touch_frame=354,bed_frame=546),separators=(',',':')))
 print('crossing',[(r['frame'],round(r['tick480'],1),round(r['eye_height'],3),np.round(r['gem_px']).tolist()) for r in rows if r['frame'] in [348,349,354,370,386,400,421,452,490,546,580,676]])
 print('pose seam',np.max(abs(p[0]-sub['xyz_m'][0])),np.max(abs(uv-np.array(rows[-1]['bodies_xy_px']))))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('motion',type=Path);ap.add_argument('out',type=Path);build(ap.parse_args())

