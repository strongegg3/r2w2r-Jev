"""Articulate the free fingers into the palm, keeping the thumb/index chain pinch."""
from pathlib import Path
import sys,json,math,bpy,numpy as np
from mathutils import Vector,Quaternion
BASE=Path(__file__).resolve().parents[2];ASSETS=BASE/'v7/actors'

def bones():return {k:np.array(v) for k,v in json.loads((ASSETS/'Rose-joints.json').read_text()).items()}

def relax(scene):
 hand=bpy.data.objects['Rose r articulated hand'];keys=hand.data.shape_keys
 for sk in list(keys.key_blocks):
  if sk.name.startswith(('Relaxed middle','Contact compression')):hand.shape_key_remove(sk)
 j=bones();wrist=j['r-hand'];points=np.array([[j[f'r-finger-{i}-{k}']-wrist for k in (1,2,3,4)] for i in range(1,6)]);rest=np.array([v.co[:] for v in keys.reference_key.data]);palm=-np.cross(points[2,-1],points[1,-1]-points[4,-1]);palm/=np.linalg.norm(palm);dist=np.full((len(rest),5),np.inf)
 for i,bs in enumerate(points):
  for a,b in zip(bs[:-1],bs[1:]):
   d=b-a;t=np.clip(((rest-a)@d)/(d@d),0,1);dist[:,i]=np.minimum(dist[:,i],np.linalg.norm(rest-(a+t[:,None]*d),axis=1))
 w=np.exp(-((dist/.0095)**2));w/=np.maximum(w.sum(1)[:,None],1.e-7);result=rest.copy()
 for i,angs in [(2,(23,36,16)),(3,(29,45,21)),(4,(33,48,24))]:
  bs=points[i].copy();v=rest.copy();axis0=bs[-1]-bs[0];axis0/=np.linalg.norm(axis0);depth=(rest-bs[0])@axis0
  for k,angle in enumerate(angs):
   vec=bs[k+1]-bs[k];vec/=np.linalg.norm(vec);axis=np.cross(vec,palm);axis/=np.linalg.norm(axis);R=np.array(Quaternion(Vector(axis),math.radians(angle)).to_matrix());s=np.clip((depth-(points[i,k]-points[i,0])@axis0+.0045)/.009,0,1);s=s*s*(3-2*s);v+=s[:,None]*((v-bs[k])@R.T+bs[k]-v);bs[k+1:]=(bs[k+1:]-bs[k])@R.T+bs[k]
  result+=w[:,i,None]*(v-rest)
 key=hand.shape_key_add(name='Relaxed medial fingers | palmar flexion',from_mix=False);key.data.foreach_set('co',result.astype('f4').ravel())
 for k,value in [(1,.72),(26,.84),(47,.88),(55,.82),(62,.56),(74,.36),(96,.36)]:key.value=value;key.keyframe_insert('value',frame=k)
 scene.frame_set(1)
if __name__=='__main__':
 relax(bpy.context.scene);out=Path(sys.argv[sys.argv.index('--')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()),compress=True)
