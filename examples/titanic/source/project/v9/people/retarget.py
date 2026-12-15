"""Retarget the real right hand around its unchanged chain pin, then solve the elbow."""
import math,json,sys
from pathlib import Path
import numpy as np,bpy
from mathutils import Vector,Matrix,Quaternion,Euler
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));sys.path.insert(0,str(P.parents[1]/'v8/people'))
import natural_hand

def apply_pose(scene):
 natural_hand.relax(scene);j=natural_hand.bones();d=np.load(natural_hand.ASSETS/'Rose.npz');goal=Matrix(json.loads((P/'desired.json').read_text())['R_body']).to_quaternion();s=j['r-shoulder'];e0=j['r-elbow'];w0=j['r-hand'];L1=np.linalg.norm(e0-s);L2=np.linalg.norm(w0-e0);pin=.5*(j['r-finger-1-4']+j['r-finger-2-4'])-w0
 wr=bpy.data.objects['Rose r wrist'];el=bpy.data.objects['Rose r forearm sleeve'];up=bpy.data.objects['Rose r upper sleeve'];arm=[];source=[]
 for name in ('suit','neckline'):
  model=bpy.data.objects['Rose '+name];arm.append((model,d[name+'_v'],d[name+'_weights']))
 for k in range(1,scene.frame_end+1):scene.frame_set(k);source.append((np.array(wr.location),np.array(el.location),wr.rotation_quaternion.copy()))
 for side in ('r','l'):
  h=bpy.data.objects['Rose '+side+' articulated hand']
  for sk in list(h.data.shape_keys.key_blocks):
   if sk.name.startswith(('Wrist underneath sleeve','Contact compression')):h.shape_key_remove(sk)
 def transform(v,r0,r1,c0,c1):
  a=r1-r0;b=c1-c0;axis=a/np.linalg.norm(a);stretch=np.eye(3)+(np.linalg.norm(b)/np.linalg.norm(a)-1)*np.outer(axis,axis);R=np.array(Vector(a).rotation_difference(Vector(b)).to_matrix());return (v-r0)@(R@stretch).T+c0
 marks=[(1,(-7,7,-6)),(14,(-5,5,-4)),(30,(-2,1,-1)),(41,(0,0,0)),(55,(0,0,0)),(65,(-2,-4,5)),(83,(-5,-8,8)),(96,(-5,-8,8))];qs=[(k,Euler(tuple(math.radians(a) for a in ang),'XYZ').to_quaternion()@goal) for k,ang in marks]
 def rotation(k):
  i=next((i for i in range(1,len(qs)) if qs[i][0]>=k),len(qs)-1);a,qa=qs[i-1];b,qb=qs[i];u=(k-a)/(b-a);u=u*u*(3-2*u);return qa.slerp(qb,u)
 for k,(oldwr,oldel,q0) in enumerate(source,1):
  q=rotation(k);newwr=oldwr+np.array(q0.to_matrix())@pin-np.array(q.to_matrix())@pin;ray=newwr-s;length=np.linalg.norm(ray);ray/=length;pole=oldel-s;pole-=ray*(pole@ray);pole/=np.linalg.norm(pole);dist=min(length,L1+L2-.00005);x=(dist*dist+L1*L1-L2*L2)/(2*dist);newel=s+x*ray+pole*math.sqrt(max(0,L1*L1-x*x))
  for model,rest,wgt in arm:
   sk=model.data.shape_keys.key_blocks.get(f'Performance {k:03d}')
   if sk is None:continue
   dv=(transform(rest,s,e0,s,newel)-transform(rest,s,e0,s,oldel))*wgt[:,0,None]+(transform(rest,e0,w0,newel,newwr)-transform(rest,e0,w0,oldel,oldwr))*wgt[:,1,None];raw=np.empty(rest.size,'f4');sk.data.foreach_get('co',raw);sk.data.foreach_set('co',(raw.reshape(rest.shape)+dv).astype('f4').ravel())
  for node,a,b in [(up,s,newel),(el,newel,newwr)]:
   vec=Vector(b-a);node.location=a;node.rotation_mode='QUATERNION';node.rotation_quaternion=vec.to_track_quat('Z','Y');node.scale=(1,1,vec.length)
   for param in ('rotation_quaternion','location','scale'):node.keyframe_insert(param,frame=k)
  wr.location=newwr;wr.rotation_quaternion=q;wr.keyframe_insert('location',frame=k);wr.keyframe_insert('rotation_quaternion',frame=k)
 scene.frame_set(1)
 from refine_people import wrist_handoff
 wrist_handoff(scene)
if __name__=='__main__':
 apply_pose(bpy.context.scene);out=Path(sys.argv[sys.argv.index('--')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()),compress=True)
