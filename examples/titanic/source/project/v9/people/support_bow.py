"""Turn Jack's physical palms toward the sleeves and solve bilateral support each frame."""
from pathlib import Path
import bpy,numpy as np,json,sys,math
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));import tailor
sc=bpy.context.scene;assets=P.parents[1]/'v7/actors';j={k:np.array(v) for k,v in json.loads((assets/'Jack-joints.json').read_text()).items()};data=np.load(assets/'Jack.npz');torso=bpy.data.objects['Jack torso'];R=bpy.data.objects['Rose suit'];flags={};sample=[]

def support(suit,hand):
 g=bpy.context.evaluated_depsgraph_get();body=suit.evaluated_get(g);mm=body.to_mesh();mat=body.matrix_world
 try:tr=BVHTree.FromPolygons([mat@v.co for v in mm.vertices],[p.vertices[:] for p in mm.polygons])
 finally:body.to_mesh_clear()
 h=hand.evaluated_get(g);hm=h.to_mesh();up=Vector((0,0,1));ds=[]
 try:
  for v in hm.vertices:
   p=h.matrix_world@v.co;l,_,idx,_=tr.ray_cast(p-.21*up,up,.40)
   if idx is not None:ds.append(p.z-l.z)
 finally:h.to_mesh_clear()
 if not ds:raise ValueError('Cannot locate sleeve over support hand')
 return max(ds)+.00032

def xf(v,r0,r1,a,b):
 v1=r1-r0;v2=b-a;axis=v1/np.linalg.norm(v1);stretch=np.eye(3)+(np.linalg.norm(v2)/np.linalg.norm(v1)-1)*np.outer(axis,axis);rot=np.array(Vector(v1).rotation_difference(Vector(v2)).to_matrix());return (v-r0)@(rot@stretch).T+a

def reskin(side):
 skin=bpy.data.objects[f'Jack {side} articulated hand'];w=skin.parent;e=bpy.data.objects[f'Jack {side} forearm sleeve'];original=j[side+'-hand']-j[side+'-elbow'];axis=original/np.linalg.norm(original);finger=j[side+'-finger-3-3']-j[side+'-hand'];finger/=np.linalg.norm(finger);rest=np.array([v.co[:] for v in skin.data.shape_keys.reference_key.data]);depth=rest@finger;s=np.clip((.027-depth)/.052,0,1);s=s*s*(3-2*s);r=np.clip((-.010-depth)/.022,0,1);r=r*r*(3-2*r);trim=rest-(rest-(rest@axis)[:,None]*axis)*(.32*r[:,None]);frames=list(range(1,85,3))+[84];
 for i,k in enumerate(frames):
  sc.frame_set(k);fore=w.location-e.location;rot=np.array(Vector(original).rotation_difference(fore).to_matrix());S=np.eye(3)+(fore.length/np.linalg.norm(original)-1)*np.outer(axis,axis);v=trim@(rot@S).T@np.array(w.rotation_quaternion.to_matrix());sk=skin.shape_key_add(name=f'Cradled wrist {k:03d}',from_mix=False);sk.data.foreach_set('co',(rest+s[:,None]*(v-rest)).astype('f4').ravel())
  for t,val in [(frames[max(0,i-1)],0),(frames[min(len(frames)-1,i+1)],0),(k,1)]:sk.value=val;sk.keyframe_insert('value',frame=t)
 for fc in skin.data.shape_keys.animation_data.action.fcurves:
  if 'Cradled wrist' in fc.data_path:
   for p in fc.keyframe_points:p.interpolation='LINEAR'

parts={s:(bpy.data.objects[f'Jack {s} wrist'],bpy.data.objects[f'Jack {s} forearm sleeve'],bpy.data.objects[f'Jack {s} upper sleeve'],bpy.data.objects[f'Jack {s} articulated hand']) for s in ('r','l')};ward=[(bpy.data.objects['Jack '+n],data[n+'_v'],data[n+'_weights']) for n in ('suit','neckline')];
for w,e,u,h in parts.values():
 for sk in list(h.data.shape_keys.key_blocks):
  if sk.name.startswith('Wrist bend'):h.shape_key_remove(sk)
for ob,_,_ in ward:
 flags[ob.name]=ob.modifiers[0].show_viewport;ob.modifiers[0].show_viewport=False
for k in range(1,85):
 sc.frame_set(k);g=bpy.context.evaluated_depsgraph_get();sample.append(([(np.array(w.location),np.array(e.location),w.rotation_quaternion.copy()) for w,e,u,h in parts.values()],[tailor.raw(ob,g).copy() for ob,_,_ in ward]))
records=[]
for k,(arms,oldcloth) in enumerate(sample,1):
 sc.frame_set(k);changes=[];row={};
 for s,(wo,eo,q0) in zip(('r','l'),arms):
  w,e,u,h=parts[s];rf=j[s+'-hand'];el=j[s+'-elbow'];sh=j[s+'-shoulder'];tips=np.array([j[f'{s}-finger-{n}-4']-rf for n in range(1,6)]);long=Vector(tips[2]).normalized();dorsal=long.cross(Vector(tips[1]-tips[4])).normalized()*(1 if s=='r' else -1);palm=q0@(-dorsal);ld=q0@long;aim=Vector((0.,-.14,.99));aim=(aim-ld*ld.dot(aim)).normalized();palm=(palm-ld*ld.dot(palm)).normalized();rot=math.atan2(ld.dot(palm.cross(aim)),palm.dot(aim));q=Quaternion(ld,rot)@q0;pivot=.56*tips[2];wr=wo+np.array(q0.to_matrix())@pivot-np.array(q.to_matrix())@pivot;w.location=wr;w.rotation_quaternion=q;bpy.context.view_layer.update();drop=support(R,h);wr-=np.array(torso.matrix_world.inverted().to_3x3()@Vector((0,0,drop)));w.location=wr
  ray=wr-sh;length=np.linalg.norm(ray);ray/=length;pole=eo-sh;pole-=ray*(pole@ray);pole/=np.linalg.norm(pole);L1=np.linalg.norm(el-sh);L2=np.linalg.norm(rf-el);d=min(length,L1+L2-.0001);x=(d*d+L1*L1-L2*L2)/(2*d);ee=sh+x*ray+pole*np.sqrt(max(0,L1*L1-x*x))
  for node,a,b in [(u,sh,ee),(e,ee,wr)]:
   v=Vector(b-a);node.location=a;node.rotation_mode='QUATERNION';node.rotation_quaternion=v.to_track_quat('Z','Y');node.scale=(1,1,v.length)
   for prop in ('rotation_quaternion','location','scale'):node.keyframe_insert(prop,frame=k)
  for prop in ('rotation_quaternion','location'):w.keyframe_insert(prop,frame=k)
  changes.append((sh,el,rf,eo,wo,ee,wr));row[s]=[float(drop),float((q@(-dorsal)).z)]
 for (model,rest,wgt),begin in zip(ward,oldcloth):
  delta=np.zeros_like(rest)
  for i,(s,e,w,eo,wo,en,wn) in enumerate(changes):delta+=(xf(rest,s,e,s,en)-xf(rest,s,e,s,eo))*wgt[:,2*i,None]+(xf(rest,e,w,en,wn)-xf(rest,e,w,eo,wo))*wgt[:,2*i+1,None]
  sk=model.shape_key_add(name=f'Palm-up support {k:03d}',from_mix=False);sk.data.foreach_set('co',(begin+delta).astype('f4').ravel());model.data.shape_keys.eval_time=sk.frame;model.data.shape_keys.keyframe_insert('eval_time',frame=k)
 records.append(row)
for ob,_,_ in ward:ob.modifiers[0].show_viewport=flags[ob.name]
for side in ('r','l'):reskin(side)
sc.frame_set(1);out=Path(sys.argv[sys.argv.index('--')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()),compress=True);out.with_suffix('.support.json').write_text(json.dumps(records))
