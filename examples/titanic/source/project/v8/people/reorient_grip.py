"""Reorient Rose's hand about its existing chain pinch and solve her elbow and sleeves."""
import json,math
from pathlib import Path
import numpy as np,bpy
from mathutils import Euler,Vector,Quaternion

def flex_free_fingers(scene,joints,gain):
    hand=bpy.data.objects['Rose r articulated hand'];rest=np.array([v.co[:] for v in hand.data.shape_keys.reference_key.data]);wrist=joints['r-hand']
    points=np.array([[joints[f'r-finger-{i}-{j}']-wrist for j in (1,2,3,4)] for i in range(1,6)])
    palm=np.cross(points[2,-1],points[1,-1]-points[4,-1]);palm/=np.linalg.norm(palm)
    dist=np.full((len(rest),5),np.inf)
    for i,bones in enumerate(points):
        for a,b in zip(bones[:-1],bones[1:]):
            direction=b-a;t=np.clip(((rest-a)@direction)/(direction@direction),0,1);dist[:,i]=np.minimum(dist[:,i],np.linalg.norm(rest-(a+t[:,None]*direction),axis=1))
    weights=np.exp(-((dist/.009)**2));weights/=np.maximum(weights.sum(1)[:,None],1.e-7)
    result=rest.copy()
    for i,angles in [(2,(18,26,13)),(3,(24,32,18)),(4,(28,39,22))]:
        p=points[i].copy();v=rest.copy();base=points[i,0];axis0=points[i,-1]-base;axis0/=np.linalg.norm(axis0);depth=(rest-base)@axis0
        for k,angle in enumerate(angles):
            ray=p[k+1]-p[k];ray/=np.linalg.norm(ray);axis=np.cross(ray,palm);axis/=np.linalg.norm(axis)
            rot=np.array(Quaternion(Vector(axis),math.radians(angle)).to_matrix());weight=np.clip((depth-(points[i,k]-base)@axis0+.005)/.01,0,1);weight=weight**2*(3-2*weight)
            v+=weight[:,None]*((v-p[k])@rot.T+p[k]-v)
            p[k+1:]=(p[k+1:]-p[k])@rot.T+p[k]
        result+=weights[:,i,None]*(v-rest)
    key=hand.shape_key_add(name='Relaxed middle, ring and little fingers',from_mix=False);key.data.foreach_set('co',result.astype('f4').ravel())
    for frame,w in ((1,.89),(42,.96),(54,.96),(64,.54),(76,.46),(96,.46)):
        key.value=w*gain;key.keyframe_insert('value',frame=frame)


def solve(scene,assets,config):
    joints={k:np.array(v) for k,v in json.loads((assets/'Rose-joints.json').read_text()).items()};data=np.load(assets/'Rose.npz');angles=np.radians(json.loads(config.read_text())['angles_xyz_degrees']);pin=.5*(joints['r-finger-1-4']+joints['r-finger-2-4'])-joints['r-hand']
    final_fit=json.loads(config.with_name('grip-static.json').read_text());additional=np.radians(final_fit['angles_xyz_degrees'])
    wrist=bpy.data.objects['Rose r wrist'];seg=bpy.data.objects['Rose r upper sleeve'];fore=bpy.data.objects['Rose r forearm sleeve'];shoulder=joints['r-shoulder'];oldel=joints['r-elbow'];oldwr=joints['r-hand'];upper=np.linalg.norm(oldel-shoulder);lower=np.linalg.norm(oldwr-oldel)
    cloth=[(bpy.data.objects['Rose '+n],data[n+'_v'],data[n+'_weights']) for n in ('suit','neckline')];samples=[]
    for k in range(1,scene.frame_end+1):
        scene.frame_set(k)
        robot=bpy.data.objects['right_hand_C_MC_mesh'];corners=[robot.matrix_world@Vector(p) for p in robot.bound_box];center=sum(corners,Vector())/len(corners)
        samples.append((np.asarray(wrist.location).copy(),np.asarray(fore.location).copy(),wrist.rotation_quaternion.copy(),np.array(wrist.parent.matrix_world.inverted()@center)))
    def transformed(point,root,endpoint,newroot,newend):
        bone=endpoint-root;target=newend-newroot;axis=bone/np.linalg.norm(bone);scale=np.eye(3)+(np.linalg.norm(target)/np.linalg.norm(bone)-1)*np.outer(axis,axis);rotation=np.array(Vector(bone).rotation_difference(Vector(target)).to_matrix());return (point-root)@(rotation@scale).T+newroot
    residual=[]
    for k,(prev_wr,prev_el,q0,palm_center) in enumerate(samples,1):
        f=k-1;t=np.clip((76-f)/15.,0,1);t=t*t*(3-2*t);q1=q0@Euler(angles*t,'XYZ').to_quaternion()@Euler(additional*t,'XYZ').to_quaternion();oldR=np.array(q0.to_matrix());newR=np.array(q1.to_matrix());pin_at=prev_wr+oldR@pin;new_wr=pin_at-newR@pin
        # After transfer the donor clears the receiving palm before retracting.
        smooth=lambda x: min(1.,max(0.,x))**2*(3-2*min(1.,max(0.,x)))
        withdrawal=smooth((f-53)/5.)*(1-smooth((f-66)/9.));away=pin_at-palm_center;away/=max(np.linalg.norm(away),1.e-9)
        new_wr+=withdrawal*(away*.065+np.array([0.,0.,.032]))
        ray=new_wr-shoulder;length=np.linalg.norm(ray);ray/=length;proj=prev_el-shoulder;proj-=ray*(proj@ray);proj/=max(np.linalg.norm(proj),1.e-9)
        d=min(length,upper+lower-.0001);x=(d*d+upper*upper-lower*lower)/(2*d);new_el=shoulder+ray*x+proj*np.sqrt(max(0,upper*upper-x*x))
        for model,rest,wgt in cloth:
            keys=model.data.shape_keys.key_blocks;shape=keys.get(f'Performance {k:03d}');
            if shape is None:continue
            delta=(transformed(rest,shoulder,oldel,shoulder,new_el)-transformed(rest,shoulder,oldel,shoulder,prev_el))*wgt[:,0,None];delta+=(transformed(rest,oldel,oldwr,new_el,new_wr)-transformed(rest,oldel,oldwr,prev_el,prev_wr))*wgt[:,1,None]
            values=np.empty(rest.size,'f4');shape.data.foreach_get('co',values);shape.data.foreach_set('co',(values.reshape(rest.shape)+delta).astype('f4').ravel())
        for node,root,end in [(seg,shoulder,new_el),(fore,new_el,new_wr)]:
            node.location=root;d=Vector(end-root);node.rotation_mode='QUATERNION';node.rotation_quaternion=d.to_track_quat('Z','Y');node.scale=(1,1,d.length)
            for param in ['rotation_quaternion','location','scale']:node.keyframe_insert(param,frame=k)
        wrist.location=new_wr;wrist.rotation_quaternion=q1;wrist.keyframe_insert('location',frame=k);wrist.keyframe_insert('rotation_quaternion',frame=k)
        if f<=53:residual.append(np.linalg.norm(new_wr+newR@pin-pin_at))
    flex_free_fingers(scene,joints,final_fit['finger_gain'])
    scene['donor_pinch_reorientation_error_m']=max(residual);scene.frame_set(1)
