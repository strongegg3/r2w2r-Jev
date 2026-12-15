"""Reusable Rose and Jack performances. All distances are metres, forward is -Y."""
import json,math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector,Matrix,Quaternion
from types import SimpleNamespace
P=Path(__file__).resolve().parent/'actors'
tau=math.tau

def empty(name,parent=None,location=(0,0,0)):
    o=bpy.data.objects.new(name,None);bpy.context.scene.collection.objects.link(o);o.parent=parent;o.location=location;return o

def fabric(name,color,rough=.62,metal=0.,texture=None,alpha=False,peach=False):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
    tr=m.node_tree;n=tr.nodes;l=tr.links;b=n.get('Principled BSDF')
    b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
    if texture:
        tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(P/texture),check_existing=True)
        if 'diffuse' in texture:
            tint=n.new('ShaderNodeMixRGB');tint.blend_type='MULTIPLY';tint.inputs[0].default_value=.65;tint.inputs[2].default_value=(*color,1);l.new(tex.outputs['Color'],tint.inputs[1]);l.new(tint.outputs[0],b.inputs['Base Color'])
        else:l.new(tex.outputs['Color'],b.inputs['Base Color'])
        if alpha:
            l.new(tex.outputs['Alpha'],b.inputs['Alpha'])
            m.surface_render_method='DITHERED'
    if peach:
        b.inputs['Subsurface Weight'].default_value=.11;b.inputs['Subsurface Scale'].default_value=.010
    if not texture and metal==0:
        b.inputs['Sheen Weight'].default_value=.09
        b.inputs['Specular IOR Level'].default_value=.19
        tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=280;tex.inputs['Detail'].default_value=2
        tc=n.new('ShaderNodeTexCoord');l.new(tc.outputs['Object'],tex.inputs['Vector'])
        cr=n.new('ShaderNodeValToRGB');cr.color_ramp.elements[0].position=.27;cr.color_ramp.elements[1].position=.75
        cr.color_ramp.elements[0].color=(*(np.array(color)*.65),1)
        cr.color_ramp.elements[1].color=(*(np.array(color)*1.20),1)
        l.new(tex.outputs[0],cr.inputs[0]);l.new(cr.outputs[0],b.inputs['Base Color'])
        scale=n.new('ShaderNodeBump');scale.inputs['Strength'].default_value=.22;scale.inputs['Distance'].default_value=.00075
        l.new(tex.outputs['Fac'],scale.inputs['Height']);l.new(scale.outputs[0],b.inputs['Normal'])
    return m

def mesh(name,v,faces,material,parent,uv=None,sub=0,smooth=True):
    me=bpy.data.meshes.new(name);me.from_pydata(np.asarray(v).tolist(),[],faces.tolist() if isinstance(faces,np.ndarray) else faces);me.update()
    o=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(o);o.parent=parent;o.data.materials.append(material)
    if smooth:me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    if uv is not None:
        lay=me.uv_layers.new(name='MakeHuman UV');lay.data.foreach_set('uv',np.asarray(uv,'f').ravel())
    if sub:
        mo=o.modifiers.new('Cut and sewn curvature','SUBSURF');mo.levels=sub;mo.render_levels=sub
    return o

def seam(name,points,mat,parent,r=.002,closed=False):
    cu=bpy.data.curves.new(name,'CURVE');cu.dimensions='3D';cu.resolution_u=8;cu.bevel_depth=r;cu.bevel_resolution=2
    sp=cu.splines.new('BEZIER');sp.bezier_points.add(len(points)-1)
    for bp,pt in zip(sp.bezier_points,points):
        bp.co=pt;bp.handle_left_type='AUTO';bp.handle_right_type='AUTO'
    sp.use_cyclic_u=closed
    o=bpy.data.objects.new(name,cu);bpy.context.scene.collection.objects.link(o);o.parent=parent;cu.materials.append(mat);return o

def orb(name,p,scale,mat,parent):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12)
    o=bpy.context.object;o.name=name;o.parent=parent;o.location=p;o.scale=scale;o.data.materials.append(mat)
    for f in o.data.polygons:f.use_smooth=True
    return o

def rings(name,levels,mat,parent,fold=.0,lo=0.,hi=tau,n=64,sub=1):
    vs=[];faces=[];closed=abs(hi-lo-tau)<1.e-5;count=n if closed else n+1
    for j,(z,w,d,y) in enumerate(levels):
        for i in range(count):
            a=lo+(hi-lo)*i/n
            k=1+fold*(.70*math.cos(16*a+.3*z)+.3*math.cos(27*a-4*z))
            vs.append((w*math.sin(a)*k, y-d*math.cos(a)*k,z))
        if j:
            for i in range(n):
                ii=(i+1)%count;u=(j-1)*count
                faces.append((u+i,u+ii,u+ii+count,u+i+count))
    return mesh(name,vs,faces,mat,parent,sub=sub)

def walking_boots(parent):
    leather=fabric('Polished brown boot leather',(.033,.020,.014),.35)
    for side in (-1,1):
        for name,center,radii in [('Leather sole',(-.085,.012),(.061,.158,.0135)),('Boot vamp',(-.095,.042),(.058,.146,.037)),('Laced boot upper',(-.026,.082),(.051,.078,.064))]:
            orb(name,(side*.201,center[0],center[1]),radii,leather,parent)

def make_actor(who,location=(0,0,0),yaw=0):
    if who not in ('Rose','Jack'):raise ValueError(who)
    female=who=='Rose';root=empty(who,location=location);root.rotation_euler.z=yaw
    torso=empty(who+' torso',root);data=np.load(P/(who+'.npz'))
    j={k:np.array(v) for k,v in json.loads((P/(who+'-joints.json')).read_text()).items()}
    head=empty(who+' neck rotation',torso,j['neck'])
    skin=fabric(who+' | skin',(1,.85,.75),.46,texture=who+'-skin.jpg',peach=True)
    hairname='ponytail01' if female else 'short02'
    m=SimpleNamespace(skin=skin,hair=fabric(who+' | individually painted hair cards',(.58,.17,.058) if female else (.65,.41,.19),.55,texture=hairname+'_diffuse.png',alpha=True),
        eye=fabric(who+' | iris and wet sclera',(1,1,1),.16,texture='bluegreen_eye.png'),
        brow=fabric(who+' | eyebrows',(1,1,1),.52,texture='eyebrow001.png',alpha=True),
        lash=fabric(who+' | lashes',(1,1,1),.54,texture='eyelashes01.png',alpha=True),
        coat=fabric(who+' | deep wool',(.027,.052,.089) if female else (.075,.049,.034)),
        lapel=fabric(who+' | silk facing',(.046,.090,.118) if female else (.099,.080,.048),.34),
        ivory=fabric('Warm ivory laced silk',(.84,.69,.45),.42),shirt=fabric('Unbleached shirt',(.72,.64,.48),.62),
        lace=fabric('Embroidered silk thread',(.96,.83,.56),.45),trim=fabric('Bound edge',(.13,.17,.18) if female else (.14,.103,.068)),
        gold=fabric('Antique warm metal',(.52,.33,.11),.26,.75))
    expressions={}
    for part,mat in [('face',skin),('brow',m.brow),('lash',m.lash),('hair',m.hair)]:
        pos=data[part+'_v']-j['neck']
        if part=='face':
            narrow=1.-.22*np.clip((.027-pos[:,2])/.070,0,1)
            pos[:,0]*=narrow;pos[:,1]=-.017+(pos[:,1]+.017)*narrow
        ob=mesh(who+' '+part,pos,data[part+'_f'],mat,head,data[part+'_uv'],sub=1 if part=='face' else 0)
        if part=='face':
            ob.shape_key_add(name='Rest')
            for keyname in ('smile','blink'):
                sk=ob.shape_key_add(name=keyname);sk.data.foreach_set('co',(pos+data['face_'+keyname]).astype('f4').ravel());expressions[keyname]=sk
        if part=='lash':
            ob.shape_key_add(name='Rest');sk=ob.shape_key_add(name='blink')
            vals=pos.copy()
            for side,sig in [('l',1),('r',-1)]:
                eye=j[side+'-eye']-j['neck'];sel=pos[:,0]*sig>0;rel=pos[sel]-eye
                ang=np.where(rel[:,2]>-.002,.40,-.14)
                vals[sel,2]=eye[2]+rel[:,1]*np.sin(ang)+rel[:,2]*np.cos(ang)
                vals[sel,1]=eye[1]+rel[:,1]*np.cos(ang)-rel[:,2]*np.sin(ang)
            sk.data.foreach_set('co',vals.astype('f4').ravel());expressions['lash']=sk
    sclera=fabric('Ivory sclera',(.71,.66,.57),.22)
    iris=fabric('Blue green iris' if female else 'Grey blue iris',(.020,.060,.050) if female else (.032,.069,.075),.27)
    limbus=fabric('Iris limbus',(.028,.047,.044),.25);pupil=fabric('Pupil',(.0025,.003,.003),.19)
    catch=fabric('Eye wet highlight',(.92,.81,.60),.2)
    for side in ('l','r'):
        eye=j[side+'-eye']-j['neck']+np.array((0,.0013,0))
        orb('Wet globe',eye,(.0157,.0171,.0153),sclera,head)
        base=eye+np.array((-.0014,-.0164,-.0005 if female else -.0022))
        orb('Limbal ring',base,(.0064,.00125,.0064),limbus,head)
        orb('Iris',base+[0,-.0006,0],(.00575,.00105,.00575),iris,head)
        orb('Pupil',base+[0,-.0015,0],(.0023,.00053,.0023),pupil,head)
        orb('Sun glint',base+[-.002,-.0021,.002],(.00085,.0004,.00091),catch,head)
    wisps=[]
    if female:
        # Small loose auburn curls move with the breeze at the nape.
        fiber=fabric('Auburn flyaway',(.113,.034,.012),.44)
        rng=np.random.default_rng(344)
        for i in range(9):
            sign=(-1)**i;start=np.array((sign*(.052+.025*rng.random()),.000+.032*rng.random(),.185+.025*rng.random()))
            a=rng.random()*tau
            pts=[start+np.array([sign*.005*math.sin(a+t*7),.027*t+.009*math.sin(a+t*10),-.067*t+.004*math.cos(a+8*t)]) for t in np.linspace(0,1,7)]
            wisps.append(seam('Escaped copper curl',pts,fiber,head,.00045+.00022*rng.random()))
        for s in (-1,1):
            orb('Seed pearl at ear',(s*.071,-.025,.093),(.0038,.0038,.0048),m.lace,head)
    drapes={}
    suitname='female_elegantsuit01' if female else 'male_elegantsuit01'
    wardrobe=fabric(who+' | period suit cut',(.36,.42,.54) if female else (.62,.49,.36),.81,texture=suitname+'_diffuse.png')
    tr=wardrobe.node_tree;n=tr.nodes;l=tr.links;bs=n.get('Principled BSDF');bs.inputs['Specular IOR Level'].default_value=.16;bs.inputs['Sheen Weight'].default_value=.08
    tex=next(o for o in n if o.type=='TEX_IMAGE')
    if female:
        # Repurpose the striped Edwardian shirt cut in navy with a soft ivory plastron.
        gray=n.new('ShaderNodeRGBToBW');l.new(tex.outputs[0],gray.inputs[0])
        grain=n.new('ShaderNodeTexNoise');grain.inputs['Scale'].default_value=700;grain.inputs['Detail'].default_value=2
        tc=n.new('ShaderNodeTexCoord');l.new(tc.outputs['Object'],grain.inputs['Vector'])
        shade=n.new('ShaderNodeValToRGB');shade.color_ramp.elements[0].color=(.013,.023,.042,1);shade.color_ramp.elements[1].color=(.032,.050,.085,1)
        l.new(grain.outputs[0],shade.inputs[0]);iv=n.new('ShaderNodeValToRGB');iv.color_ramp.elements[0].color=(.53,.43,.29,1);iv.color_ramp.elements[1].color=(.79,.68,.49,1)
        l.new(grain.outputs[0],iv.inputs[0]);attr=n.new('ShaderNodeAttribute');attr.attribute_name='Bodice panel'
        blend=n.new('ShaderNodeMixRGB');l.new(attr.outputs['Fac'],blend.inputs[0]);l.new(shade.outputs[0],blend.inputs[1]);l.new(iv.outputs[0],blend.inputs[2]);l.new(blend.outputs[0],bs.inputs['Base Color'])
    else:
        lift=n.new('ShaderNodeMixRGB');lift.blend_type='ADD';lift.inputs[0].default_value=.80;lift.inputs[2].default_value=(.019,.014,.008,1);l.new(tex.outputs[0],lift.inputs[1]);l.new(lift.outputs[0],bs.inputs['Base Color'])
    for name,material in [('suit',wardrobe),('neckline',skin)]:
        v=data[name+'_v'];faces=data[name+'_f'];uv=data[name+'_uv']
        if female and name=='suit':
            # Replace the costume's separate modern pencil skirt with the walking skirt.
            neighbours=[set() for _ in v]
            for a,b,c in faces:
                neighbours[a].update((b,c));neighbours[b].update((a,c));neighbours[c].update((a,b))
            remaining=[int(v[:,2].argmin())];skirt=set(remaining)
            while remaining:
                new=neighbours[remaining.pop()]-skirt;skirt.update(new);remaining.extend(new)
            keep=~np.isin(faces[:,0],list(skirt));faces=faces[keep];uv=uv[keep]
        o=mesh(who+' '+name,v,faces,material,torso,uv,sub=1)
        o.shape_key_add(name='Clothier fit');o.data.shape_keys.use_relative=False
        drapes[name]=(o,v.copy(),data[name+'_weights'].copy())
        if female and name=='suit':
            band=np.clip(1-(np.abs(v[:,0])-.023)/.017,0,1)*np.clip((-.035-v[:,1])/.036,0,1)*np.clip((v[:,2]-.92)/.07,0,1)
            for side in ('r','l'):
                wrist=j[side+'-hand'];el=j[side+'-elbow'];axis=(wrist-el)/np.linalg.norm(wrist-el)
                along=(v-wrist)@axis;dist=np.linalg.norm(v-wrist,axis=1)
                cuff=np.clip((along+.044)/.004,0,1)*np.clip((.120-dist)/.018,0,1);band=np.maximum(band,cuff)
            attr=o.data.attributes.new('Bodice panel','FLOAT','POINT');attr.data.foreach_set('value',band.astype('f4'))
        if not female and name=='suit':
            # The published UV map includes white collar and tie on the same
            # island. Apply a gentle chroma reduction to the whole fabric.
            hue=n.new('ShaderNodeHueSaturation');hue.inputs['Saturation'].default_value=.46
            l.new(tex.outputs['Color'],hue.inputs['Color']);l.new(hue.outputs[0],lift.inputs[1])
    if female:
        n=j['neck'][2]
        rings('High oval lace neckline',[(n-.026,.073,.070,-.017),(n-.021,.071,.069,-.017),(n-.010,.068,.067,-.018),(n-.004,.066,.066,-.019)],m.ivory,torso,n=72,fold=.005)
        for h,w,d,y in [(-.005,.067,.066,-.019),(-.021,.072,.069,-.017)]:
            rings('Collar point-lace edging',[(n+h-.0011,w,d,y),(n+h+.0011,w,d,y)],m.lace,torso,n=68,sub=0)
        orb('Small pearl collar clasp',(0,-.087,n-.018),(.0038,.0028,.0038),m.lace,torso)
        for side in (-1,1):
            orb('Low leather walking shoe',(side*.084,-.044,.035),(.045,.113,.035),m.coat,torso)
        rings('Wool walking skirt',[(.047,.237,.198,.02),(.16,.24,.19,.02),(.65,.20,.15,.02),(.82,.168,.139,.01),(.90,.158,.137,0),(.98,.143,.119,0)],m.coat,torso,fold=.018)
    else:
        walking_boots(torso)
    limbs={}
    for side,sign in (('r',-1),('l',1)):
        nodes=[]
        for seg in range(2):
            node=empty(who+' '+side+(' upper sleeve' if seg==0 else ' forearm sleeve'),torso);nodes.append(node)
        hand_node=empty(who+' '+side+' wrist',torso)
        ph=data[side+'hand_v']-j[side+'-hand'];hand=mesh(who+' '+side+' articulated hand',ph,data[side+'hand_f'],skin,hand_node,data[side+'hand_uv'],sub=1)
        # The pinch shape moves the index and thumb pads towards each other; neighboring fingers remain relaxed.
        tips=np.array([j[f'{side}-finger-{f}-4']-j[side+'-hand'] for f in range(1,6)])
        bases=np.array([j[f'{side}-finger-{f}-1']-j[side+'-hand'] for f in range(1,6)])
        mid=.50*(tips[0]+tips[1]);shift=np.zeros_like(ph)
        # Assign vertices to their nearest finger segment, respecting taper into the palm.
        directions=tips-bases;l2=np.sum(directions**2,1)
        u=np.clip(np.sum((ph[:,None]-bases)*directions,2)/l2,0,1)
        near=np.linalg.norm(ph[:,None]-(bases+u[:,:,None]*directions),axis=2)
        weights=np.exp(-(near/.013)**2);weights/=np.maximum(.00001,weights.sum(1,keepdims=True))
        for i in range(2):
            bend=(u[:,i]**1.6)*weights[:,i]
            shift+=bend[:,None]*(mid-tips[i])*.94
        hand.shape_key_add(name='Rest');key=hand.shape_key_add(name='Thumb-index opposition')
        key.data.foreach_set('co',(ph+shift).astype('f4').ravel())
        limbs[side]=(nodes,hand_node,key,tips,mid)
    return SimpleNamespace(name=who,root=root,torso=torso,head=head,j=j,limbs=limbs,wisps=wisps,expression=expressions,drapes=drapes,arm_changes={})

def key(o,channel,f):o.keyframe_insert(data_path=channel,frame=f,group=o.name)
def orient(z,back):
    z=Vector(z).normalized();y=Vector(back)-z*Vector(back).dot(z)
    if y.length<1e-5:y=Vector((0,1,0))-z*z.y
    y.normalize();x=y.cross(z)
    return Matrix((x,y,z)).transposed()
def arm(a,side,elbow,wrist,hand_dir,hand_back,frame,closure=0):
    j=a.j;shoulder=j[side+'-shoulder'];segs,node,shape,tips,mid=a.limbs[side]
    rest_elbow=j[side+'-elbow'];rest_wrist=j[side+'-hand']
    def rotate(old,new):
        axis=old/np.linalg.norm(old);stretch=np.eye(3)+(np.linalg.norm(new)/np.linalg.norm(old)-1)*np.outer(axis,axis)
        return np.array(Vector(old).rotation_difference(Vector(new)).to_matrix())@stretch
    a.arm_changes[side]=[(rotate(rest_elbow-shoulder,elbow-shoulder),shoulder,shoulder),(rotate(rest_wrist-rest_elbow,wrist-elbow),rest_elbow,elbow)]
    if side=='l' and 'r' in a.arm_changes:
        for gar,(cloth,points,weights) in a.drapes.items():
            delta=np.zeros_like(points)
            for ii,(rotation,rest,placed) in enumerate(a.arm_changes['r']+a.arm_changes['l']):
                transformed=(points-rest)@rotation.T+placed
                delta+=(transformed-points)*weights[:,ii,None]
            shape_name='Performance %03d'%frame
            keyblock=cloth.data.shape_keys.key_blocks.get(shape_name) or cloth.shape_key_add(name=shape_name)
            keyblock.data.foreach_set('co',(points+delta).astype('f4').ravel())
            cloth.data.shape_keys.eval_time=keyblock.frame;cloth.data.shape_keys.keyframe_insert(data_path='eval_time',frame=frame)
    for o,start,end in zip(segs,[shoulder,elbow],[elbow,wrist]):
        d=Vector(end)-Vector(start);o.location=start;o.rotation_mode='QUATERNION';o.rotation_quaternion=d.to_track_quat('Z','Y');o.scale=(1,1,d.length)
        for ch in ('location','rotation_quaternion','scale'):key(o,ch,frame)
    source=orient(tips[2],np.cross(tips[2],tips[1]-tips[4])*(-1 if side=='r' else 1))
    R=orient(hand_dir,hand_back)@source.transposed();node.location=wrist;node.rotation_mode='QUATERNION';node.rotation_quaternion=R.to_quaternion()
    for ch in ('location','rotation_quaternion'):key(node,ch,frame)
    shape.value=closure;shape.keyframe_insert(data_path='value',frame=frame)
    return np.array(wrist)+np.asarray(R)@mid

def pose_frame(a,frame,head_turn=0,head_tilt=0):
    phase=frame/24;rock=math.sin(phase*1.38)
    a.head.rotation_euler=(head_tilt+math.radians(.9*rock),math.radians(.6*math.sin(phase*.85)),head_turn)
    key(a.head,'rotation_euler',frame)
    for i,wing in enumerate(a.wisps):
        wing.rotation_euler=(.012*math.sin(phase*4.3+i),.014*math.cos(phase*3.2+.7*i),.008*math.sin(phase*2.7+i));key(wing,'rotation_euler',frame)

def bow(a,frame,phase,companion=None,palm_drop=None):
    phase=np.clip(phase,0,1);q=phase*phase*(3-2*phase);female=a.name=='Rose'
    pose_frame(a,frame,head_turn=(-.17-.10*q if female else -.24+.09*q),head_tilt=-.012-.075*q if female else .22)
    blink=(1-smooth_value((phase-.18)/.56))*.85 if female else .1
    for name,value in [('blink',blink),('lash',blink),('smile',(.18+.6*q) if female else (.43+.24*q))]:
        sk=a.expression[name];sk.value=value;sk.keyframe_insert(data_path='value',frame=frame)
    for side,sign in (('r',-1),('l',1)):
        s=a.j[side+'-shoulder']
        if companion is not None:
            rf,r0,fore=companion.arm_changes[side][1]
            fore_dir=rf@(companion.j[side+'-hand']-r0);fore_dir/=np.linalg.norm(fore_dir)
            drop=0. if palm_drop is None else palm_drop[side]
            support=fore+fore_dir*(.085+.015*q)+np.array([0,-.001,-.030-drop])
            target=np.array(a.root.matrix_world.inverted()@(companion.root.matrix_world@Vector(support)))
            hand_dir=(sign*.97,-.16,.17);back=(0,0,-1);tips=a.limbs[side][3]
            source=orient(tips[2],np.cross(tips[2],tips[1]-tips[4])*(-1 if side=='r' else 1))
            # Palm-up support. The back of the hand points down toward the bow planks.
            R=np.asarray(orient(hand_dir,back)@source.transposed())
            wrist=target-R@(.56*tips[2]);ray=wrist-s;dist=np.linalg.norm(ray);ray/=dist
            pole=np.array((sign*.08,.20,-1.));pole-=ray*(ray@pole);pole/=np.linalg.norm(pole)
            upper=np.linalg.norm(a.j[side+'-elbow']-s);lower=np.linalg.norm(a.j[side+'-hand']-a.j[side+'-elbow'])
            dd=min(dist,upper+lower-.0001);along=(dd*dd+upper*upper-lower*lower)/(2*dd)
            elbow=s+along*ray+pole*np.sqrt(max(0,upper*upper-along*along))
            arm(a,side,elbow,wrist,hand_dir,back,frame,.24)
            continue
        dz=(-.071 if female else -.079)+.048*q
        elbow=s+np.array([sign*(.253 if female else .148),-(.048 if female else .145),dz if female else -.095])
        wrist=elbow+np.array([sign*(.224 if female else .119),(-.035 if female else -.171),(-.033+.055*q) if female else -.068+.040*q])
        arm(a,side,elbow,wrist,(sign*.82,-.55,-.02+.14*q) if female else (sign*.64,-.71,-.08),(0,-.18,1),frame,.08 if female else .26)
def smooth_value(t):
    t=np.clip(t,0.,1.);return t*t*(3-2*t)

def handoff_rest(joints):
    shoulder=joints['l-shoulder']
    upper=np.array([.105,.055,-.195]);lower=np.array([.094,-.008,-.194])
    upper*=np.linalg.norm(joints['l-elbow']-shoulder)/np.linalg.norm(upper)
    lower*=np.linalg.norm(joints['l-hand']-joints['l-elbow'])/np.linalg.norm(lower)
    return shoulder+upper,shoulder+upper+lower

def handoff(a,frame,world_pin,openness=0,head_turn=0,tip_down=False):
    """Pose the right thumb–index contact at a world point, then release using openness 0..1."""
    bpy.context.view_layer.update()
    pin=np.array(a.root.matrix_world.inverted()@Vector(world_pin))
    pose_frame(a,frame,head_turn=head_turn,head_tilt=.075)
    j=a.j;s=j['r-shoulder'];rest=a.limbs['r'];tips=rest[3];mid=rest[4]
    d=pin-s;d/=np.linalg.norm(d)
    direction=(.56*d[0],.56*d[1],-.65) if tip_down else (.80*d[0],.80*d[1],.33+.28*d[2])
    src=orient(tips[2],-np.cross(tips[2],tips[1]-tips[4]))
    rr=orient(direction,(0,0,1))@src.transposed()
    wrist=pin-np.asarray(rr)@mid;v=wrist-s;dis=np.linalg.norm(v);axis=v/dis
    pole=np.array([-.32,.18,-1.]);pole-=axis*(axis@pole);pole/=np.linalg.norm(pole)
    up=np.linalg.norm(j['r-elbow']-s);fore=np.linalg.norm(j['r-hand']-j['r-elbow'])
    reach=float(np.clip(dis,.01,up+fore-.0001));along=(up*up-fore*fore+reach*reach)/(2*reach)
    elbow=s+axis*along+pole*math.sqrt(max(.000001,up*up-along*along))
    actual=arm(a,'r',elbow,wrist,direction,(0,0,1),frame,1-float(np.clip(openness,0,1)))
    el,wr=handoff_rest(j)
    arm(a,'l',el,wr,(0,-.35,-.85),(1,0,0),frame,.22)
    return a.root.matrix_world@Vector(actual)
