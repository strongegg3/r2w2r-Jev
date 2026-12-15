"""Generate swept 1912 grooms on the two fitted cranial meshes."""
import math
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

TAU=2*math.pi

def material(name,col,rough=.46,anisotropy=.32):
    m=bpy.data.materials.new(name);m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1)
    b.inputs['Roughness'].default_value=rough
    aniso=b.inputs.get('Anisotropic IOR Level') or b.inputs.get('Anisotropic')
    if aniso:aniso.default_value=anisotropy
    b.inputs['Specular IOR Level'].default_value=.32
    return m

def fibre_object(name,parent,materials,radius):
    c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.resolution_u=1;c.bevel_depth=radius;c.bevel_resolution=0
    obj=bpy.data.objects.new(name,c);bpy.context.scene.collection.objects.link(obj);obj.parent=parent
    for m in materials:c.materials.append(m)
    return c

def strand(curve,points,rad,mat):
    s=curve.splines.new('POLY');s.points.add(len(points)-1)
    s.points.foreach_set('co',np.column_stack((points,np.ones(len(points)))).astype('f4').ravel());s.points.foreach_set('radius',np.asarray(rad,'f4'))
    s.material_index=mat

def mesh(name,parent,vertices,faces,mat):
    d=bpy.data.meshes.new(name);d.from_pydata(vertices,[],faces);d.update();d.materials.append(mat)
    o=bpy.data.objects.new(name,d);bpy.context.scene.collection.objects.link(o);o.parent=parent
    d.polygons.foreach_set('use_smooth',[True]*len(d.polygons));return o

def groom(name):
    female=name=='Rose';rng=np.random.default_rng(518 if female else 339)
    head=bpy.data.objects[name+' neck rotation'];face=bpy.data.objects[name+' face'];old=bpy.data.objects[name+' hair'];old.hide_render=True;old.hide_viewport=True
    for ob in bpy.data.objects:
        if ob.name.startswith('Escaped copper curl'):ob.hide_render=True
    surface=BVHTree.FromPolygons([v.co for v in face.data.vertices],[p.vertices[:] for p in face.data.polygons])
    center=np.array((0,-.039,.164 if female else .158));ax=np.array((.081,.098,.100 if female else .097))
    ntheta,nphi=144,44
    def limit(th):
        c=np.cos(th);side=np.abs(np.sin(th));front=np.maximum(c,0);back=np.maximum(-c,0)
        # The temple follows the curve above each ear. The rear falls into the nape.
        asym=(.077 if female else .097)*np.sin(2.2*th+.8)*front
        return 1.70-.64*front**1.45+.53*back**1.3+asym+.065*side**7+.009*np.sin(15*th+.2)+.008*np.cos(23*th)
    theta=np.linspace(-math.pi,math.pi,ntheta,endpoint=False)
    grid=np.zeros((ntheta,nphi,3))
    for i,th in enumerate(theta):
        for j,u in enumerate(np.linspace(.002,1,nphi)):
            ph=limit(th)*u;unit=np.array((np.sin(ph)*np.sin(th),-np.sin(ph)*np.cos(th),np.cos(ph)))
            ray=ax*unit;length=np.linalg.norm(ray);vec=ray/length
            hit,_,_,_=surface.ray_cast(Vector(center+.25*vec),Vector(-vec),.18)
            radius=np.clip(np.linalg.norm(np.array(hit)-center),length*.89,length*1.06) if hit is not None else length
            taper=np.clip((1-u)/.14,0,1);taper=taper*taper*(3-2*taper)
            vol=(.007 if female else .009)+(.004 if female else .009)*max(0,np.cos(th))*np.exp(-((u-.60)/.30)**2)
            grid[i,j]=center+vec*(radius+.00042+vol*taper)
    faces=[(i*nphi+j,(i+1)%ntheta*nphi+j,(i+1)%ntheta*nphi+j+1,i*nphi+j+1) for i in range(ntheta) for j in range(nphi-1)]
    colours=[(.043,.010,.005),(.077,.021,.009),(.104,.030,.013),(.142,.052,.023),(.184,.070,.030)] if female else [(.049,.024,.010),(.077,.039,.016),(.107,.059,.029),(.140,.081,.038),(.183,.113,.059)]
    mats=[material(name+' | hair tone '+str(i),c,.45) for i,c in enumerate(colours)]
    cap=mesh(name+' | fitted hair foundation',head,grid.reshape(-1,3).tolist(),faces,mats[1]);cap.data.polygons.foreach_set('use_smooth',[True]*len(faces))
    def at(th,ph,extra=0):
        th=np.asarray(th);ph=np.asarray(ph);full=ph/limit(th);u=np.clip(full,.002,1)
        x=(th+math.pi)/TAU*ntheta;xx=np.floor(x).astype(int);a=(x-xx)[...,None];z=u*(nphi-1);zz=np.floor(z).astype(int).clip(0,nphi-2);b=(z-zz)[...,None]
        near=(1-a)*grid[xx%ntheta,zz]+a*grid[(xx+1)%ntheta,zz];far=(1-a)*grid[xx%ntheta,zz+1]+a*grid[(xx+1)%ntheta,zz+1]
        s=(1-b)*near+b*far;norm=(s-center)/np.linalg.norm(s-center,axis=-1,keepdims=True)
        return s+np.asarray(extra)[...,None]*norm+np.maximum(full-1,0)[...,None]*(nphi-1)*(far-near)
    c=fibre_object(name+' | combed layered locks',head,mats,.00019)
    t=np.linspace(0,1,21);e=t*t*(3-2*t);r=np.maximum(.09,np.sin(math.pi*(.09+.88*t))**.4)*(1-.62*t**5)
    for side in (-1,1):
        for q in np.linspace(0,1,670):
            q=np.clip(q+rng.normal(0,.0014),0,1);rootangle=-1.05+2.38*q
            xx=(.10 if female else .18)+side*rng.uniform(-.010,.035);start=np.array((xx,np.sin(rootangle),np.cos(rootangle)));start/=np.linalg.norm(start)
            endtheta=side*(.035+(math.pi-.055)*q**.83)+rng.normal(0,.010)
            endph=limit(endtheta)-rng.uniform(-.010,.019);end=np.array((np.sin(endph)*np.sin(endtheta),-np.sin(endph)*np.cos(endtheta),np.cos(endph)))
            points=(1-e[:,None])*start+e[:,None]*end
            # Sweep around the temples, with varying lift and strand groups along the part.
            a=np.sin(t*math.pi);points[:,0]+=side*(.14 if female else .25)*a*(.72+.25*np.cos(q*27))
            points[:,1]+=(.10 if female else -.035)*a+.026*np.sin(q*29+4*t)*a
            points/=np.linalg.norm(points,axis=1)[:,None]
            th=np.arctan2(points[:,0],-points[:,1]);ph=np.arccos(np.clip(points[:,2],-1,1))
            height=.00035+.00042*np.sin(q*111+4*t)*a+(.0013 if female else .0019)*a
            v=at(th,ph,height);color=int(rng.choice(5,p=[.12,.29,.31,.23,.05]));strand(c,v,r*rng.uniform(.68,1.4),color)
    # Short tapered perimeter wisps break up the temple contour without rigid cut edges.
    edge=fibre_object(name+' | temple flyaways',head,mats,.00012)
    t=np.linspace(0,1,9);rr=np.maximum(.055,(1-t)**.48)
    for i in range(240):
        th=rng.uniform(-math.pi,math.pi);sub=rng.uniform(.007,.035);a=th+.020*np.sin(t*np.pi)*(1 if th>0 else -1);ph=limit(a)-sub*(1-t);p=at(a,ph,.0005*(1-t));p[:,2]-=.0038*t*t*rng.uniform(.5,1.5);strand(edge,p,rr,rng.integers(1,4))
    # Layer loose front locks across the part and taper them into the temple.
    locks=fibre_object(name+' | swept fringe and temple curls',head,mats,.00024)
    tt=np.linspace(0,1,24);aa=np.sin(math.pi*tt);width=np.maximum(.04,np.sin(math.pi*(.035+.945*tt))**.5)
    for side in (-1,1):
        for lock in range(9 if not female else 6):
            end=(.44+.118*lock) if not female else (.94+.12*lock)
            for fibre in np.linspace(-1,1,16):
                variation=rng.uniform(-.006,.006);start=.18+(lock*.027)
                a=start*(1-tt)+side*(end+fibre*.040)*tt+side*(.06 if female else .16)*aa
                pp=(.75+.011*lock)*(1-tt)+(limit(a)+(.105 if not female and side<0 else .04)+.038*np.cos(lock))*tt
                pp+=.055*fibre*aa+variation+.036*np.sin(2.6*math.pi*tt+lock*.3)*aa
                lift=.0007+.0017*aa+(.0033 if female else .0049)*aa*(1-.8*fibre*fibre);vv=at(a,pp,lift)
                strand(locks,vv,width*rng.uniform(.70,1.34),int(rng.choice([1,2,3,4],p=[.36,.41,.21,.02])))
        for k in range(4 if female else 2):
            th=side*(1.20+.07*k);start=at(np.array([th]),np.array([limit(th)-.035]),.0009)[0]
            for h in [-1,0,1]:
                amp=(.0028+.0006*k)*np.sin(np.pi*tt);vv=np.repeat(start[None,:],len(tt),axis=0)
                vv[:,0]+=side*((.0043+k*.0009)*aa+.0004*h*aa);vv[:,1]+=(.003*np.sin(5*tt+.5*k)-.007*tt)*aa+amp*np.cos(8*tt+.3*k);vv[:,2]-=tt*((.030+.003*k) if female else .015)
                strand(locks,vv,width*.66,int(rng.choice([1,2,3])))
    if female:
        # A low coiled chignon: a continuous torus with individually wound auburn fibres.
        pos=np.array((0,.050,.108));yy=np.array((0,.87,.48));zz=np.array((0,-.48,.87));X=np.array((1.,0,0))
        def bun(u,v):
            ext=np.stack((np.sin(u),np.cos(u)),axis=-1)
            rad=.0158*(1+.15*np.sin(3*u+.1));# soft rolled sides
            return pos+np.sin(u)[...,None]*.041*X+np.cos(u)[...,None]*.029*zz+rad[...,None]*(np.cos(v)[...,None]*(ext[...,:1]*X+ext[...,1:]*zz)+np.sin(v)[...,None]*yy)
        nu,nv=80,18;u,v=np.meshgrid(np.arange(nu)*TAU/nu,np.arange(nv)*TAU/nv,indexing='ij');bo=mesh('Rose | rolled chignon',head,bun(u,v).reshape(-1,3).tolist(),[(i*nv+j,((i+1)%nu)*nv+j,((i+1)%nu)*nv+(j+1)%nv,i*nv+(j+1)%nv) for i in range(nu) for j in range(nv)],mats[1]);bb=fibre_object('Rose | individual chignon strands',head,mats,.00018)
        from character import orb
        orb('Rose | chignon undercoil',pos+yy*.004,(.045,.026,.030),mats[1],head)
        for i in range(320):
            u=rng.uniform(0,TAU)+np.linspace(0,2.4,31);v=np.linspace(0,5.4,31)+rng.uniform(0,TAU);p=bun(u,v);p+=(p-pos)/np.linalg.norm(p-pos,axis=1)[:,None]*.00055;strand(bb,p,np.sin(np.linspace(.15,3.02,31))**.4,int(rng.integers(1,5)))
    return cap
