"""Rebuild the liner in metres and photograph the underway PhysX motion cache."""
import argparse
import json
import math
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

PI=math.pi
cos,sin=math.cos,math.sin

def material(name, color, rough=.4, metallic=0, emission=0):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough
    b.inputs['Metallic'].default_value=metallic
    if emission:
        b.inputs['Emission Color'].default_value=(*color,1);b.inputs['Emission Strength'].default_value=emission
    return m

class Parts:
    """One editable mesh per construction material; avoids thousands of scene objects."""
    def __init__(self):self.groups={}
    def add(self,m,v,faces):
        verts,polys=self.groups.setdefault(m,([],[]));off=len(verts);verts.extend(v)
        polys.extend(tuple(off+i for i in f) for f in faces)
    def box(self,m,center,size):
        x,y,z=center;a,b,c=(v*.5 for v in size)
        self.add(m,[(x+i*a,y+j*b,z+k*c) for k in (-1,1) for j in (-1,1) for i in (-1,1)],
                 [(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)])
    def tube(self,m,a,b,r,rb=None,n=8):
        a=np.array(a,dtype=float);b=np.array(b,dtype=float);axis=b-a
        axis/=max(1e-12,np.linalg.norm(axis))
        p=np.cross(axis,[1.,0,0] if abs(axis[0])<.85 else [0.,1,0]);p/=np.linalg.norm(p);q=np.cross(axis,p)
        dirs=[cos(2*PI*i/n)*p+sin(2*PI*i/n)*q for i in range(n)]
        v=[a+r*d for d in dirs]+[b+(r if rb is None else rb)*d for d in dirs]
        self.add(m,v,[tuple(range(n-1,-1,-1)),tuple(range(n,n*2))]+[(i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n)])
    def rings(self,m,rings,cap=True):
        n=len(rings[0]);faces=[]
        for j in range(len(rings)-1):
            faces.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for i in range(n))
        if cap:faces.extend([tuple(range(n-1,-1,-1)),tuple((len(rings)-1)*n+i for i in range(n))])
        self.add(m,[p for row in rings for p in row],faces)
    def bake(self,parent):
        for m,(v,f) in self.groups.items():
            mesh=bpy.data.meshes.new(m.name);mesh.from_pydata(v,[],f);mesh.update();mesh.materials.append(m)
            obj=bpy.data.objects.new(m.name,mesh);bpy.context.scene.collection.objects.link(obj);obj.parent=parent
            if m.name in ('Hull enamel','Lower hull','Buff funnel casing','Funnel caps','Lifeboat shell','Canvas covers'):
                for face in mesh.polygons:face.use_smooth=True

def waterline_beam(x):
    stations=[-134.5,-130,-125,-117,-105,-90,-72,-45,45,68,83,100,115,126,132,134.5]
    widths=[0.05,1.15,2.65,4.95,8.15,11.05,13.12,14.10,14.10,13.70,12.86,11.22,8.72,6.15,3.35,.1]
    return float(np.interp(x,stations,widths))

def sheer(x):
    return 8.32+4.52*max(0,(-x-78)/56.5)**1.62+2.62*max(0,(x-70)/64.5)**1.58

def breadth(x,z):
    top=sheer(x)
    if z>=0:return waterline_beam(x)*float(np.interp(z,[0,4,top],[.94,.982,1.]))
    return waterline_beam(x)*float(np.interp(z,[-10.55,-8.6,-6,-3,0],[.22,.63,.825,.90,.94]))

def superdeck(p,m,x0,x1,y,z0,z1,end=3):
    shape=[(x0,-y+end),(x0+end,-y),(x1-end,-y),(x1,-y+end),(x1,y-end),(x1-end,y),(x0+end,y),(x0,y-end)]
    p.rings(m,[[(*a,z) for a in shape] for z in [z0,z1]])

def build_ship():
    rng=np.random.default_rng(1912);p=Parts()
    root=bpy.data.objects.new('RMS_Titanic',None);bpy.context.scene.collection.objects.link(root)
    black=material('Hull enamel',(.031,.039,.049),.34,.32);lower=material('Lower hull',(.21,.04,.024),.49,.31)
    plates=material('Shell plate seams',(.045,.046,.05),.42,.45)
    cream=material('Ivory deckhouses',(.74,.66,.49),.35,.17);white=material('Painted rail stanchions',(.84,.76,.61),.33,.26)
    wood=material('Teak decking',(.34,.185,.079),.48);mahog=material('Brightwork',(.215,.081,.028),.26,.15)
    brass=material('Gold sheer stripe',(.6,.37,.10),.30,.48)
    dark=material('Open promenade shade',(.068,.063,.055),.44,.14);glass=material('Dark glazing',(.04,.075,.082),.19,.43)
    bronze=material('Bronze hardware',(.16,.11,.071),.33,.65);buff=material('Buff funnel casing',(.74,.39,.112),.46,.15)
    soot=material('Funnel caps',(.032,.027,.029),.52,.14);rig=material('Iron standing rigging',(.052,.043,.034),.61,.32)
    lamp=[material('Stateroom lamp '+str(i),c,.27,.11,e) for i,(c,e) in enumerate([((1,.65,.22),2.4),((1,.78,.42),2.7),((.96,.38,.09),1.65),((.54,.21,.066),.74)])]
    def light():return lamp[rng.choice(4,p=[.36,.31,.19,.14])]
    shell=material('Lifeboat shell',(.65,.56,.40),.46);canvas=material('Canvas covers',(.65,.56,.43),.8)
    xs=np.unique(np.r_[np.linspace(-134.5,134.5,150),-134.5,134.5])
    for select,levels in [(lower,[-10.55,-8.6,-6,-3,-.35]),(black,[-.35,0,2.4,4.7,6.65,8.05,'top'])]:
        for side in (-1,1):
            verts=[];faces=[];n=len(levels)
            for i,x in enumerate(xs):
                for level in levels:
                    z=sheer(x) if level=='top' else level
                    # Raked stem and undercut counter stern.
                    end=float(np.interp(x,[-134.5,-103,97,134.5],[1,0,0,1]))
                    adjust=end*(-np.sign(x))*max(0,5-z)*(.23 if x<0 else .80)
                    verts.append((x+adjust,side*breadth(x,z),z))
                if i:faces.extend(((i-1)*n+j,(i-1)*n+j+1,i*n+j+1,i*n+j) if side==1 else ((i-1)*n+j,i*n+j,i*n+j+1,(i-1)*n+j+1) for j in range(n-1))
            p.add(select,verts,faces)
    for i,(a,b) in enumerate(zip(xs,xs[1:])):
        p.add(wood,[(a,-waterline_beam(a),sheer(a)),(b,-waterline_beam(b),sheer(b)),(b,waterline_beam(b),sheer(b)),(a,waterline_beam(a),sheer(a))],[(0,1,2,3)])
        for side in [-1,1]:
            p.add(brass,[(a,side*(waterline_beam(a)+.025),sheer(a)-.31),(b,side*(waterline_beam(b)+.025),sheer(b)-.31),(b,side*(waterline_beam(b)+.025),sheer(b)-.19),(a,side*(waterline_beam(a)+.025),sheer(a)-.19)],[(0,1,2,3)])
    for side in (-1,1):
        for z,step,start,end in [(2.0,3.10,-117,111),(4.35,2.30,-129.2,119),(6.65,2.06,-131.,120)]:
            for j,x in enumerate(np.arange(start,end,step)):
                if j%27 in (0,1) or rng.random()<.066 or (-126.3<x<-123 and z>6):continue
                a=np.array([x,side*(breadth(x,z)+.052),z]);radius=.237 if z>3 else .19
                p.tube(bronze,a,a+[0,side*.027,0],radius+.054,n=10)
                p.tube(glass if rng.random()<.27 else light(),a+[0,side*.032,0],a+[0,side*.048,0],radius,n=10)
        for z in (1.05,3.23,5.41,7.45):
            for a,b in zip(xs[4:-5:2],xs[6:-3:2]):
                if abs(a)>122:continue
                p.tube(plates,(a,side*(breadth(a,z)+.016),z),(b,side*(breadth(b,z)+.016),z),.022,n=4)
        for edge0,edge1,by in [(-133,-78,2.2),(78,132,2.2)]:
            xx=np.linspace(edge0,edge1,round((edge1-edge0)/by)+1)
            for a,b in zip(xx,xx[1:]):
                ya=side*(waterline_beam(a)-.12);yb=side*(waterline_beam(b)-.12)
                for h in (.34,.69,1.03):p.tube(mahog if h>1 else white,(a,ya,sheer(a)+h),(b,yb,sheer(b)+h),.051 if h>1 else .029,n=5)
                p.tube(white,(a,ya,sheer(a)),(a,ya,sheer(a)+1.04),.039,n=6)
    # Three superstructure decks have separate cabin glazing, deep promenades, continuous eaves.
    for d,(a,b,w,z,h) in enumerate([(-77,98,13.16,8.22,3.03),(-76,95,12.9,11.23,3.01),(-70,85,12.30,14.24,3.06)]):
        superdeck(p,cream,a,b,w,z,z+h,2.9)
        superdeck(p,cream,a-.46,b+.46,w+.39,z+h-.26,z+h+.08,3)
        for s in (-1,1):
            yy=s*(w+.025)
            for k,x in enumerate(np.arange(a+3,b-3,1.74 if d<2 else 2.)):
                open_side=d==2 and x>-21
                if open_side:
                    p.box(dark,(x,yy,z+1.72),(1.93,.11,2.15))
                    p.box(cream,(x+.86,yy+s*.073,z+1.74),(.115,.15,2.16))
                    if k%3!=0:p.box(light(),(x-.21,yy+s*.065,z+1.64),(.65,.035,1.05))
                else:
                    p.box(bronze,(x,yy,z+1.70),(1.15,.12,1.4))
                    p.box(glass if rng.random()<.22 else light(),(x,yy+s*.081,z+1.70),(.93,.055,1.18))
                    p.box(cream,(x,yy+s*.13,z+1.70),(.052,.045,1.22))
                    p.box(mahog,(x,yy+s*.137,z+1.95),(.95,.029,.061))
                    if rng.random()<.22:
                        p.box(cream,(x,yy+s*.131,z+2.14),(.91,.03,.24))
            if d==2:
                p.box(mahog,((a+b)*.5,yy+s*.125,z+.88),(b-a-6,.12,.12))
    superdeck(p,wood,-71,86,12.47,17.30,17.48,2.8)
    for a,b,w,z,h in [(-69,-55,10.5,17.48,2.88),(-49,36,5.95,17.48,2.95),(39,75,6.5,17.48,2.35)]:
        superdeck(p,cream,a,b,w,z,z+h,1.2)
        for side in (-1,1):
            for x in np.arange(a+1,b-1,2.12):p.box(light(),(x,side*(w+.04),z+1.5),(.86,.08,.97))
    # Bridge wings and front pilothouse with a stepped, glazed front fascia.
    superdeck(p,cream,-73,-63,12.82,19.47,20.02,1)
    superdeck(p,mahog,-70.3,-61,8.5,20.,21.74,1.1)
    for y in np.arange(-7.5,7.8,1.12):p.box(glass if rng.random()<.52 else light(),(-70.32,y,21.07),(.08,.89,.75))
    superdeck(p,white,-70.68,-60.66,8.88,21.74,21.96,1.1)
    for fx in [-48,-15,18,51]:
        h=40.2 if fx<0 else 39.7
        def ring(z,sx,sy,drift):
            return [(fx+drift+sx*cos(q*2*PI/48),sy*sin(q*2*PI/48),z) for q in range(48)]
        p.rings(buff,[ring(19.05,4.15,3.07,0),ring(20.0,4.12,2.98,.13),ring(h-5.1,4.05,2.93,2.03)])
        p.rings(soot,[ring(h-5.1,4.06,2.94,2.03),ring(h-.16,4.12,2.98,2.83),ring(h,4.05,2.94,2.85)])
        for ss in [-1,1]:
            for apart in [-9.3,10.0]:
                p.tube(rig,(fx+1.82,ss*2.39,h-7.2),(fx+apart,ss*10.3,17.62),.034,n=5)
        for dy in [-3.85,3.85]:
            p.tube(buff,(fx-1.9,dy,19.5),(fx-1.65,dy,23.9),.32,n=10)
    for mast,deck,top in [(-85,8.65,45.8),(97,8.93,44.8)]:
        p.tube(mahog,(mast,0,deck),(mast+2.25,0,top),.53,.105,n=14)
        p.tube(buff,(mast,0,deck),(mast+.66,0,deck+11),.55,.42,n=14)
        p.tube(mahog,(mast+1.65,-4.1,top-10),(mast+1.65,4.1,top-10),.12,n=8)
        for sy in (-1,1):
            for dx in (-14.,16.):
                p.tube(rig,(mast+1.8,0,top-5.8),(mast+dx,sy*min(waterline_beam(mast+dx)-.5,11),sheer(mast+dx)+.7),.038,n=5)
        if mast<0:p.tube(cream,(mast+1.15,0,29.8),(mast+1.15,0,30.7),.87,n=15)
    for sy in [-.85,.85]:
        points=[(-82.76,sy,45.2),(-45,sy,41.7),(0,sy,40.8),(49,sy,40.45),(99,sy,44.2)]
        for a,b in zip(points,points[1:]):p.tube(rig,a,b,.032,n=5)
    for s in [-1,1]:
        for x in [-56,-43,-30,-17,30,43,56,69]:
            rings=[]
            for u in np.linspace(-1,1,21):
                f=max(.05,(1-abs(u)**2)**.68)
                rings.append([(x+4.38*u,s*10.25+f*y,18.6+f*z+.27*u*u) for y,z in [(-1.28,.62),(-.88,-.01),(-.25,-.46),(.25,-.46),(.88,-.01),(1.28,.62)]])
            p.rings(shell,rings)
            for i in range(len(rings)-1):p.add(canvas,[rings[i][0],rings[i][-1],rings[i+1][-1],rings[i+1][0]],[(0,1,2,3)])
            for end in (-3.25,3.25):
                p.tube(white,(x+end,s*8.32,17.58),(x+end,s*8.36,20.2),.115,n=8)
                p.tube(white,(x+end,s*8.36,20.2),(x+end,s*10.32,20.52),.087,.055,n=8)
                p.tube(rig,(x+end,s*10.32,20.52),(x+end,s*10.32,19.12),.033,n=5)
        for x in np.arange(-66,79,1.8):
            p.tube(white,(x,s*12.43,17.43),(x,s*12.43,18.45),.04,n=5)
        for h in (17.75,18.08,18.44):p.tube(white,(-66,s*12.43,h),(78,s*12.43,h),.034 if h<18.4 else .05,n=6)
    for x in [-112,-100,-89,96,108,117]:
        p.box(mahog,(x,0,sheer(x)+.28),(6.2,4.3,.57))
        p.box(canvas,(x,0,sheer(x)+.60),(6.38,4.4,.18))
    for x in [-124,-118,-81,87,113,122]:
        for s in (-1,1):
            yy=s*(.71*waterline_beam(x))
            p.tube(bronze,(x,yy,sheer(x)),(x,yy,sheer(x)+.85),.36,n=14)
            p.tube(black,(x,yy,sheer(x)+.80),(x,yy,sheer(x)+1.),.47,n=14)
    for fx in [-59,-40,-24,-6,11,28,46,66]:
        for yy in [-4.55,4.55]:
            p.tube(cream,(fx,yy,19.85),(fx,yy,21.77),.44,n=12)
            p.tube(cream,(fx,yy,21.7),(fx-.82,yy,22.32),.43,.60,n=14)
            p.tube(dark,(fx-.79,yy,22.31),(fx-.85,yy,22.35),.493,n=14)
    p.bake(root)
    # Brass lettering and the cast hawse recess follow the local curvature of the bow.
    fittings=Parts()
    for s in (-1,1):
        # Raised laps and staggered butt joints catch grazing sky light on the forebody.
        for l,z0 in enumerate((1.2,2.58,3.96,5.35,6.74,8.09,9.44,10.77)):
            for x in np.arange(-133.,-80.,1.15):
                z=z0+.68*((-x-80)/53)**2
                if z+0.18>sheer(x):continue
                end=x+1.15;ze=z0+.68*((-end-80)/53)**2
                aa=np.array([x,s*(breadth(x,z)+.036),z]);bb=np.array([end,s*(breadth(end,ze)+.036),ze])
                fittings.tube(plates,aa,bb,.039,n=5)
                if (int(round((x+133)/1.15))+4*l)%7==0 and z+1.2<sheer(x):
                    cc=np.array([x,s*(breadth(x,z+1.2)+.036),z+1.2])
                    fittings.tube(plates,aa,cc,.027,n=5)
                if x<=-105:
                    for t in (.18,.59):
                        point=aa+(bb-aa)*t
                        fittings.tube(plates,point,point+[0,s*.037,.014],.045,n=6)
        x=-124.9;z=7.9
        a=np.array([x,s*(breadth(x,z)+.06),z])
        out=np.array([-.29,s*.955,0.])
        fittings.tube(bronze,a,a+out*.15,.75,n=24)
        fittings.tube(soot,a+out*.17,a+out*.21,.53,n=24)
        fittings.tube(soot,a+out*.27+[.09,0,-.10],a+out*.27+[.43,0,-1.30],.13,n=10)
        for sign in (-1.,1.):
            fittings.tube(soot,a+out*.27+[.43,0,-1.30],a+out*.27+[.43+sign*.56,0,-1.07],.14,.09,n=8)
        for dc in (s,):
            for xf in (-99,103):
                y=dc*5.3
                fittings.tube(buff,(xf,y,sheer(xf)),(xf,y,14.5),.24,.16,n=10)
                fittings.tube(buff,(xf,y,14.1),(xf-5,y+.3*dc,11.2),.15,.085,n=8)
                fittings.tube(rig,(xf,y,14.75),(xf-5,y+.3*dc,11.2),.031,n=5)
        title=bpy.data.curves.new('Shipyard lettering','FONT');title.body='TITANIC';title.align_x='CENTER';title.align_y='CENTER';title.size=.77;title.space_character=1.17;title.extrude=.009
        ob=bpy.data.objects.new('Port name' if s<0 else 'Starboard name',title);bpy.context.scene.collection.objects.link(ob);ob.data.materials.append(brass);ob.parent=root
        xx=-118.;zz=9.25;normal=Vector((-.33,s*.945,0)).normalized()
        right=Vector((1.,-.35,0)).normalized() if s<0 else Vector((-1.,-.35,0)).normalized()
        ob.rotation_euler=Matrix((right,Vector((0,0,1)),normal)).transposed().to_euler();ob.location=(xx,s*(breadth(xx,zz)+.16),zz)
    # Front-facing observation windows remain visible at the low three-quarter angle.
    for (xx,w,z) in [(-77.,9.9,9.85),(-76.,9.85,12.89),(-70.,9.1,15.92),(-69.,7.1,19.12)]:
        for y in np.arange(-w,w,1.74):
            fittings.box(bronze,(xx-.02,y,z),(.08,1.04,1.30));fittings.box(light() if rng.random()<.73 else glass,(xx-.09,y,z),(.06,.90,1.12))
    fittings.bake(root)
    return root

def sky(scene,hdri=None):
    hdri=Path(hdri or Path(__file__).resolve().parents[2]/'scenes/Ship/textures/north_atlantic_dusk.hdr')
    world=bpy.data.worlds.new('North Atlantic | sunset on the starboard quarter')
    scene.world=world;world.use_nodes=True;nt=world.node_tree;node=nt.nodes;link=nt.links.new
    coord=node.new('ShaderNodeTexCoord');mapping=node.new('ShaderNodeMapping')
    mapping.inputs['Rotation'].default_value[2]=-1.31
    env=node.new('ShaderNodeTexEnvironment');env.image=bpy.data.images.load(str(hdri.resolve()),check_existing=True)
    env.image.pack()
    link(coord.outputs['Generated'],mapping.inputs['Vector']);link(mapping.outputs['Vector'],env.inputs['Vector'])
    back=node.get('Background');link(env.outputs['Color'],back.inputs['Color']);back.inputs['Strength'].default_value=.77
    return world

def solar_light(name,direction,power,color,angle):
    d=bpy.data.lights.new(name,'SUN');d.energy=power;d.color=color;d.angle=angle
    ob=bpy.data.objects.new(name,d);bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler=Vector(direction).to_track_quat('-Z','Y').to_euler()

def layout_ocean():
    axisx=np.r_[-6000,-2500,-1000,np.linspace(-450,405,535),900,2500,6000]
    axisy=np.r_[-6000,-2200,-740,np.linspace(-260,265,314),700,2200,6000]
    x,y=np.meshgrid(axisx,axisy);n=len(axisx)
    j=np.arange((len(axisy)-1)*n).reshape(-1,n)[:,:-1].ravel()
    faces=np.column_stack((j,j+1,j+1+n,j+n)).astype('i4')
    return x.ravel().astype('f4'),y.ravel().astype('f4'),faces

def surface(x,y,t,ship_x):
    z=np.zeros_like(x);wx=x+ship_x
    for amp,kx,ky,omega,phase in [(.38,.080,.101,.99,1.8),(.29,.112,-.036,1.075,.25),(.19,-.058,.199,1.43,2.2),(.12,.290,.116,1.77,1.32),(.061,-.231,.333,1.98,3.55),(.036,.671,.115,2.62,.18)]:
        z+=amp*np.sin(kx*wx+ky*y+omega*t+phase)
    along=x+134.1;dim=np.abs(y)
    # Bow wave conforms first to the curved shell, then to divergent Kelvin crests.
    bx=np.clip(along,0,268.6);hull=np.interp(x,[-134.5,-125,-105,-72,-45,45,83,115,134.5],[0,2.65,8.15,13.12,14.1,14.1,12.86,8.72,0])
    body_sheet=np.exp(-((dim-hull-1.2)/2.65)**2)*np.exp(-np.maximum(0,bx)/92)*(along>-1)*(along<215)
    rail=dim-np.maximum(along,0)*.255
    wake_active=(along>0)*np.exp(-np.maximum(0,along)/143)
    wave=(np.exp(-((rail-1)/2.4)**2)-.43*np.exp(-((rail-4.8)/2.9)**2)+.28*np.exp(-((rail-9.7)/3.)**2))*wake_active
    prop=np.maximum(0,x-128);trail=(x>128)*np.exp(-prop/150)*np.exp(-(y/(4.4+prop*.12))**2)
    z+=1.04*body_sheet+.87*wave+trail*(.16+.17*np.sin(.58*x+t*1.93))
    foam=np.clip(1.65*body_sheet+1.17*np.exp(-((rail-.45)/2.25)**2)*wake_active+.86*trail,0,1)
    return z.astype('f4'),foam.astype('f4')

def sea_material():
    m=material('Atlantic | wind ripples and breaking bow wave',(.026,.042,.052),.175,.28)
    nt=m.node_tree;n=nt.nodes;link=nt.links.new;b=n.get('Principled BSDF');b.inputs['IOR'].default_value=1.333
    b.inputs['Coat Weight'].default_value=.15;b.inputs['Coat Roughness'].default_value=.19
    tc=n.new('ShaderNodeTexCoord');mp=n.new('ShaderNodeVectorMath');mp.operation='MULTIPLY'
    mp.inputs[1].default_value=(.91,1.72,.7);link(tc.outputs['Object'],mp.inputs[0])
    noise=n.new('ShaderNodeTexNoise');noise.noise_dimensions='4D';noise.inputs['Scale'].default_value=2.1;noise.inputs['Detail'].default_value=3.4;noise.inputs['Roughness'].default_value=.59
    link(mp.outputs[0],noise.inputs['Vector']);noise.inputs['W'].default_value=0.;noise.inputs['W'].keyframe_insert(data_path='default_value',frame=1)
    noise.inputs['W'].default_value=.88;noise.inputs['W'].keyframe_insert(data_path='default_value',frame=96)
    bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.20;bump.inputs['Strength'].default_value=.51
    link(noise.outputs['Fac'],bump.inputs['Height']);link(bump.outputs['Normal'],b.inputs['Normal'])
    attr=n.new('ShaderNodeAttribute');attr.attribute_name='Spindrift'
    mix=n.new('ShaderNodeMath');mix.operation='MULTIPLY';link(attr.outputs['Fac'],mix.inputs[0])
    breakup=n.new('ShaderNodeValToRGB');breakup.color_ramp.elements[0].position=.33;breakup.color_ramp.elements[1].position=.63
    link(noise.outputs['Fac'],breakup.inputs[0]);link(breakup.outputs['Color'],mix.inputs[1])
    col=n.new('ShaderNodeMixRGB');col.inputs[1].default_value=(.019,.038,.053,1);col.inputs[2].default_value=(.57,.57,.51,1);link(mix.outputs[0],col.inputs[0]);link(col.outputs[0],b.inputs['Base Color'])
    rough=n.new('ShaderNodeMapRange');rough.inputs['To Min'].default_value=.205;rough.inputs['To Max'].default_value=.66;link(mix.outputs[0],rough.inputs[0]);link(rough.outputs[0],b.inputs['Roughness'])
    glow=n.new('ShaderNodeMath');glow.operation='MULTIPLY';glow.inputs[1].default_value=.43;link(mix.outputs[0],glow.inputs[0]);link(glow.outputs[0],b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(.47,.61,.67,1)
    return m

def build_ocean(poses):
    x,y,f=layout_ocean();z,foam=surface(x,y,0,poses[0,0]);xyz=np.column_stack((x,y,z)).astype('f4')
    me=bpy.data.meshes.new('Spectral ocean patch');me.vertices.add(len(x));me.vertices.foreach_set('co',xyz.ravel())
    me.loops.add(f.size);me.loops.foreach_set('vertex_index',f.ravel());me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start',np.arange(0,f.size,4,dtype='i4'));me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    attr=me.attributes.new('Spindrift','FLOAT','POINT');attr.data.foreach_set('value',foam)
    ob=bpy.data.objects.new('Atlantic_Wave_Field',me);bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(sea_material());ob.shape_key_add(name='Rest')
    times=list(range(0,96,6))+[95]
    for h,k in enumerate(times):
        z,_=surface(x,y,k/24,poses[k,0]);xyz[:,2]=z
        key=ob.shape_key_add(name=f'Sea_{k:02d}');key.data.foreach_set('co',xyz.ravel())
        if h>0:key.value=0.;key.keyframe_insert(data_path='value',frame=times[h-1]+1)
        key.value=1.;key.keyframe_insert(data_path='value',frame=k+1)
        if h<len(times)-1:key.value=0.;key.keyframe_insert(data_path='value',frame=times[h+1]+1)
    for k in (0,95):
        ob.location.x=poses[k,0];ob.keyframe_insert(data_path='location',frame=k+1)
    return ob

def build_smoke(ship, out):
    """Advect density through three finite exhaust columns above the working funnels."""
    import openvdb
    path=out/'exhaust';path.mkdir(parents=True,exist_ok=True)
    h=.55
    x=(np.arange(157,dtype='f4')*h-4.8)[:,None,None]
    y=(np.arange(62,dtype='f4')*h-12.5)[None,:,None]
    z=(np.arange(58,dtype='f4')*h-1.85)[None,None,:]
    aft=np.maximum(0,x)
    width=1.65+.060*aft
    for frame in range(1,97):
        vdb=path/f'Boiler_{frame:04d}.vdb'
        if vdb.is_file():continue
        t=(frame-1)/24
        streamline=1.28+.093*aft+.87*np.sqrt(aft)
        az=.074*aft+.85*np.sin(aft*.103-t*.38)+.42*np.sin(aft*.26-t*.76)
        rise=streamline+.52*np.sin(aft*.225-t*.63)+.41*np.sin(aft*.117-t*.39)
        radius=((y-az)/(width*1.2))**2+((z-rise)/(width*1.04))**2
        swirl=.49*np.sin(.94*y+.26*x+.35*z-1.08*t)+.41*np.sin(.75*z-.57*y-.19*x+.85*t)+.29*np.sin(1.37*z+.26*y-.37*x+1.48*t)
        shape=np.exp(-.92*np.maximum(0.,radius+.81*swirl))
        inlet=np.exp(-((np.minimum(x,0.)/1.9)**2))*np.clip((z+1.05)*1.45,0,1)
        fade=np.exp(-aft/29)*np.clip((76-aft)/14,0,1)
        density=(.35*shape*inlet*fade*(.73+.32*swirl)).astype('f4')
        density[density<.0018]=0
        g=openvdb.FloatGrid();g.name='density';g.gridClass=openvdb.GridClass.FOG_VOLUME
        g.transform=openvdb.createLinearTransform(voxelSize=h)
        g.copyFromArray(np.ascontiguousarray(density));openvdb.write(str(vdb),grids=[g])
    vol=bpy.data.materials.new('Boiler exhaust | advected coal smoke');vol.use_nodes=True
    nt=vol.node_tree;nt.nodes.clear();o=nt.nodes.new('ShaderNodeOutputMaterial');v=nt.nodes.new('ShaderNodeVolumePrincipled')
    v.inputs['Density'].default_value=1.;v.inputs['Color'].default_value=(.14,.13,.14,1);v.inputs['Anisotropy'].default_value=.25
    nt.links.new(v.outputs['Volume'],o.inputs['Volume'])
    for i,fx in enumerate([-48,-15,18]):
        d=bpy.data.volumes.new('Working funnel exhaust '+str(i+1))
        d.filepath=str((path/'Boiler_0001.vdb').resolve());d.is_sequence=True;d.frame_start=1;d.frame_duration=96;d.sequence_mode='CLIP'
        d.materials.append(vol);obj=bpy.data.objects.new('Coal_exhaust_'+str(i+1),d);bpy.context.scene.collection.objects.link(obj)
        obj.parent=ship;obj.location=(fx+2.85-4.8,-12.5,40.-1.85)
        if i==1:obj.scale=(1.03,.97,1.02)
        if i==2:obj.scale=(.97,1.02,.99)

def lens(scene,poses,portrait=False):
    d=bpy.data.cameras.new('Port waterline tracking lens');ob=bpy.data.objects.new('Port_Tracking_Camera',d);scene.collection.objects.link(ob);scene.camera=ob
    d.sensor_fit='HORIZONTAL';d.sensor_width=36.;d.clip_start=.08;d.clip_end=13000.
    for k in range(96):
        u=k/95;dx=poses[k,0]*.82
        eye=np.array([-175.+poses[k,0]*.52,-103.+13*u,3.93+.27*sin(PI*u)])
        aim=np.array([-61.+poses[k,0]*1.25,0.,21.7-.9*u])
        if portrait:
            eye=np.array([poses[k,0]-170.+12*u,-39.+9*u,3.85+.27*sin(PI*u)])
            aim=np.array([poses[k,0]-97.-4.6*u,0.,16.1+.38*u])
        ob.location=eye;ob.rotation_euler=Vector(aim-eye).to_track_quat('-Z','Y').to_euler()
        d.lens=36.+.8*u if portrait else 32.3+1.0*u
        ob.keyframe_insert(data_path='location',frame=k+1);ob.keyframe_insert(data_path='rotation_euler',frame=k+1)
        d.keyframe_insert(data_path='lens',frame=k+1)
    return ob

def options():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--motion',type=Path)
    p.add_argument('--frames');p.add_argument('--width',type=int,default=1152);p.add_argument('--height',type=int,default=648)
    p.add_argument('--samples',type=int,default=24);p.add_argument('--save',action='store_true');p.add_argument('--export',action='store_true');p.add_argument('--portrait',action='store_true');p.add_argument('--from-scene',action='store_true')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:])

def main():
    a=options();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);motion=a.motion or a.out/'ship-motion.npz'
    with np.load(motion) as f: xyz=f['xyz_m'];quat=f['quat_xyzw']
    if not a.from_scene:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.render.fps=24;scene.frame_start=1;scene.frame_end=96
        ship=build_ship();build_ocean(xyz);sky(scene);build_smoke(ship,a.out)
        for k,(q,pos) in enumerate(zip(quat,xyz)):
            ship.rotation_mode='QUATERNION';ship.rotation_quaternion=(q[3],q[0],q[1],q[2]);ship.location=pos
            ship.keyframe_insert(data_path='location',frame=k+1);ship.keyframe_insert(data_path='rotation_quaternion',frame=k+1)
        solar_light('Dusk rim',(-.82,-.53,-.10),.42,(1.,.50,.24),.15)
        solar_light('Blue hour fill',(.22,.63,-.42),.66,(.55,.63,.82),.58)
        lens(scene,xyz,a.portrait)
    else:
        scene=bpy.context.scene
        if a.portrait:lens(scene,xyz,True)
    scene.render.engine='CYCLES';scene.cycles.device='GPU';pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.refresh_devices()
    if not any(d.type=='OPTIX' for d in pref.devices):raise ValueError('No OptiX device')
    for d in pref.devices:d.use=d.type=='OPTIX'
    scene.cycles.samples=a.samples;scene.cycles.use_denoising=True;scene.cycles.adaptive_threshold=.045;scene.cycles.max_bounces=6
    scene.cycles.volume_bounces=1;scene.cycles.volume_step_rate=1.85;scene.cycles.volume_max_steps=96
    scene.render.use_persistent_data=True;scene.render.resolution_x=a.width;scene.render.resolution_y=a.height;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.view_settings.view_transform='AgX';scene.view_settings.exposure=.25
    scene.frame_set(1);bpy.context.view_layer.update()
    if a.save:
        scene.render.filepath='//frame_';bpy.ops.wm.save_as_mainfile(filepath=str(a.out/'Atlantic_crossing.blend'),compress=True)
    if a.export:
        # Native replay transforms and water samples are authored separately in
        # the composed playback layer. Keep the asset geometry shared.
        bpy.ops.wm.usd_export(filepath=str(a.out/'Atlantic_geometry.usdc'),export_animation=False,
           export_materials=True,export_cameras=True,export_lights=True,generate_preview_surface=True,
           export_textures=False,root_prim_path='/World')
    if not a.frames:return
    frames=range(1,97) if a.frames=='all' else [int(j) for j in a.frames.split(',')]
    for frame in frames:
        out=a.out/f'frame_{frame-1:04d}.png'
        if out.exists():continue
        scene.frame_set(frame);scene.render.filepath=str(out.with_suffix('.partial.png'));bpy.ops.render.render(write_still=True);out.with_suffix('.partial.png').replace(out)
        print('LINER EXPOSURE',frame,flush=True)

if __name__=='__main__':main()
