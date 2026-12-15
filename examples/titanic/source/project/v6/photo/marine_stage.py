"""Marine pier, open water and daylight for the Dexmate release shoot (metres, Z up)."""
import math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector


def principled(name,rgb,rough,metal=0.):
    m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1);m.use_nodes=True
    shader=m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value=(*rgb,1)
    shader.inputs["Roughness"].default_value=rough;shader.inputs["Metallic"].default_value=metal
    return m,shader


def box(name,position,size,mat,bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=position)
    o=bpy.context.object;o.name=name;o.dimensions=size;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    o.data.materials.append(mat)
    if bevel:
        mod=o.modifiers.new("Machined edges","BEVEL");mod.width=bevel;mod.segments=3
        mod=o.modifiers.new("Flat normals","WEIGHTED_NORMAL")
    return o


def water(z):
    # Use a fine nonuniform wave grid close to the release, and a true ocean horizon.
    axis=np.r_[-np.geomspace(2.01,1200,65)[::-1],np.linspace(-2,2,120),np.geomspace(2.01,1200,65)]
    x,y=np.meshgrid(axis,axis);n=len(axis)
    p=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)]).astype("f4")
    ij=np.arange((n-1)*n).reshape(n-1,n)[:,:-1].ravel()
    face=np.column_stack((ij,ij+1,ij+1+n,ij+n))
    mesh=bpy.data.meshes.new("Open sea surface");mesh.from_pydata(p.tolist(),[],face.tolist());mesh.update()
    o=bpy.data.objects.new("Sea | small wind ripples",mesh);bpy.context.scene.collection.objects.link(o)
    surf,b=principled("Sea | marine reflectance",(.011,.064,.088),.078,.08)
    b.inputs["IOR"].default_value=1.333
    b.inputs["Transmission Weight"].default_value=.24
    b.inputs["Coat Weight"].default_value=.13
    b.inputs["Coat Roughness"].default_value=.14
    tree=surf.node_tree;nodes=tree.nodes;links=tree.links
    uv=nodes.new("ShaderNodeTexCoord")
    mp=nodes.new("ShaderNodeVectorMath");mp.operation="MULTIPLY";mp.inputs[1].default_value=(.57,1.72,.88);links.new(uv.outputs["Object"],mp.inputs[0])
    noise=nodes.new("ShaderNodeTexNoise");noise.noise_dimensions='4D';noise.inputs["Scale"].default_value=31.;noise.inputs["Detail"].default_value=2.8;noise.inputs["Roughness"].default_value=.56
    links.new(mp.outputs["Vector"],noise.inputs["Vector"])
    bump=nodes.new("ShaderNodeBump");bump.inputs["Distance"].default_value=.0019;bump.inputs["Strength"].default_value=.54
    links.new(noise.outputs["Fac"],bump.inputs["Height"]);links.new(bump.outputs["Normal"],b.inputs["Normal"])
    mesh.materials.append(surf)
    for poly in mesh.polygons:poly.use_smooth=True
    X,Y=p[:,0].copy(),p[:,1].copy()
    radial=np.hypot(X,Y);fade=.015+.985*np.clip((radial-.11)/.72,0.,1.)**2
    def update(t):
        phases=[(.0125,1.18,4.6,2.7,1.3),(.011,.65,1.5,7.2,-.4),(.0067,1.13,7.8,5.9,.7),(.0029,1.7,13.5,-10.2,1.2),(.022,.84,1.4,2.5,.7)]
        h=np.zeros_like(X)
        for a,w,kx,ky,u in phases:h+=a*np.sin(kx*X+ky*Y+w*t+u)
        p[:,2]=z+fade*h
        mesh.vertices.foreach_set("co",p.ravel());mesh.update()
        noise.inputs["W"].default_value=.04*t
    update(0)
    return update


def deck(xmax,center_y,top,width=1.82):
    lo=xmax-4.5
    # Timber deck planks laid across the longitudinal floating frame.
    wood,shader=principled("Pier | weathered ash timber",(.19,.125,.075),.44)
    nt=wood.node_tree;n=nt.nodes;l=nt.links
    tex=n.new("ShaderNodeTexCoord");m=n.new("ShaderNodeVectorMath");m.operation="MULTIPLY";m.inputs[1].default_value=(12.0,.29,5.0);l.new(tex.outputs["Object"],m.inputs[0])
    noise=n.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=3.2;noise.inputs["Detail"].default_value=3.3;noise.inputs["Roughness"].default_value=.71;l.new(m.outputs["Vector"],noise.inputs["Vector"])
    ramp=n.new("ShaderNodeValToRGB");ramp.color_ramp.elements[0].position=.19;ramp.color_ramp.elements[0].color=(.095,.08,.06,1)
    ramp.color_ramp.elements[1].position=.81;ramp.color_ramp.elements[1].color=(.34,.28,.20,1)
    l.new(noise.outputs["Fac"],ramp.inputs[0]);l.new(ramp.outputs[0],shader.inputs["Base Color"])
    bump=n.new("ShaderNodeBump");bump.inputs["Distance"].default_value=.00055;bump.inputs["Strength"].default_value=.24;l.new(noise.outputs['Fac'],bump.inputs["Height"]);l.new(bump.outputs[0],shader.inputs["Normal"])
    rubber,_=principled("Pier | charcoal rubbing strake",(.034,.044,.050),.55,.07)
    nickel,_=principled("Pier | bead blasted steel",(.31,.35,.34),.4,.72)
    N=36;pitch=(xmax-lo)/N
    for j in range(N):box("Pier / timber board", (lo+(j+.5)*pitch,center_y,top-.023),(pitch-.0026,width,.046),wood,.0017)
    box("Pier / structural pontoon",((xmax+lo)*.5,center_y,top-.142),(xmax-lo,width-.052,.221),rubber,.017)
    box("Pier / front fender",(xmax+.008,center_y,top-.061),(.027,width,.087),rubber,.009)
    for s in (-1,1):
        y=center_y+s*(width*.5-.095)
        for j in range(N-19,N,2):
            x=lo+(j+.52)*pitch
            bpy.ops.mesh.primitive_cylinder_add(vertices=14,radius=.0042,depth=.00085,location=(x,y,top+.00017));o=bpy.context.object;o.name="Pier / flush screw";o.data.materials.append(nickel)


def daylight(scene):
    w=bpy.data.worlds.new("Maritime daylight");scene.world=w;w.use_nodes=True
    nt=w.node_tree;n=nt.nodes;l=nt.links;b=n.get("Background")
    hdr=Path(__file__).resolve().parents[1]/'asset/kloofendal_48d_partly_cloudy_puresky_2k.hdr'
    if not hdr.is_file():raise FileNotFoundError(hdr)
    tex=n.new('ShaderNodeTexEnvironment');tex.image=bpy.data.images.load(str(hdr))
    tc=n.new('ShaderNodeTexCoord');mapping=n.new('ShaderNodeMapping')
    mapping.inputs['Rotation'].default_value[2]=.94
    l.new(tc.outputs['Generated'],mapping.inputs['Vector']);l.new(mapping.outputs['Vector'],tex.inputs['Vector'])
    l.new(tex.outputs['Color'],b.inputs['Color']);b.inputs['Strength'].default_value=.50
    sun=bpy.data.lights.new("High overcast sun","SUN");sun.energy=1.1;sun.angle=.095;sun.color=(1.,.88,.73)
    o=bpy.data.objects.new(sun.name,sun);scene.collection.objects.link(o);o.rotation_euler=Vector((.53,.40,-.84)).to_track_quat('-Z','Y').to_euler()
    def area(name,pos,aim,power,size,tint):
        d=bpy.data.lights.new(name,'AREA');d.shape='DISK';d.size=size;d.energy=power;d.color=tint
        ob=bpy.data.objects.new(name,d);scene.collection.objects.link(ob);ob.location=pos;ob.rotation_euler=(Vector(aim)-ob.location).to_track_quat('-Z','Y').to_euler()
    area("Soft open-sky face",(1.1,-2.3,3.7),(-.4,0,.8),140.,2.4,(.77,.89,1.))
    area("Warm sea-side rim",(-2.2,.8,2.1),(-.4,0,.76),95.,1.55,(1.,.84,.65))
    area("Jewellery soft reflection",(.06,-.81,1.25),(0,0,.59),11.,.43,(.83,.92,1.))
