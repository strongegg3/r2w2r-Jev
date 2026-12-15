"""Continue the camera set's four bow rails into the full ship's forecastle rail."""
from math import cos, sin, sqrt, pi
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector


JOIN_Y = 8.30
STEM_RADIUS = .068
V_SLOPE = 1.42
STEM_CENTER = -.7 + STEM_RADIUS*sqrt(1+V_SLOPE**2)
STEM_Y = STEM_CENTER - STEM_RADIUS
TANGENT_Y = STEM_CENTER - STEM_RADIUS/sqrt(1+V_SLOPE**2)
JOIN_FOOT = -1.2012366


def hermite(x, a, b, va, vb, da, db):
    t = (x-a)/(b-a)
    return ((2*t**3-3*t*t+1)*va + (t**3-2*t*t+t)*(b-a)*da
            + (-2*t**3+3*t*t)*vb + (t**3-t*t)*(b-a)*db)


def rail_profile(y):
    """Half-width of the rail centerline and level of its supporting deck, in metres."""
    if y <= TANGENT_Y:
        width = sqrt(max(0., STEM_RADIUS**2 - (y-STEM_CENTER)**2))
    elif y < .44:
        width = (y+.7)/V_SLOPE
    elif y < 3.45:
        width = hermite(y,.44,3.45,1.14/V_SLOPE,1.94,1/V_SLOPE,.19)
    elif y < JOIN_Y:
        width = hermite(y,3.45,JOIN_Y,1.94,2.76,.19,.6325/2.2)
    else:
        width = 2.76 + (y-JOIN_Y)*(.6325/2.2)
    if y <= .75:
        foot = 0.
    elif y <= JOIN_Y:
        foot = hermite(y,.75,JOIN_Y,0.,JOIN_FOOT,0.,-.2479347/2.2)
    else:
        foot = JOIN_FOOT - (y-JOIN_Y)*(.2479347/2.2)
    return width,foot


def blend(y):
    u = min(1.,max(0.,(y-.75)/(JOIN_Y-.75)))
    return u*u*(3-2*u)


def stations():
    # Equally spaced through the circular stem, then along the faired flank.
    import math
    tangent_angle = math.atan(V_SLOPE)
    half = [STEM_CENTER - STEM_RADIUS*cos(tangent_angle*i/14) for i in range(15)]
    flank = [TANGENT_Y + (JOIN_Y-TANGENT_Y)*i/170 for i in range(1,171)]
    return half + flank


def sweep(name,points,radii,mat,collection,sectors=20):
    points = [Vector(p) for p in points]
    verts,faces = [],[]
    for i,(point,r) in enumerate(zip(points,radii)):
        axis = (points[min(i+1,len(points)-1)]-points[max(i-1,0)]).normalized()
        vertical = Vector((0,0,1))
        side = axis.cross(vertical if abs(axis.z)<.94 else Vector((1,0,0))).normalized()
        up = axis.cross(side)
        for j in range(sectors):
            a = 2*pi*j/sectors
            verts.append(point+r*(cos(a)*side+sin(a)*up))
        if i:
            prev = (i-1)*sectors
            faces.extend((prev+j, prev+(j+1)%sectors, prev+sectors+(j+1)%sectors, prev+sectors+j)
                         for j in range(sectors))
    faces.extend([tuple(reversed(range(sectors))),tuple(range(len(verts)-sectors,len(verts)))])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.materials.append(mat)
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = len(p.vertices)==4
    ob = bpy.data.objects.new(name,mesh)
    collection.objects.link(ob)
    return ob


def trim_exterior(obj, expected):
    """Remove the two old bays on each flank up to their actual common station."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    seen,drop = set(),[]
    count = 0
    for seed in bm.verts:
        if seed in seen:
            continue
        group, stack = [],[seed]
        seen.add(seed)
        while stack:
            v = stack.pop()
            group.append(v)
            for edge in v.link_edges:
                other = edge.other_vert(v)
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        world = obj.matrix_world @ (sum((v.co for v in group),Vector())/len(group))
        if 3.7 < world.y < JOIN_Y-.2 and abs(world.x)<3.5 and -1.3<world.z<.75:
            drop.extend(group)
            count += 1
    if count != expected:
        bm.free()
        raise ValueError(f'Unexpected aft rail topology on {obj.name}: {count} sections')
    bmesh.ops.delete(bm,geom=drop,context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def repair(scene):
    name = 'Forecastle | continuous bow rails'
    if bpy.data.collections.get(name):
        raise ValueError('Bow has already been joined')
    col = bpy.data.collections.new(name)
    scene.collection.children.link(col)
    teak = bpy.data.materials['Polished golden teak handrail']
    white = bpy.data.materials['Hull-side white painted steel']
    old = ('Swept handrail','Aft-raked metal rail','Painted rail stanchion')
    for obj in scene.objects:
        if obj.type=='CURVE' and obj.name.startswith(old):
            obj.hide_render = True
            obj.hide_viewport = True
    trim_exterior(scene.objects['Brightwork'],4)
    trim_exterior(scene.objects['Painted rail stanchions'],12)
    ys = stations()
    path = [(-1,y) for y in reversed(ys[1:])] + [(1,y) for y in ys]
    for label, front, aft, r0, r1, mat in (
            ('Swept handrail | continuous teak cap',1.,1.03,.026,.050,teak),
            ('Aft-raked metal rail | lower course',.29,.34,.011,.0285,white),
            ('Aft-raked metal rail | middle course',.59,.69,.011,.0285,white),
            ('Aft-raked metal rail | upper course',.85,.87,.011,.016,white)):
        points,radii = [],[]
        for side,y in path:
            width, foot = rail_profile(y)
            mix = blend(y)
            points.append((side*width,y,foot+front+(aft-front)*mix))
            radii.append(r0+(r1-r0)*mix)
        sweep(label,points,radii,mat,col,sectors=24 if mat==teak else 16)
    # The first original exterior stanchion at the splice carries all four courses.
    # Between that post and the stem, each turned foot seats into the margin plank.
    for s,y in [(0,STEM_Y)]+[(s,y) for y in (-.132,.436,1.004,1.71,2.51,3.45,4.48,5.62,6.88)
                              for s in (-1,1)]:
        width,foot = rail_profile(y)
        mix = blend(y)
        x = s*width
        top = foot+1.+.03*mix
        r = .016+.014*mix
        tag = f'{"Stem" if not s else "Port" if s<0 else "Starboard"} {y:.2f}'
        sweep('Painted rail stanchion. '+tag,[(x,y,foot-.007),(x,y,top)], [r,r],white,col,16)
        sweep('Painted rail stanchion. Socket '+tag,
              [(x,y,foot-.004),(x,y,foot+.006),(x,y,foot+.010),(x,y,foot+.020),(x,y,foot+.024)],
              [r+.017,r+.017,r+.014,r+.005,r],white,col,20)
    scene.frame_set(scene.frame_start)
    print('REPAIRED',len(col.objects),'rails, stanchions and sockets at native aft station',JOIN_Y,flush=True)
    return col


if __name__=='__main__':
    repair(bpy.context.scene)
    output = Path(sys.argv[sys.argv.index('--')+1]).resolve()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output),compress=True)
