"""Add the missing end sections to the railing in the original 84-frame bow shot."""
from math import atan, atan2, cos, pi, sin, sqrt, tau
from pathlib import Path
import sys

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'v21/rail'))
from repair import hermite, sweep


def ring(obj, offset):
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices[offset:offset+5]]
    return sum(pts, Vector())/5, pts


def stem_return(obj, offset, other, label, collection):
    """Match the two surviving pentagonal sections right down to their end rings."""
    entry, first = ring(obj, offset)
    exit_, last = ring(obj, other)
    aft, _ = ring(obj, offset+5)
    grade = (aft.z-entry.z)/(aft.y-entry.y)
    slope = (aft.y-entry.y)/(aft.x-entry.x)
    intersection = entry.y-slope*entry.x
    radius = .075
    angle = atan(slope)
    center_y = intersection+radius*sqrt(1+slope*slope)
    tangent_x = radius*sin(angle)
    xy = []
    for j in range(19):
        x = entry.x+(tangent_x-entry.x)*j/18
        xy.append((x,intersection+slope*x))
    for j in range(1,36):
        theta = angle-2*angle*j/36
        xy.append((radius*sin(theta), center_y-radius*cos(theta)))
    for j in range(19):
        x = tangent_x+(entry.x-tangent_x)*j/18
        xy.append((-x,intersection+slope*x))
    points = [Vector((x,y,entry.z+grade*(y-entry.y))) for x,y in xy]
    points[0], points[-1] = entry, exit_
    profiles = []
    for i, p in enumerate(points):
        direction = (points[min(i+1,len(points)-1)]-points[max(0,i-1)]).normalized()
        side = direction.cross(Vector((0,0,1))).normalized()
        up = side.cross(direction)
        profiles.append((side,up))
    def phase(verts, center, basis):
        v = verts[0]-center
        return atan2(v.dot(basis[1]), v.dot(basis[0]))
    a0, a1 = phase(first,entry,profiles[0]), phase(last,exit_,profiles[-1])
    da = (a1-a0+pi/5) % (tau/5) - pi/5
    radius0 = (first[0]-entry).length
    verts = []
    for i, (p,(side,up)) in enumerate(zip(points,profiles)):
        mix = i/(len(points)-1)
        turn = a0+da*mix*mix*(3-2*mix)
        for j in range(5):
            a = turn+tau*j/5
            v = p+radius0*(cos(a)*side+sin(a)*up)
            if i == 0 or i == len(points)-1:
                v = min(first if i==0 else last, key=lambda q:(v-q).length)
            verts.append(v)
    faces = [(k+j,k+5+j,k+5+(j+1)%5,k+(j+1)%5) for k in range(0,len(verts)-5,5) for j in range(5)]
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(obj.data.materials[0])
    mesh.update()
    rail = bpy.data.objects.new(label, mesh)
    collection.objects.link(rail)
    return center_y-radius,entry.z+grade*(center_y-radius-entry.y)


def nose_cap(collection, name, center, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=20, radius=radius*1.004, location=center)
    cap = bpy.context.object
    cap.name = name
    for owner in list(cap.users_collection):
        owner.objects.unlink(cap)
    collection.objects.link(cap)
    cap.data.materials.append(mat)
    for f in cap.data.polygons:
        f.use_smooth = True


def profile(y):
    if y < 3.3:
        half = hermite(y,2.14,3.3,2,2.34,1/1.42,.065)
    else:
        half = hermite(y,3.3,8.3,2.34,2.76,.065,.6325/2.2)
    foot = hermite(y,2.14,8.3,0,-1.2012366,0,-.2479347/2.2)
    return half,foot


def add_rails(scene):
    col = bpy.data.collections.new('Bow | added rail sections')
    scene.collection.children.link(col)
    teak = bpy.data.materials['Polished golden teak handrail']
    white = bpy.data.materials['Hull-side white painted steel']
    bright = scene.objects['Brightwork']
    steel = scene.objects['Painted rail stanchions']
    stem_y,high = stem_return(bright,0,500,'Bow return | original timber cap',col)
    for i,tag in [(0,'lower'), (10,'upper')]:
        stem_return(steel,i,1600+i,'Bow return | original steel '+tag,col)
    # The return stands on the original forecastle at the stem.
    z = .0563+(stem_y+2.)*(-.1753-.0563)/1.805
    sweep('Bow return | stem stanchion', [(0,stem_y,z-.004),(0,stem_y,high)], [.021,.021], steel.data.materials[0],col,16)
    ys = [2.14+(8.3-2.14)*i/140 for i in range(141)]
    for tag,front,back,r0,r1,mat in [('cap',1.,1.03,.026,.05,teak),('lower',.29,.34,.011,.0285,white),
                                     ('middle',.59,.69,.011,.0285,white),('upper',.85,.87,.011,.016,white)]:
        nose_cap(col,'Inboard rail | nose '+tag,(0,-.7,front),r0,mat)
        for sign in (-1,1):
            pts,rad = [],[]
            for y in ys:
                x,foot = profile(y)
                u = (y-2.14)/(8.3-2.14)
                w = u*u*(3-2*u)
                pts.append((sign*x,y,foot+front+w*(back-front)))
                rad.append(r0+(r1-r0)*w)
            sweep(f'Inboard rail | {sign} aft {tag}',pts,rad,mat,col,24 if tag=='cap' else 16)
    for sign in (-1,1):
        for y,deck_x,deck_z in [(2.45,1.43,0.),(3.8,1.49,-.68),(5.25,1.93,-.85),(6.76,2.35,-1.03)]:
            x,foot = profile(y)
            # Posts meet the existing deck inboard through a short diagonal bracket.
            pts = [(sign*deck_x,y,deck_z-.008),(sign*x,y,foot+.16),(sign*x,y,foot+1.)]
            sweep(f'Inboard rail | {sign} aft stanchion {y}',pts,[.018]*3,white,col,16)
    scene.camera = scene.objects['Bow camera | phone']
    scene.camera.data.sensor_fit = 'HORIZONTAL'
    scene.render.resolution_x, scene.render.resolution_y = 1080,1350
    scene.frame_set(1)
    print('ADDED',len(col.objects),'rail parts from original end rings',flush=True)
    return col


if __name__ == '__main__':
    add_rails(bpy.context.scene)
    output = Path(sys.argv[sys.argv.index('--')+1]).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output),compress=True)
