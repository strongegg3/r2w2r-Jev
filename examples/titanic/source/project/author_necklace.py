"""Hand-built, metre-scale Blender asset for the Titanic necklace.

The archival Bowers / Walt Disney Archives front view informs the silhouette.
The Heritage studio-sanctioned replica supplies the 18-inch / 84-stone chain
reference. Hidden geometry, absolute pendant scale and optical properties are
reconstruction assumptions. Front faces -Y; the local chain tangent is +Z.
"""
import math

import bpy
import bmesh
from mathutils import Vector


MM = .001
CHAIN_LENGTH = 457.2  # mm, matches the documented 18-inch replica
LINK_COUNT = 84
BAIL_Z = 22.0
SILVER, CLEAR, BLUE, RECESS = range(4)
TAU = math.tau


def optical_materials():
    def material(name, color, metal, rough, transmission, ior):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (*color, 1)
        bs.inputs['Roughness'].default_value = rough
        bs.inputs['Metallic'].default_value = metal
        bs.inputs['IOR'].default_value = ior
        socket = bs.inputs.get('Transmission Weight') or bs.inputs.get('Transmission')
        socket.default_value = transmission
        m.diffuse_color = (*color, 1)
        m.metallic, m.roughness = metal, rough
        return m

    silver = material('J • Polished rhodium', (.87, .895, .93), 1., .126, 0., 1.48)
    clear = material('J • Colorless faceted stones', (.974, .984, 1.), 0., .021, .985, 2.18)
    blue = material('J • Deep indigo faceted solitaire', (.054, .112, .56), 0., .031, .97, 2.17)
    volume = blue.node_tree.nodes.new('ShaderNodeVolumeAbsorption')
    volume.name = 'Blue path-length absorption'
    volume.inputs['Color'].default_value = (.040, .10, .65, 1.)
    volume.inputs['Density'].default_value = 63.
    blue.node_tree.links.new(volume.outputs['Volume'], blue.node_tree.nodes.get('Material Output').inputs['Volume'])
    recessed = material('J • Satin gallery interior', (.55, .58, .64), 1., .255, 0., 1.48)
    return [silver, clear, blue, recessed]


class MeshParts:
    """Accumulate faceted stones and smooth, closed metalwork in millimetres."""
    def __init__(self):
        self.vertices, self.faces, self.slots, self.smooth = [], [], [], []

    def vert(self, p):
        self.vertices.append(tuple(v * MM for v in p))
        return len(self.vertices) - 1

    def face(self, vertices, material, smooth=False):
        self.faces.append(tuple(vertices))
        self.slots.append(material)
        self.smooth.append(smooth)

    def tube(self, points, radius, material=SILVER, closed=False, sides=8):
        points = [Vector(v) for v in points]
        rows = []
        normals = None
        for i, point in enumerate(points):
            p0 = points[i - 1] if i or closed else points[0]
            p1 = points[(i + 1) % len(points)] if i + 1 < len(points) or closed else point
            tangent = (p1 - p0).normalized()
            if closed or normals is None:
                basis = Vector((0, 1, 0)) if abs(tangent.y) < .83 else Vector((1, 0, 0))
            else:
                basis = normals
            normals = (basis - basis.dot(tangent) * tangent).normalized()
            second = tangent.cross(normals)
            rows.append([self.vert(point + radius * (math.cos(TAU * j / sides) * normals +
                                                      math.sin(TAU * j / sides) * second)) for j in range(sides)])
        for i in range(len(rows) if closed else len(rows) - 1):
            for j in range(sides):
                self.face((rows[i][j], rows[i][(j + 1) % sides], rows[(i + 1) % len(rows)][(j + 1) % sides],
                           rows[(i + 1) % len(rows)][j]), material, True)
        if not closed:
            self.face(rows[0][::-1], material)
            self.face(rows[-1], material)

    def bead(self, center, axes, material=SILVER, rings=6, sides=10):
        x, y, z = center
        ax, ay, az = axes
        low = self.vert((x, y - ay, z))
        high = self.vert((x, y + ay, z))
        rows = []
        for i in range(1, rings):
            latitude = -math.pi / 2 + math.pi * i / rings
            rows.append([self.vert((x + ax * math.cos(latitude) * math.cos(TAU * j / sides),
                                    y + ay * math.sin(latitude),
                                    z + az * math.cos(latitude) * math.sin(TAU * j / sides)))
                         for j in range(sides)])
        for j in range(sides):
            k = (j + 1) % sides
            self.face((low, rows[0][k], rows[0][j]), material, True)
            self.face((high, rows[-1][j], rows[-1][k]), material, True)
            for earlier, later in zip(rows, rows[1:]):
                self.face((earlier[j], earlier[k], later[k], later[j]), material, True)

    def mesh(self, name, materials):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        for material in materials:
            mesh.materials.append(material)
        for p, index, smooth in zip(mesh.polygons, self.slots, self.smooth):
            p.material_index, p.use_smooth = index, smooth
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        return mesh


def bezier(p0, p1, p2, p3, n=64):
    return [tuple((1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d
                  for a,b,c,d in zip(p0,p1,p2,p3)) for t in [j/n for j in range(n)]]


def sample(curve, count, shift=0.):
    import bisect
    p = [Vector(x) for x in curve]
    distances = [0.]
    for a, b in zip(p, p[1:] + p[:1]):
        distances.append(distances[-1] + (b-a).length)
    out = []
    for i in range(count):
        t = ((i + shift) % count) / count * distances[-1]
        j = min(len(p)-1, bisect.bisect_right(distances, t) - 1)
        out.append(tuple(p[j].lerp(p[(j+1) % len(p)], (t-distances[j])/(distances[j+1]-distances[j]))))
    return out


def heart():
    # The Disney Archives prop has almost level cushion shoulders and a rounded point.
    # A deep cleft makes the contour read as a conventional valentine pendant.
    segments = [((0, 14.86), (2.0, 14.86), (4.0, 15.24), (6.25, 14.88)),
                ((6.25, 14.88), (9.35, 14.45), (11.48, 13.45), (13.09, 11.89)),
                ((13.09, 11.89), (14.62, 10.37), (15.42, 8.70), (15.43, 6.56)),
                ((15.43, 6.56), (15.45, 3.65), (14.58, 1.28), (13.46, -.70)),
                ((13.46, -.70), (12.33, -3.03), (11.80, -4.83), (10.92, -6.72)),
                ((10.92, -6.72), (9.25, -9.64), (7.30, -11.81), (5.72, -13.18)),
                ((5.72, -13.18), (3.49, -15.18), (1.43, -16.25), (0, -16.25))]
    right = [p for a in segments for p in bezier(*a)] + [(0., -16.25)]
    return right + [(-x, z) for x, z in reversed(right[1:-1])]


def offset_curve(points, distance):
    out=[]
    for i,(x,z) in enumerate(points):
        a, b = points[i-1], points[(i+1) % len(points)]
        normal = Vector((b[1]-a[1], a[0]-b[0])).normalized()
        if normal.dot(Vector((x,z))) < 0:
            normal.negate()
        out.append((x+distance*normal.x, z+distance*normal.y))
    return out


def brilliant(part, outline, center, crown, depth, girdle, slot, table=.53):
    # Conventional table/star/bezel/upper-girdle topology. Every facet is flat shaded.
    c_x, c_y, c_z = center
    n = len(outline) // 2
    def at(p, scale, y):
        return part.vert((c_x + scale*p[0], c_y + y, c_z + scale*p[1]))
    upper = [at(p, 1., -.5*girdle) for p in outline]
    lower = [at(p, .996, .5*girdle) for p in outline]
    t = [at(outline[2*i], table, -crown) for i in range(n)]
    stars = [at(outline[2*i+1], .80, -crown*.53) for i in range(n)]
    pavilion = [at(outline[2*i+1], .36, depth*.62) for i in range(n)]
    tip = part.vert((c_x, c_y+depth, c_z))
    part.face(t, slot)
    for i in range(n):
        j = (i+1) % n
        a,b,c = 2*i,2*i+1,2*j
        part.face((t[i],t[j],stars[i]),slot)
        # Split kite to preserve flat facets on the asymmetric pear / shield cuts.
        part.face((t[i],stars[i],upper[a]),slot)
        part.face((t[i],upper[a],stars[i-1]),slot)
        part.face((stars[i],upper[a],upper[b]),slot)
        part.face((stars[i],upper[b],upper[c]),slot)
        for lo,hi in [(a,b),(b,c)]:
            part.face((upper[lo],lower[lo],lower[hi],upper[hi]),slot)
        part.face((lower[a],lower[b],pavilion[i]),slot)
        part.face((lower[b],lower[c],pavilion[i]),slot)
        part.face((lower[a],pavilion[i],tip),slot)
        part.face((lower[a],tip,pavilion[i-1]),slot)


def oval(n, rx, rz, form='round', theta=0.):
    out=[]
    for i in range(n):
        a = TAU*i/n + theta
        u, v = math.cos(a), math.sin(a)
        if form == 'marquise':
            u *= .58 + .42 * abs(u)
        elif form == 'pear':
            u *= (1. - .38*v) * (.89 + .11*abs(u))
        out.append((rx*u,rz*v))
    return out


def shield_solitaire(outline):
    # The archive stone shows a broad dark table and a handful of cobalt flashes.
    # The brilliant pavé cut gives too many small return highlights at this scale.
    stone = MeshParts()
    edge = sample(outline, 32)
    def vertex(i, scale, y, dx=0., dz=0.):
        x,z = edge[i % len(edge)]
        return stone.vert((x*scale+dx, y, z*scale+dz))
    upper = [vertex(i, 1., -.79) for i in range(32)]
    lower = [vertex(i, .996, -.31) for i in range(32)]
    table = [vertex(i*4, .63, -4.20, -.33, .36) for i in range(8)]
    stars = [vertex(i*4+2, .835, -2.43) for i in range(8)]
    pavilion = [vertex(i*4+2, .88, 1.04) for i in range(8)]
    culet = stone.vert((.42, 5.36, -.72))
    stone.face(table, BLUE)
    for i in range(8):
        j=(i+1)%8
        start=4*i
        stone.face((table[i],table[j],stars[i]),BLUE)
        stone.face((table[i],stars[i],upper[start]),BLUE)
        stone.face((table[i],upper[start],stars[i-1]),BLUE)
        # Eight broad pavilion planes continue from the cutlet toward the girdle.
        stone.face((pavilion[i-1],culet,pavilion[i]),BLUE)
        stone.face((pavilion[i-1],pavilion[i],lower[start]),BLUE)
        for k in range(4):
            a,b=(start+k)%32,(start+k+1)%32
            stone.face((stars[i],upper[a],upper[b]),BLUE)
            stone.face((upper[a],lower[a],lower[b],upper[b]),BLUE)
            stone.face((pavilion[i],lower[b],lower[a]),BLUE)
    return stone


def add_eye(part, center, rx, rz, wire, side=False):
    x,y,z = center
    ring = []
    for i in range(24):
        u, v = math.cos(TAU*i/24), math.sin(TAU*i/24)
        ring.append((x, y+u*rx, z+v*rz) if side else (x+u*rx, y, z+v*rz))
    part.tube(ring, wire, closed=True)


def build_pendant(materials):
    outline = heart()
    blue = shield_solitaire(outline)
    metal = MeshParts()
    base = sample(outline, 120)
    def rail(curve, y, radius, shade=SILVER):
        metal.tube([(x,y,z) for x,z in curve], radius, shade, closed=True, sides=9)
    rail(offset_curve(base, .12), -.18, .32)
    rail(offset_curve(base, 2.18), -.03, .32)
    rail([(x*.83,z*.83) for x,z in base], 3.15, .55, RECESS)
    rail([(x*.58,z*.60) for x,z in base], 4.94, .38)
    # Repeating open gallery arches keep the pavilion visible in rear and edge shots.
    for i in range(16):
        a=base[round(i*len(base)/16)%len(base)]
        b=base[round((i+.5)*len(base)/16)%len(base)]
        c=base[round((i+1)*len(base)/16)%len(base)]
        metal.tube([(a[0]*1.09,.1,a[1]*1.09),(a[0]*.97,1.4,a[1]*.97),
                    (b[0]*.83,3.15,b[1]*.83),(c[0]*.97,1.4,c[1]*.97),
                    (c[0]*1.09,.1,c[1]*1.09)], .29)
    for i in range(7):
        x,z=base[round((i+.34)*len(base)/7)%len(base)]
        metal.tube([(x*.6,4.94,z*.6),(x*.83,3.15,z*.83),(x*1.005,-.08,z*1.005),
                    (x*.973,-1.50,z*.973)], .33)
        metal.bead((x*.970,-1.52,z*.970),(.38,.31,.40))
    halo = MeshParts()
    halo_curve = offset_curve(base, 1.14)
    places = sample(halo_curve, 43, shift=.5)
    for i,(x,z) in enumerate(places):
        outline_chip = oval(16,.965,.965,theta=i*.169)
        brilliant(halo,outline_chip,(x,-.57,z),.43,.72,.06,CLEAR,table=.56)
    for i,(x,z) in enumerate(sample(halo_curve,43)):
        direction=Vector((x,z)).normalized()
        for offset in [-.62,.66]:
            metal.bead((x+direction.x*offset,-.64,z+direction.y*offset),(.20,.24,.20),rings=4,sides=7)
    # Lower jump ring enters a single clear-stone station at the fork of the chain.
    add_eye(metal, (0,.40,17.65),1.12,1.60,.36,side=True)
    add_eye(metal, (0,.05,18.65),1.30,1.72,.35)
    transition = oval(16,.91,1.04)
    metal.tube([(x,.08,18.18+z) for x,z in transition],.16,closed=True)
    brilliant(halo,transition,(0,-.22,18.18),.43,.67,.07,CLEAR,.55)
    add_eye(metal, (0,.36,21.36),1.46,1.49,.28)
    fork = oval(24,1.72,1.89,'pear')
    metal.tube([(x,.16,21.23+z) for x,z in fork],.23,closed=True)
    brilliant(halo, fork, (0,-.15,21.23), .74,1.13,.1,CLEAR,.57)
    return [('Solitaire',blue.mesh('Deep blue shield heart',materials)),
            ('Halo',halo.mesh('Graduated diamond halo and bail stone',materials)),
            ('Mount',metal.mesh('Open gallery, double rail, claws and jump rings',materials))]


def link_mesh(materials, form, reverse=False, clasp=False):
    part = MeshParts()
    rx,rz = {'round':(1.80,1.93),'marquise':(1.87,2.44),'pear':(1.77,2.37)}[form]
    direction = -1. if reverse else 1.
    def profile(n):
        return [(x,z*direction) for x,z in oval(n,rx,rz,form)]
    border=profile(40)
    brilliant(part,profile(16),(0,-.16,0),.64,1.17,.1,CLEAR,.56)
    for y, scale, rad, mat in [(-.07,1.035,.165,SILVER),(.91,.72,.16,RECESS)]:
        part.tube([(x*scale,y,z*scale) for x,z in border],rad,mat,closed=True)
    for i in [3,16,23,36]:
        x,z = border[i]
        part.tube([(x*.69,.91,z*.69),(x*1.01,.03,z*1.01),(x*.93,-.43,z*.93)],.115,sides=7)
        part.bead((x*.93,-.42,z*.93),(.15,.14,.15),rings=4,sides=7)
    for sign in [-1.,1.]:
        # A narrow hinge bridges the gap between settings and remains visible in profile.
        z = sign*(CHAIN_LENGTH/LINK_COUNT/2-.23)
        add_eye(part, (0,.46,z), .44, .46,.132,side=(sign<0))
        part.tube([(0,.38,sign*rz*.88),(0,.46,z)],.17)
    if clasp:
        part.tube([(-1.23,.87,-1.75),(-1.23,1.52,-.88),(1.05,1.52,.8),(1.05,.82,1.82)],.18)
        part.bead((1.42,.56,.05),(.33,.35,.54))
    return part.mesh('Individually set '+form+(' clasp' if clasp else '')+(' reverse' if reverse else ''),materials)


def closed_chain():
    half = [((0,0),(-13,19),(-39,69),(-56,102)),
            ((-56,102),(-69,129),(-74,141),(-68,151)),
            ((-68,151),(-61,163),(-34,164),(0,164))]
    left = [p for s in half for p in bezier(*s)] + [(0.,164.)]
    curve = left + [(-x,z) for x,z in reversed(left[1:-1])]
    path=[]
    for i,(x,z) in enumerate(curve):
        phase=TAU*i/len(curve)
        path.append(Vector((x, 1.35*math.sin(phase)**3 + .9*(1.-math.cos(phase)), z)))
    circumference = sum((a-b).length for a,b in zip(path,path[1:]+path[:1]))
    scale=CHAIN_LENGTH/circumference
    whole=[(p.x*scale, p.y*scale, p.z*scale+BAIL_Z) for p in path]
    return sample(whole, LINK_COUNT, shift=.5), sample(whole, LINK_COUNT)


def attach_mesh(label, mesh, root):
    ob = bpy.data.objects.new(label, mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root
    return ob


def empty(name):
    ob=bpy.data.objects.new(name,None)
    bpy.context.scene.collection.objects.link(ob)
    ob.empty_display_size=.0018
    return ob


def build_necklace():
    if bpy.data.objects.get('Pendant') or bpy.data.objects.get('Link_000'):
        raise ValueError('Necklace root already exists in this Blender file')
    materials=optical_materials()
    pendant=empty('Pendant')
    for label, mesh in build_pendant(materials):
        attach_mesh('Pendant_'+label,mesh,pendant)
    centers, anchors=closed_chain()
    links, prototypes=[],{}
    for i,center in enumerate(centers):
        # The archive has alternating round, pear and marquise settings, mirror-arranged
        # up the two sides of the necklace.
        order=min(i,LINK_COUNT-1-i)
        form=('marquise','round','pear','round','marquise','pear')[order%6]
        spec=(form, i >= LINK_COUNT/2 and form=='pear', i==41)
        if spec not in prototypes:
            prototypes[spec]=link_mesh(materials,*spec)
        ob=empty(f'Link_{i:03d}')
        ob.location=Vector(center)*MM
        tangent=(Vector(anchors[(i+1)%LINK_COUNT])-Vector(anchors[i])).normalized()
        # -Y faces the camera on both shoulders, minimal roll over the chain.
        xaxis=Vector((0,-1,0)).cross(tangent)*-1.
        xaxis.normalize()
        yaxis=tangent.cross(xaxis).normalized()
        from mathutils import Matrix
        ob.rotation_mode='QUATERNION'
        ob.rotation_quaternion=Matrix((xaxis,yaxis,tangent)).transposed().to_quaternion()
        attach_mesh(ob.name+'_Setting',prototypes[spec],ob)
        links.append(ob)
    bpy.context.view_layer.update()
    return dict(pendant=pendant, links=links, pitch_m=CHAIN_LENGTH*MM/LINK_COUNT,
                bail_m=[0.,0.,BAIL_Z*MM], pendant_attachment_local_m=[0.,0.,BAIL_Z*MM],
                centers_m=[[c*MM for c in p] for p in centers],
                joint_world_m=[[c*MM for c in p] for p in anchors],
                max_setting_width_m=.00415, setting_depth_m=.00235,
                pendant_gem_size_m=[.0309,.010,.0313], pendant_halo_size_m=[.0359,.010,.0363])
