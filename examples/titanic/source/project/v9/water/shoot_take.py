"""Shoot the registered exterior, native splash and underwater jewellery in one ocean scene."""
import argparse,json,sys,math,os
from pathlib import Path
import bpy,numpy as np
from mathutils import Matrix,Vector

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'v6/photo'))
import bridge_robot as exterior
sys.path.insert(0,str(ROOT/'v5/photo'))
import take

def ocean_height(x,y,t,level):
 r=np.hypot(x,y);fade=.015+.985*np.clip((r-.11)/.72,0,1)**2
 z=np.zeros_like(x)
 for a,w,kx,ky,u in ((.0125,1.18,4.6,2.7,1.3),(.011,.65,1.5,7.2,-.4),(.0067,1.13,7.8,5.9,.7),(.0029,1.7,13.5,-10.2,1.2),(.022,.84,1.4,2.5,.7)):
  z+=a*np.sin(kx*x+ky*y+w*t+u)
 return level+fade*z

def expanded_surface(mesh,level,clock,wet_tick):
 v=mesh['xyz_m'];tri=mesh['tri'][mesh['material_group']==0];v=v.copy()
 within=(np.abs(v[tri]) < [0.120,0.164,0.18]).all(axis=(1,2))
 tri=tri[within]
 edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
 keys=edges[:,0].astype(np.int64)*len(v)+edges[:,1]
 unique,num=np.unique(keys,return_counts=True);boundary=unique[num==1]
 idx=np.unique(np.r_[boundary//len(v),boundary%len(v)])
 ang=np.arctan2(v[idx,1],v[idx,0]);idx=idx[np.argsort(ang)]
 if len(idx)<16:raise RuntimeError('Open-ocean rim missing')
 x,y=v[:,0],v[:,1];norm=np.maximum(abs(x)/.120,abs(y)/.164)
 def smooth(t):
  t=np.clip(t,0,1);return t*t*(3-2*t)
 fade=smooth((norm-.72)/.26)
 hz=ocean_height(x,y,clock,level)
 # Register the calm measured water against the same far swell as the incoming shot.
 # Preserve the native crown, cavities and detached mesh at the interaction region.
 v[:,2]=v[:,2]*(1-fade)+hz*fade
 if wet_tick<18:
  w=smooth(wet_tick/18);v[:,2]=(1-w)*hz+w*v[:,2]
 used=np.unique(tri);lut=np.full(len(v),-1,int);lut[used]=np.arange(len(used));faces=[lut[tri]];pos=[v[used]]
 ring=v[idx].copy();rim=lut[idx];angle=np.arctan2(ring[:,1],ring[:,0])
 direction=np.stack([np.cos(angle),np.sin(angle)],axis=1);dist=np.linalg.norm(ring[:,:2],axis=1)
 offsets=np.r_[np.linspace(.008,.18,14),np.geomspace(.20,2.0,19),np.geomspace(2.2,1650.,50)]
 k=len(used)
 for dr in offsets:
  xy=direction*(dist+dr)[:,None]
  z=ocean_height(xy[:,0],xy[:,1],clock,level)
  pos.append(np.c_[xy,z].astype('f4'))
  ids=np.arange(len(rim))+k;rn=np.roll(rim,-1);bn=np.roll(ids,-1)
  faces.extend((np.stack([rim,ids,bn],axis=1),np.stack([rim,bn,rn],axis=1)))
  rim=ids;k+=len(ids)
 return np.concatenate(pos),np.concatenate(faces)

def underwater_stage(scene,level,floor,target):
 mat,sh=exterior.stage.principled('Fine Atlantic sand',(.27,.30,.29),.72)
 tree=mat.node_tree;n=tree.nodes;l=tree.links
 co=n.new('ShaderNodeTexCoord')
 noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=126.;noise.inputs['Detail'].default_value=3.
 l.new(co.outputs['Object'],noise.inputs['Vector'])
 colors=n.new('ShaderNodeValToRGB');ca=colors.color_ramp;ca.elements[0].position=.15;ca.elements[0].color=(.307,.335,.341,1.);ca.elements[1].position=.85;ca.elements[1].color=(.352,.369,.365,1.)
 l.new(noise.outputs['Fac'],colors.inputs[0]);l.new(colors.outputs['Color'],sh.inputs['Base Color'])
 fine=n.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=2050.;l.new(co.outputs['Object'],fine.inputs['Vector'])
 bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.00011;bump.inputs['Strength'].default_value=.07;l.new(fine.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],sh.inputs['Normal'])
 bpy.ops.mesh.primitive_plane_add(size=100,location=(0,0,floor-.00010));bed=bpy.context.object;bed.name='Sand at the measured PhysX contact plane';bed.data.materials.append(mat)
 # A single homogeneous water medium attenuates long horizontal sightlines;
 # it permits the real floor to emerge continuously as the lens approaches.
 bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,(level+floor-.12)/2))
 vol=bpy.context.object;vol.name='Coastal water scattering';vol.dimensions=(24.,24.,level-floor+.12)
 vm=bpy.data.materials.new('Seawater absorption and forward scattering');vm.use_nodes=True;nt=vm.node_tree
 nt.nodes.clear();out=nt.nodes.new('ShaderNodeOutputMaterial');ab=nt.nodes.new('ShaderNodeVolumeAbsorption');ab.inputs['Color'].default_value=(.23,.71,.80,1);ab.inputs['Density'].default_value=.56
 sc=nt.nodes.new('ShaderNodeVolumeScatter');sc.inputs['Color'].default_value=(.35,.69,.74,1);sc.inputs['Density'].default_value=.18;sc.inputs['Anisotropy'].default_value=.40
 add=nt.nodes.new('ShaderNodeAddShader');nt.links.new(ab.outputs[0],add.inputs[0]);nt.links.new(sc.outputs[0],add.inputs[1]);nt.links.new(add.outputs[0],out.inputs['Volume']);vol.data.materials.append(vm)
 # The large distant submerged cylindrical backing supplies faint depth-dependent
 # ocean radiance. It never appears above the measured free surface.
 bpy.ops.mesh.primitive_cylinder_add(vertices=96,radius=7.,depth=level-floor+1,location=(0,0,(level+floor-1)/2))
 wall=bpy.context.object;wall.name='Distant water radiance';wall.visible_shadow=False
 m=bpy.data.materials.new('Distant seawater gradient');m.use_nodes=True;nt=m.node_tree;nt.nodes.clear()
 co=nt.nodes.new('ShaderNodeTexCoord');z=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(co.outputs['Generated'],z.inputs[0]);r=nt.nodes.new('ShaderNodeValToRGB')
 for i,(u,c) in enumerate(((0.,(.014,.081,.115)),(.56,(.058,.22,.275)),(.82,(.16,.38,.40)),(1.,(.27,.49,.50)))):
  el=r.color_ramp.elements[i] if i<2 else r.color_ramp.elements.new(u);el.position=u;el.color=(*c,1)
 em=nt.nodes.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.83;o=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(z.outputs['Z'],r.inputs[0]);nt.links.new(r.outputs[0],em.inputs[0]);nt.links.new(em.outputs[0],o.inputs['Surface'])
 wall.data.materials.append(m)
 # The cylinder is open at its top, so surface rays reach the maritime sky.
 import bmesh
 bm=bmesh.new();bm.from_mesh(wall.data);bmesh.ops.delete(bm,geom=[f for f in bm.faces if len(f.verts)>5],context='FACES');bm.to_mesh(wall.data);bm.free()
 for name,eye,energy,size,color in [('Port blue submerged fill',(-.44,-.63,-.31),.58,.60,(.66,.90,1.)),('Pale overhead water glint',(.41,.30,-.19),1.02,.42,(.94,.97,1.))]:
  lamp=take.film.base.panel_light(name,eye,(0,.09,floor+.05),size,size*.65,energy,color);lamp.data.shape='ELLIPSE'

 for name,off,energy,w,h,color in [('Pearl overhead diffuser',(-.02,-.08,.33),2.30,.33,.25,(.95,.98,1.)),('Silver chain edge',(.04,.19,.14),.55,.027,.25,(1.,.98,.94)),('Azure facet card',(-.13,-.10,.16),.48,.055,.25,(.74,.87,1.))]:
  lp=take.film.base.panel_light(name,target+np.array(off),target,w,h,energy,color);lp.data.shape='ELLIPSE'
 for name,off,w,h,power in [('Long white facet reflection',(.10,-.09,.24),.052,.27,1.38),('Narrow white facet reflection',(-.11,.20,.18),.029,.24,1.20),('Navy facet reflection',(.20,-.08,.29),.34,.27,.022)]:
  bpy.ops.mesh.primitive_plane_add(size=1,location=target+np.array(off));card=bpy.context.object;card.name=name;card.scale=(w,h,1);card.rotation_euler=(Vector(target)-card.location).to_track_quat('Z','Y').to_euler()
  card.visible_camera=False;card.visible_shadow=False;card.visible_diffuse=False;card.visible_transmission=False;card.visible_volume_scatter=False
  cm=bpy.data.materials.new(name);cm.use_nodes=True;nt=cm.node_tree;nt.nodes.clear();em=nt.nodes.new('ShaderNodeEmission');em.inputs['Color'].default_value=(.91,.95,1,1);em.inputs['Strength'].default_value=power;o=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(em.outputs[0],o.inputs['Surface']);card.data.materials.append(cm)

def main(a):
 sc=bpy.context.scene;plan=json.loads(a.plan.read_text());poses=take.read(a.plan.with_suffix('.npz'))
 cache=take.read(ROOT/plan['motion_cache']);level=float(cache['water_z_m']);floor=float(cache['floor_z_m'])
 air=take.read(ROOT/'v6/physics/palm-inward-hero/air-motion.npz');robe=take.read(ROOT/'v6/physics/palm-inward-hero/sharpa_robot_integrated.npz')
 objects=[bpy.data.objects[str(n)] for n in cache['names']];keep=set(objects)
 for o in objects:keep.update(o.children_recursive)
 for o in list(sc.objects):
  if o.animation_data:o.animation_data_clear()
  o.hide_render=o not in keep
 rig=exterior.robot_assets()
 joints=[rig[str(n)] for n in robe['link_names']]
 exterior.film.configure(sc,a);sc.cycles.max_bounces=12;sc.cycles.transmission_bounces=9;sc.cycles.glossy_bounces=6;sc.cycles.volume_bounces=1
 sc.cycles.adaptive_threshold=.033;sc.cycles.seed=417
 clock0=1108/480;original_ocean=exterior.stage.water(level);ocean=bpy.data.objects['Sea | small wind ripples'];marine=ocean.data.materials[0];ocean.hide_render=True
 exterior.stage.daylight(sc);T=air['registered_from_native_world'];bas=robe['link_world_m'][0,list(robe['link_names']).index('vega_1p_base'),:3,3];b=(bas-T[:3,3])@T[:3,:3]
 prev=set(sc.objects);exterior.stage.deck(min(b[0]+.35,-.095),b[1]+.04,.08102661371231079)
 for o in set(sc.objects)-prev:o.matrix_world=Matrix(T.tolist())@o.matrix_world
 underwater_stage(sc,level,floor,cache['xyz_m'][-1,0])
 impact=np.array([-.018,-.018,level])
 rim=take.film.base.panel_light('Native lifted water back rim',impact+[-.115,.218,.13],impact+[0,0,.014],.090,.016,.28,(1.,.979,.92));rim.data.shape='ELLIPSE'
 cross=take.film.base.panel_light('Native crown side rim',impact+[.095,-.21,.16],impact+[0,0,.012],.073,.013,.14,(.80,.93,1.));cross.data.shape='ELLIPSE'
 # Detached droplets and air cavities are rendered with measured water/air IOR.
 droplet=take.film.base.dielectric('Fresh lifted water, native droplet',1.333,.013)
 gasmat=take.film.base.dielectric('Air glints in submerged salt water',1.0003/1.333,.015)
 water=take.film.base.water_object('Measured contact patch continuously joined to open sea')
 gasobj=take.film.base.water_object('Measured refill and advected cavities');gv,gt=take.film.sphere_template()
 airgas=take.read(ROOT/'v9/water/gas-extended/subframes.npz');cam_obj=bpy.data.cameras.new('Continuous marine lens');cam=bpy.data.objects.new(cam_obj.name,cam_obj);sc.collection.objects.link(cam);sc.camera=cam
 cam_obj.sensor_fit='HORIZONTAL';cam_obj.sensor_width=36.;cam_obj.clip_start=.002;cam_obj.clip_end=1800.;cam_obj.dof.use_dof=False
 # Use the shared original optical water material above the sea; below, its interior
 # transmissive surface remains visible from inside and allows the sun to reach the sand.
 tree=marine.node_tree;mpr=tree.nodes.get('Principled BSDF')
 geo=tree.nodes.new('ShaderNodeNewGeometry');mix=tree.nodes.new('ShaderNodeMixShader');clear=tree.nodes.new('ShaderNodeBsdfGlass');clear.inputs['Color'].default_value=(.93,.983,.988,1.);clear.inputs['Roughness'].default_value=.014;clear.inputs['IOR'].default_value=1.333
 out=next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL')
 # Photographic marine daylight above, physically transmitting dielectric in the
 # close splash. The same near-field glass is used when the lens dives below it.
 geo_pos=geo.outputs['Position']
 dist=tree.nodes.new('ShaderNodeVectorMath');dist.operation='DISTANCE';dist.inputs[1].default_value=(-.018,-.018,level);tree.links.new(geo_pos,dist.inputs[0])
 band=tree.nodes.new('ShaderNodeMapRange');band.clamp=True;band.interpolation_type='SMOOTHERSTEP';tree.links.new(dist.outputs['Value'],band.inputs['Value']);band.inputs['From Min'].default_value=.09;band.inputs['From Max'].default_value=.31;band.inputs['To Min'].default_value=.995;band.inputs['To Max'].default_value=.0
 gain=tree.nodes.new('ShaderNodeMath');gain.operation='MULTIPLY';tree.links.new(band.outputs[0],gain.inputs[0]);gain.inputs[1].default_value=1.
 share=tree.nodes.new('ShaderNodeMath');share.operation='MAXIMUM';tree.links.new(gain.outputs[0],share.inputs[0])
 light=tree.nodes.new('ShaderNodeLightPath');mx=tree.nodes.new('ShaderNodeMath');mx.operation='MAXIMUM';tree.links.new(geo.outputs['Backfacing'],mx.inputs[0]);tree.links.new(light.outputs['Is Shadow Ray'],mx.inputs[1]);tree.links.new(mx.outputs[0],share.inputs[1]);tree.links.new(share.outputs[0],mix.inputs[0]);tree.links.new(mpr.outputs[0],mix.inputs[1]);tree.links.new(clear.outputs[0],mix.inputs[2]);tree.links.new(mix.outputs[0],out.inputs['Surface'])
 # A centred dome port lets the interface travel across the lens. Rays traversing
 # its air pocket encounter the real unmodified water outside the front hemisphere.
 camera_data=tree.nodes.new('ShaderNodeCameraData')
 port=tree.nodes.new('ShaderNodeMapRange');port.clamp=True;port.interpolation_type='SMOOTHERSTEP'
 meniscus=tree.nodes.new('ShaderNodeTexNoise');meniscus.inputs['Scale'].default_value=158.;meniscus.inputs['Detail'].default_value=2.;tree.links.new(geo_pos,meniscus.inputs['Vector'])
 ripple=tree.nodes.new('ShaderNodeMath');ripple.operation='MULTIPLY';ripple.inputs[1].default_value=.0026;tree.links.new(meniscus.outputs['Fac'],ripple.inputs[0])
 dp=tree.nodes.new('ShaderNodeMath');dp.operation='ADD';tree.links.new(camera_data.outputs['View Distance'],dp.inputs[0]);tree.links.new(ripple.outputs[0],dp.inputs[1])
 tree.links.new(dp.outputs[0],port.inputs['Value']);port.inputs['From Min'].default_value=.073;port.inputs['From Max'].default_value=.078
 port.inputs['To Min'].default_value=1;port.inputs['To Max'].default_value=0
 only_primary=tree.nodes.new('ShaderNodeMath');only_primary.operation='MULTIPLY';tree.links.new(port.outputs[0],only_primary.inputs[0]);tree.links.new(light.outputs['Is Camera Ray'],only_primary.inputs[1])
 transparent=tree.nodes.new('ShaderNodeBsdfTransparent');port_mix=tree.nodes.new('ShaderNodeMixShader');tree.links.new(only_primary.outputs[0],port_mix.inputs[0]);tree.links.new(mix.outputs[0],port_mix.inputs[1]);tree.links.new(transparent.outputs[0],port_mix.inputs[2]);tree.links.new(port_mix.outputs[0],out.inputs['Surface'])
 studio=[o for o in sc.objects if o.type=='LIGHT' and o.name in ['Port blue submerged fill','Pale overhead water glint','Pearl overhead diffuser','Silver chain edge','Azure facet card']]
 cards=[o for o in sc.objects if 'facet reflection' in o.name]
 base_energy={o.name:o.data.energy for o in studio}
 if a.optics_test=='no-air-rim':
  rim.hide_render=True;cross.hide_render=True
 if a.optics_test=='no-marine':
  sc.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.05
 if a.optics_test=='no-local':
  rim.hide_render=True;cross.hide_render=True
  for o in sc.objects:
   if o.type=='LIGHT' and o.data.type=='AREA':o.hide_render=True
  for o in cards:o.hide_render=True
 marine_lamps=[o for o in sc.objects if o.type=='LIGHT' and o.name in ('Soft open-sky face','Warm sea-side rim','Jewellery soft reflection')]
 marine_energy={o.name:o.data.energy for o in marine_lamps}
 if a.optics_test in ('linked','airfall','one','final','column'):
  receiver=bpy.data.collections.new('Deck, robot and jewellery softbox receivers')
  product=set(keep)
  for ob in joints:product.add(ob);product.update(ob.children_recursive)
  product.update([o for o in sc.objects if o.name.startswith('Pier')])
  for ob in product:
   if ob.type in ('MESH','CURVE','SURFACE'):receiver.objects.link(ob)
  if a.optics_test=='linked':
   for ob in marine_lamps:ob.light_linking.receiver_collection=receiver
  if a.optics_test=='one':
   for ob in marine_lamps:
    if ob.name!='Jewellery soft reflection':ob.light_linking.receiver_collection=receiver
 if a.optics_test in ('final','column'):
  # Keep the large original hero softboxes on the necklace as the macro port
  # submerges, without projecting a rectangular emitter across the free surface.
  twins=[]
  for light_ob in marine_lamps:
   dat=light_ob.data.copy();twin=bpy.data.objects.new(light_ob.name+' submerged receiver',dat)
   sc.collection.objects.link(twin);twin.matrix_world=light_ob.matrix_world.copy();twin.light_linking.receiver_collection=receiver
   twins.append(twin)
  jewel_recv=bpy.data.collections.new('Submerged CAD receiving fill')
  for ob in keep:
   if ob.type in ('MESH','CURVE','SURFACE'):jewel_recv.objects.link(ob)
  extra=take.film.base.panel_light('Distributed water jewel fill',(.28,.34,-.012),(-.025,.08,-.22),.51,.42,1.25,(.72,.90,1.));extra.data.shape='ELLIPSE';extra.light_linking.receiver_collection=jewel_recv
  seabed_recv=bpy.data.collections.new('Sea light diffuse sand receiver')
  seabed_recv.objects.link(bpy.data.objects['Sand at the measured PhysX contact plane'])
  sea_fill=take.film.base.panel_light('Distributed light on distant seabed',(0,.22,-.056),(0,.16,floor),2.6,2.2,8.0,(.66,.91,.98));sea_fill.data.shape='ELLIPSE';sea_fill.light_linking.receiver_collection=seabed_recv
 if a.optics_test in ('column','final'):
  strips=[]
  for nn,eye,aim,w,h,power,c in [('Filtered skylight on descending silver',(-.28,.015,-.40),(-.04,.12,-.42),.13,.57,1.75,(.85,.96,1.)),('Water-column facet strip',(.21,.28,-.30),(-.045,.12,-.43),.055,.46,1.3,(.73,.90,1.))]:
   lamp=take.film.base.panel_light(nn,eye,aim,w,h,power,c);lamp.data.shape='ELLIPSE';lamp.light_linking.receiver_collection=jewel_recv;strips.append((lamp,power))
 selected={v for s in a.frames.split(',') for v in (range(int(s.split(':')[0]),int(s.split(':')[1])+1) if ':' in s else [int(s)])}
 a.out.mkdir(exist_ok=True,parents=True);last_field=-1
 for j,r in enumerate(plan['records']):
  n=r['frame'];tick=r['tick480']
  if n not in selected:continue
  path=a.out/f'frame_{n:04d}.png'
  if path.exists():continue
  clock=clock0+tick/480;phase=np.clip(tick/22,0,1);gain.inputs[1].default_value=phase*phase*(3-2*phase);wet=min(312,int(round(tick)))
  for ob,mat in zip(joints,robe['link_world_m'][min(1108+int(tick),len(robe['link_world_m'])-1)]):ob.matrix_world=Matrix(mat.tolist())
  # Restrict the near-bed reflection studio to its photographed region. Above it
  # the entry is lit by the physically matched maritime environment and port.
  d=np.clip((-poses['xyz_m'][j,0,2]-.37)/.27,0,1);d=d*d*(3-2*d)
  if a.optics_test in ('final','column'):
   lum=np.clip((tick-41)/28,0,1);lum=lum*lum*(3-2*lum)
   for bright,target in zip(marine_lamps,twins):
    bright.data.energy=(1-lum)*marine_energy[bright.name]
    target.data.energy=lum*marine_energy[bright.name]
   extra.data.energy=1.45*lum*(1-.90*d)
   sea_fill.data.energy=8.0*lum*(1-.90*d)
  if a.optics_test in ('column','final'):
   depth=-poses['xyz_m'][j,0,2]
   start=np.clip((depth-.202)/.115,0,1);end=np.clip((depth-.52)/.19,0,1)
   brightness=start*start*(3-2*start)*(1-end*end*(3-2*end))
   for lamp,power in strips:lamp.data.energy=power*brightness
  if a.optics_test in ('staged','linked','airfall','one','final','column'):
   if a.optics_test=='airfall':
    strength=1-.996*np.clip((tick-42)/28,0,1)**2*(3-2*np.clip((tick-42)/28,0,1))
    for ob in marine_lamps:ob.data.energy=marine_energy[ob.name]*strength
   for o in studio:o.data.energy=base_energy[o.name]*d
   for o in cards:o.hide_render=d<.01
  if wet!=last_field:
   field=Path(os.environ.get('R2S2R_WATER_SURFACES', HERE/'field/surface480'))
   mesh_path=field/f'frame_{wet:04d}.npz'
   mesh=take.read(mesh_path);v,tri=expanded_surface(mesh,level,clock,wet)
   # Free liquid completely above a connected near-surface patch is a genuine droplet.
   group=np.zeros(len(tri),np.uint8)
   if 37<=wet<=82:
    with open(HERE/'flight/trajectories.json') as fp:tr=json.load(fp)['tracks'][0]
    ss=next((s for s in tr['samples'] if s['tick']==wet and s.get('equivalent_radius_m') is not None),None)
    if ss:
     center=np.array(ss['xyz_m']);radius=ss['equivalent_radius_m'];c=v[tri].mean(axis=1);group[np.linalg.norm(c-center,axis=-1)<radius*1.7]=1
   take.film.base.replace_mesh(water,v,tri,[marine,droplet],group)
   original_ocean(clock);last_field=wet
  ids=list(airgas['offsets'][wet:wet+2]);sl=slice(*ids);count=ids[1]-ids[0];age=max(0,(tick-312)/480)
  gasobj.hide_render=count==0 or age>.60
  if not gasobj.hide_render:
   pos=airgas['xyz_m'][sl].copy();dim=airgas['axes_m'][sl].copy()
   if age:
    pos+=age*airgas['velocity_m_s'][sl];dim*=np.exp(-age/.25)
    ids=np.flatnonzero(pos[:,2]<level);pos=pos[ids];dim=dim[ids];directions=airgas['axis_dir_xyz'][sl][ids]
   else:directions=airgas['axis_dir_xyz'][sl]
   if len(pos):
    pts=take.film.rotated_shells(gv,dim,directions)+pos[:,None,:];ff=(np.arange(len(pos))[:,None,None]*len(gv)+gt).reshape(-1,3)
    take.film.base.replace_mesh(gasobj,pts.reshape(-1,3),ff,[gasmat])
   else:gasobj.hide_render=True
  take.film.base.position_jewellery(objects,poses['xyz_m'][j],poses['quat_xyzw'][j])
  cam.matrix_world=Matrix(r['camera_matrix_world']);cam.data.lens=r['lens_mm']
  bpy.context.view_layer.update();tmp=path.with_suffix('.partial.png');sc.render.filepath=str(tmp.resolve());bpy.ops.render.render(write_still=True);tmp.replace(path)
  print('CONTINUOUS OCEAN',n,tick,wet,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--frames',required=True);p.add_argument('--width',type=int,default=1080);p.add_argument('--height',type=int,default=1350);p.add_argument('--samples',type=int,default=44);p.add_argument('--cpu',action='store_true');p.add_argument('--optics-test',default='staged')
 main(p.parse_args(sys.argv[sys.argv.index('--')+1:]))

