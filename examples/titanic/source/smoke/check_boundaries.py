"""Inspect native gas at the first two interior cells of all six domain faces."""
import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Quaternion
import numpy as np
import openvdb


HERE = Path(__file__).resolve().parent
TILE_X, TILE_Y = 16, 9
CUTOFF = 0.002
FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
CORNERS = np.array([[i,j,k] for i in (-.5,.5) for j in (-.5,.5) for k in (-.5,.5)])


def gates(blend):
    bpy.ops.wm.open_mainfile(filepath=str(blend.resolve()))
    results = {}
    for scene in bpy.data.scenes:
        camera = scene.camera
        if camera is None or not camera.parent or camera.parent.name != "RMS_Titanic":
            continue
        bpy.context.window.scene = scene
        scene.frame_set(1)
        dg = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(dg)
        if camera.constraints or camera.animation_data or camera.data.animation_data:
            raise ValueError("This check expects the published fixed ship-mounted camera rig")
        render = scene.render
        projection = camera.calc_matrix_camera(dg,x=render.resolution_x,y=render.resolution_y,
                scale_x=render.pixel_aspect_x,scale_y=render.pixel_aspect_y)
        results[scene.name] = np.asarray(projection) @ np.linalg.inv(np.asarray(camera.matrix_local))
    if not results:
        raise ValueError("No production smoke cameras found")
    return results


def visible_tiles(world,basis,values,camera):
    """Conservatively project the entire voxel footprint, with no depth-test occlusion."""
    tile = np.zeros((TILE_Y,TILE_X),np.float32)
    if not len(world):
        return tile, 0
    center = world @ camera[:,:3].T + camera[:,3]
    offsets = (CORNERS*basis) @ camera[:,:3].T
    points = center[:,None,:] + offsets
    front = (points[:,:,3] > 0).all(axis=1)
    crosses_eye = ~front & (points[:,:,3] > 0).any(axis=1)
    if np.any(crosses_eye):
        # Bound a cell spanning the eye plane conservatively, even for a new camera.
        tile.fill(values[crosses_eye].max())
    crossing_count = int(crosses_eye.sum())
    ndc = points[:,:,:3] / np.maximum(points[:,:,3:],1e-12)
    lo,hi = ndc.min(axis=1),ndc.max(axis=1)
    visible = front & (lo <= 1).all(axis=1) & (hi >= -1).all(axis=1)
    if not np.any(visible):
        return tile,crossing_count
    lo = np.clip(lo[visible],-1,1)
    hi = np.clip(hi[visible],-1,1)
    values = values[visible]
    nx = lambda x: np.clip(np.floor((x+1)*.5*TILE_X).astype(int),0,TILE_X-1)
    ny = lambda y: np.clip(np.floor((1-y)*.5*TILE_Y).astype(int),0,TILE_Y-1)
    left,right = nx(lo[:,0]),nx(hi[:,0])
    top,bottom = ny(hi[:,1]),ny(lo[:,1])
    for dy in range(int((bottom-top).max())+1):
        for dx in range(int((right-left).max())+1):
            ok = (left+dx <= right) & (top+dy <= bottom)
            np.maximum.at(tile,(top[ok]+dy,left[ok]+dx),values[ok])
    return tile,crossing_count+len(values)


def run(work,blend,motion_file,through=None):
    settings = json.loads((work/"settings.json").read_text())
    frame_count = settings["frames"] if through is None else through
    if not 1 <= frame_count <= settings["frames"]:
        raise ValueError("Requested last shot frame falls outside the bake")
    lo,hi = [np.array(settings[k]) for k in ("domain_min_m","domain_max_m")]
    views = gates(blend)
    with np.load(motion_file,allow_pickle=False) as f:
        xyz,quat = f["xyz_m"],f["quat_xyzw"]
    maxima = {f:{s:np.zeros((TILE_Y,TILE_X),np.float32) for s in views} for f in FACES}
    metric_names = ["peak","tracer_fraction","kept_tracer_fraction","kept_cells"]
    summary = {f:{"peak":0.,"peak_frame":None,"peak_world_m":None,"max_tracer_fraction":0.,
                  "frames_above_export_cutoff":0,"max_visible_peak":{s:0. for s in views},
                  "frames_with_visible_cells":{s:0 for s in views},
                  "minimum_distance_to_published_cell_m":None,"closest_frame":None} for f in FACES}
    rows = []
    for i in range(frame_count):
        f = i+1
        raw_frame = settings["warmup"]+f
        file = work/"cache/data"/f"fluid_data_{raw_frame:04d}.vdb"
        grid = openvdb.read(str(file),"density")
        shape = np.asarray(grid.metadata["file_base_resolution"])
        field = np.zeros(tuple(shape),np.float32)
        grid.copyToArray(field)
        total = field.sum(dtype=np.float64)
        cell = (hi-lo)/shape
        if total <= 0 or not np.isfinite(total):
            raise ValueError(f"Invalid amount of smoke, solver frame {raw_frame}")
        rot = np.asarray(Quaternion((quat[i,3],*quat[i,:3])).normalized().to_matrix())
        world_to_ship = np.eye(4)
        world_to_ship[:3,:3] = rot.T
        world_to_ship[:3,3] = -(rot.T @ xyz[i])
        film_gates = {name:gate @ world_to_ship for name,gate in views.items()}
        frame_data = {}
        published = field >= CUTOFF
        footprint = [np.flatnonzero(np.any(published,axis=tuple(i for i in (0,1,2) if i != axis)))
                     for axis in range(3)]
        for index,face in enumerate(FACES):
            axis,side = divmod(index,2)
            starts = np.zeros(3,int)
            starts[axis] = shape[axis]-3 if side else 1
            sl = [slice(None)]*3
            sl[axis] = slice(starts[axis],starts[axis]+2)
            slab = field[tuple(sl)]
            peak = float(slab.max())
            fraction = float(slab.sum(dtype=np.float64)/total)
            pos = np.argwhere(slab >= CUTOFF)
            weights = slab[tuple(pos.T)]
            world = lo + (pos+starts+.5)*cell
            peak_where = np.unravel_index(np.argmax(slab),slab.shape)
            peak_world = (lo + (np.asarray(peak_where)+starts+.5)*cell).tolist() if peak else None
            peak_visible = {}
            s = summary[face]
            coords = footprint[axis]
            if not len(coords):
                raise ValueError(f"Frame {f} would have no visible smoke after the export cutoff")
            pad_cells = shape[axis]-1-coords[-1] if side else coords[0]
            pad_m = float(pad_cells*cell[axis])
            if s["minimum_distance_to_published_cell_m"] is None or pad_m < s["minimum_distance_to_published_cell_m"]:
                s["minimum_distance_to_published_cell_m"],s["closest_frame"] = pad_m,f
            if peak > s["peak"]:
                s["peak"],s["peak_frame"],s["peak_world_m"] = peak,f,peak_world
            s["max_tracer_fraction"] = max(fraction,s["max_tracer_fraction"])
            s["frames_above_export_cutoff"] += int(bool(len(pos)))
            for name,gate in film_gates.items():
                tile,nvisible = visible_tiles(world,cell,weights,gate)
                np.maximum(maxima[face][name],tile,out=maxima[face][name])
                v = float(tile.max())
                peak_visible[name] = [v,nvisible]
                s["max_visible_peak"][name] = max(v,s["max_visible_peak"][name])
                s["frames_with_visible_cells"][name] += int(nvisible>0)
            frame_data[face] = {"slab":[peak,fraction,float(weights.sum(dtype=np.float64)/total),len(pos)],
                                "peak_world_m":peak_world,"distance_to_published_cell_m":pad_m,"views":peak_visible}
        rows.append(frame_data)
    for face in FACES:
        summary[face]["screen_tiles_max_density"] = {s:a.tolist() for s,a in maxima[face].items()}
    return {"frames":len(rows),"warmup":settings["warmup"],"domain_min_m":lo.tolist(),"domain_max_m":hi.tolist(),
            "base_resolution":shape.tolist(),"export_cutoff":CUTOFF,"tile_columns_rows":[TILE_X,TILE_Y],
            "slab_fields":metric_names,"view_fields":["peak_visible_density","visible_kept_voxel_count"],
            "interpretation":[
                "Frame rows start at shot frame 1. Per face, the slab includes native indices 1 and 2 from that face, omitting the outer ghost layer.",
                "Tracer fractions divide the summed native scalar on the face slab by the native total for the frame. Face slabs overlap at edges; do not sum face fractions.",
                "Peak_world_m is the inertial world voxel centre. Only concentrations >= 0.002 survive optical export.",
                "Distance to published cell is the minimum distance in metres from the domain wall to the outer face of an exported voxel, irrespective of camera visibility.",
                "Each map is the maximum published concentration of boundary-cell footprints that intersect a 16x9 camera tile, over all frames, with the first row at the top. No occluder depth test is applied, so camera overlap is a conservative bound.",
                "x_max is the nominal downstream outlet in the +X wake direction. An in-frame concentration here still needs a visual check; other faces are separately reported."
            ],"summary":summary,"per_frame":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",required=True,type=Path,help="Native bake with settings.json and cache/data")
    parser.add_argument("--scene",type=Path,default=HERE/"Ship_Exhaust.blend")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--through",type=int,help="Inspect only the first N shot frames of an in-progress bake")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    result = run(args.work,args.scene,HERE.parent/"scenes/Ship/ship-motion.npz",args.through)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf8")
    for face,s in result["summary"].items():
        print(face,"peak",s["peak"],"fraction",s["max_tracer_fraction"],"projected",s["max_visible_peak"])
