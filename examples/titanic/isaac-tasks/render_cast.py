"""Render the native Isaac Sim RTX camera from the published USD and recorded PhysX motion."""
import argparse
import hashlib
import json
from pathlib import Path


def shoot(app, args):
    import carb
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image

    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(args.stage.resolve())):
        raise RuntimeError("Could not open "+args.stage.name)
    app.update()
    stage=ctx.get_stage()
    end=int(round(stage.GetEndTimeCode()))
    frames=list(range(1,end+1)) if args.frames=="all" else [int(v) for v in args.frames.split(",")]
    if end and any(f<1 or f>end for f in frames):
        raise ValueError(f"Stage frames are 1 to {end}")
    tl=omni.timeline.get_timeline_interface()
    cfg=carb.settings.get_settings()
    cfg.set("/rtx/rendermode","PathTracing")
    cfg.set("/rtx/pathtracing/spp", max(1,min(8,args.samples)))
    cfg.set("/rtx/pathtracing/totalSpp",args.samples)
    product=rep.create.render_product("/World/Camera",(args.width,args.height))
    rgb=rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    try:
        for f in frames:
            tl.set_current_time(f/24.)
            tl.commit()
            app.update()
            rep.orchestrator.step(rt_subframes=max(3,(args.samples+7)//8+2),pause_timeline=True,delta_time=0.)
            pixels=np.asarray(rgb.get_data())[:,:,:3].copy()
            if pixels.shape!=(args.height,args.width,3) or pixels.std()<2:
                raise RuntimeError(f"No useful RTX pixels at frame {f}")
            img=args.out/f"cast_{f:04d}.png"
            Image.fromarray(pixels).save(img)
            records.append({"frame":f,"rgb_sha256":hashlib.sha256(pixels.tobytes()).hexdigest()})
        (args.out/"render.json").write_text(json.dumps({"renderer":"Isaac Sim 5.1 RTX PathTracing",
            "fps":24,"width":args.width,"height":args.height,"samples":args.samples,"records":records},indent=2)+"\n")
        print("Rendered",len(records),"RTX frames.",flush=True)
    finally:
        rgb.detach(product)
        product.destroy()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--frames",default="1",help="Comma-separated frame numbers, or all")
    p.add_argument("--width",type=int,default=768)
    p.add_argument("--height",type=int,default=512)
    p.add_argument("--samples",type=int,default=32)
    args=p.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"renderer":"PathTracing","multi_gpu":False,"active_gpu":0})
    try:
        shoot(app,args)
    finally:
        app.close(wait_for_replicator=False)
