"""Encode Isaac's RGB frames in order and make a three-frame comparison image."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageOps


def main(frames, out, ffmpeg):
    log=json.loads((frames/"render.json").read_text())
    records=log["records"]
    expected=list(range(1,85))
    if [r["frame"] for r in records]!=expected:
        raise ValueError("Expected one continuous 84-frame RTX render")
    for row in records:
        with Image.open(frames/f"cast_{row['frame']:04d}.png") as im:
            if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()!=row["rgb_sha256"]:
                raise ValueError(f"Changed RTX exposure at frame {row['frame']}")
    out.mkdir(parents=True,exist_ok=True)
    video=out/"Bow_Cast_RTX.mp4"
    subprocess.run([ffmpeg,"-nostdin","-n","-v","error","-framerate","24","-start_number","1",
                    "-i",str(frames/"cast_%04d.png"),"-frames:v","84","-c:v","libx264","-crf","16",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(video)],check=True)
    sheet=Image.new("RGB",(3*512+2*4,342),(32,25,26))
    for i,f in enumerate((1,27,84)):
        with Image.open(frames/f"cast_{f:04d}.png") as im:
            sheet.paste(ImageOps.fit(im,(512,342),method=Image.Resampling.LANCZOS),(i*516,0))
    sheet.save(out/"Bow_Cast_Triptych.jpg",quality=92)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ffmpeg",default="ffmpeg")
    a=p.parse_args()
    main(a.frames,a.out,a.ffmpeg)
