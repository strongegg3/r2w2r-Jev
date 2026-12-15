"""Package the reviewed v31 picture as silent, independently decodable sections."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE / "source/edit"))
from assemble import media_tool, picture_hashes, sequence_digest, sha256_file

SECTIONS = [
    ("liner", 0, 96), ("bow", 96, 180), ("handoff-and-release", 180, 349),
    ("splash", 349, 459), ("descent", 459, 533), ("contact-and-settling", 533, 677),
]
PICTURE_SHA256 = "e326c40c36997f8fc68fdd2f54fd98965a090bd57281807d316e6a69c6c671b9"
POSTER_SHA256 = "d96126d857c5c068a364f4a005e3193d33e536f7789e0ee1861747d5246f3fc0"


def prepare(source, destination, ffmpeg, ffprobe):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    expected = picture_hashes(ffmpeg, source)
    if len(expected) != 677 or sequence_digest(expected) != PICTURE_SHA256:
        raise ValueError("The input does not match the v31 review picture")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        result = Path(work) / "film"
        shots = result / "shots"
        shots.mkdir(parents=True)
        streams = json.loads(subprocess.check_output([ffprobe, "-v", "error", "-show_streams", "-of", "json", source]))["streams"]
        poster = next((s for s in streams if s["disposition"]["attached_pic"]), None)
        if poster is None:
            raise ValueError("Use the reviewed mobile export with its embedded poster")
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", source, "-map", f"0:{poster['index']}",
                        "-frames:v", "1", "-c:v", "copy", "-update", "1", result/"cover.jpg"], check=True)
        if sha256_file(result/"cover.jpg") != POSTER_SHA256:
            raise ValueError("The embedded poster differs from the review export")
        boundaries = ",".join(str(start) for _,start,_ in SECTIONS[1:])
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", source, "-map", "0:V:0",
                        "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                        "-c:v", "copy", "-f", "segment", "-segment_frames", boundaries,
                        "-reset_timestamps", "1", "-segment_format_options", "video_track_timescale=90000",
                        shots / "section-%02d.mp4"], check=True)
        rows = []
        for i,(name,first,stop) in enumerate(SECTIONS):
            clip = shots / f"{name}.mp4"
            (shots / f"section-{i:02d}.mp4").rename(clip)
            streams = json.loads(subprocess.check_output([ffprobe,"-v","error","-show_entries",
                               "stream=codec_type","-of","json",clip]))["streams"]
            frames = picture_hashes(ffmpeg, clip)
            if streams != [{"codec_type":"video"}] or frames != expected[first:stop]:
                raise ValueError(f"Track or frame verification failed for {name}")
            rows.append(dict(file=clip.relative_to(result).as_posix(), source_in=0,
                             source_out_exclusive=len(frames), timeline_start=first,
                             file_sha256=sha256_file(clip), decoded_sequence_sha256=sequence_digest(frames),
                             first_frame_sha256=frames[0], last_frame_sha256=frames[-1]))
        manifest = dict(width=1080, height=1350, fps=24, frames=677, audio=False,
                        decoded_sequence_sha256=PICTURE_SHA256, shots=rows)
        (result / "timeline.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        result.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review_movie", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--ffmpeg")
    p.add_argument("--ffprobe")
    a = p.parse_args()
    prepare(a.review_movie, a.destination, media_tool("ffmpeg", a.ffmpeg), media_tool("ffprobe", a.ffprobe))
