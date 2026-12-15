"""Assemble the six silent release shots, then verify every decoded picture and timestamp."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def media_tool(name, explicit):
    """Select a compatible FFmpeg suite even if an older copy comes first on PATH."""
    candidates = ([shutil.which(explicit)] if explicit else
                  [shutil.which(name, path=folder) for folder in os.get_exec_path() if folder])
    for tool in dict.fromkeys(candidates):
        if tool:
            version = subprocess.run([tool, '-version'], capture_output=True, text=True, check=True)
            major = re.search(r'libavcodec\s+(\d+)\.', version.stdout)
            if major and int(major.group(1)) >= 60:
                return tool
    raise ValueError(f'Install FFmpeg/ffprobe 6.1 or later or specify --{name} with its executable path.')


def sha256_file(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def picture_hashes(ffmpeg, movie):
    text = subprocess.check_output([ffmpeg, '-nostdin', '-v', 'error', '-i', str(movie),
        '-map', '0:V:0', '-an', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p',
        '-c:v', 'rawvideo', '-f', 'framehash', '-hash', 'sha256', '-'], text=True)
    return [line.rsplit(',', 1)[1].strip() for line in text.splitlines() if line and not line.startswith('#')]


def sequence_digest(frames):
    return hashlib.sha256(b''.join(bytes.fromhex(frame) for frame in frames)).hexdigest()


def check_result(ffmpeg, ffprobe, movie, shots, audio):
    def probe(*options):
        command = [ffprobe, '-v', 'error', *options, '-of', 'json', str(movie)]
        return json.loads(subprocess.check_output(command))
    streams = probe('-show_streams')['streams']
    expected_types = ['video', 'audio'] if audio else ['video']
    if [s['codec_type'] for s in streams] != expected_types:
        raise ValueError('Unexpected output tracks')
    video = streams[0]
    count = sum(shot['source_out_exclusive'] - shot['source_in'] for shot in shots)
    if (video['width'], video['height'], video['avg_frame_rate'], int(video['nb_frames'])) != (1080, 1350, '24/1', count):
        raise ValueError('Video dimensions, rate, or frame count changed')
    unit = Fraction(video['time_base'])
    packets = probe('-select_streams', 'V:0', '-show_packets', '-show_entries', 'packet=pts,duration')['packets']
    stamps = sorted(Fraction(int(pkt['pts'])) * unit for pkt in packets)
    if stamps != [Fraction(i, 24) for i in range(count)] or any(int(pkt['duration']) * unit != Fraction(1, 24) for pkt in packets):
        raise ValueError('The video timeline skips, duplicates, or shifts a frame')
    if audio:
        duration = float(streams[1]['duration'])
        if abs(duration - count / 24) > 0.002 or float(streams[1]['start_time']) != 0:
            raise ValueError('The audio timeline does not cover the complete movie')
    actual = picture_hashes(ffmpeg, movie)
    cursor = 0
    for shot in shots:
        length = shot['source_out_exclusive'] - shot['source_in']
        excerpt = actual[cursor:cursor+length]
        if (len(excerpt) != length or sequence_digest(excerpt) != shot['decoded_sequence_sha256'] or
                excerpt[0] != shot['first_frame_sha256'] or excerpt[-1] != shot['last_frame_sha256']):
            raise ValueError(f"Pictures differ from the release master in {shot['file']}")
        cursor += length
    if cursor != len(actual):
        raise ValueError('Unexpected pictures after the final cut')
    return len(actual), sequence_digest(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Path for a new MP4')
    parser.add_argument('--timeline', type=Path, default=HERE/'timeline.json')
    parser.add_argument('--audio', type=Path, help='Optional personal soundtrack starting at film time zero')
    parser.add_argument('--ffmpeg', help='Explicit FFmpeg executable (6.1 or later)')
    parser.add_argument('--ffprobe', help='Explicit ffprobe executable (6.1 or later)')
    args = parser.parse_args()
    args.ffmpeg = media_tool('ffmpeg', args.ffmpeg)
    args.ffprobe = media_tool('ffprobe', args.ffprobe)
    if args.output.exists():
        parser.error('Choose a new output filename')
    shots = json.loads(args.timeline.read_text(encoding='utf8'))['shots']
    if not shots:
        parser.error('The timeline has no shots')
    playlist = ['ffconcat version 1.0']
    count = 0
    for shot in shots:
        clip = (args.timeline.parent / shot['file']).resolve()
        if sha256_file(clip) != shot['file_sha256']:
            raise ValueError(f'File checksum differs from the manifest: {clip.name}')
        filename = clip.as_posix()
        if '\n' in filename or '\r' in filename:
            parser.error('A shot path contains a line break')
        filename = filename.replace("'", "'\\''")
        length = shot['source_out_exclusive'] - shot['source_in']
        playlist.extend([f"file 'file:{filename}'", f'duration {length / 24:.10f}'])
        count += length
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        cuts = work/'shots.ffconcat'
        cuts.write_text('\n'.join(playlist)+'\n', encoding='utf8')
        movie = work/'checked.mp4'
        cmd = [args.ffmpeg, '-nostdin', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(cuts)]
        if args.audio:
            cmd.extend(['-i', str(args.audio), '-map', '0:V:0', '-map', '1:a:0', '-af',
                f'asetpts=PTS-STARTPTS,apad,atrim=duration={count/24:.10f}',
                '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '320k'])
        else:
            cmd.extend(['-map', '0:V:0', '-an'])
        cmd.extend(['-c:v', 'copy', '-tag:v', 'avc3', '-bsf:v', 'setts=pts=PTS:dts=(N-2)*3750',
            '-video_track_timescale', '90000', '-map_metadata', '-1', '-map_chapters', '-1',
            '-movflags', '+faststart', str(movie)])
        subprocess.run(cmd, check=True)
        frames, digest = check_result(args.ffmpeg, args.ffprobe, movie, shots, args.audio)
        movie.replace(args.output)
    print(json.dumps(dict(output=str(args.output), shots=len(shots), frames=frames,
        fps=24, audio=bool(args.audio), decoded_sequence_sha256=digest), indent=2))


if __name__ == '__main__':
    main()
