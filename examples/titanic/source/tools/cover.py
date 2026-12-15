"""Draw the two-line poster from a supplied shot, or attach a JPEG to an MP4."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont


WIDTH, HEIGHT, SCALE = 1080, 1350, 3
LINES = [('Astra机器人仿真', 91, 162), ('竟能做出泰坦尼克号？', 98, 275)]


def title_line(text, size, chinese, latin):
    han = ImageFont.truetype(str(chinese), size * SCALE)
    try:
        axes = han.get_variation_axes()
    except OSError:
        axes = []
    if axes:
        han.set_variation_by_axes([
            max(axis['minimum'], min(510, axis['maximum'])) if axis['name'] == b'Weight'
            else axis['default'] for axis in axes
        ])
    roman = ImageFont.truetype(str(latin), round(size * 1.20 * SCALE))
    strip = Image.new('L', (2 * WIDTH * SCALE, 220 * SCALE))
    contour = Image.new('L', strip.size)
    draw = ImageDraw.Draw(strip)
    outline = ImageDraw.Draw(contour)
    x = 20 * SCALE
    for run in re.findall(r'[A-Za-z]+|.', text):
        face = roman if run.isascii() else han
        position = (round(x), 140 * SCALE)
        draw.text(position, run, font=face, anchor='ls', fill=255)
        outline.text(position, run, font=face, anchor='ls', fill=255, stroke_width=6, stroke_fill=255)
        x += face.getlength(run) + (.06 * size * SCALE if run.isascii() else 1.5 * SCALE)
    bounds = contour.getbbox()
    return strip.crop(bounds), contour.crop(bounds)


def draw_poster(args):
    if args.frame < 0:
        raise ValueError('Frame index must be zero or greater')
    vf = (f'select=eq(n\\,{args.frame}),setpts=PTS-STARTPTS,'
          'scale=in_color_matrix=bt709:in_range=tv:out_range=full')
    frame = subprocess.check_output([args.ffmpeg, '-nostdin', '-v', 'error', '-i', str(args.movie),
        '-map', '0:V:0', '-an', '-vf', vf, '-frames:v', '1', '-fps_mode', 'passthrough',
        '-c:v', 'png', '-f', 'image2pipe', '-'])
    if not frame:
        raise ValueError(f'Movie ends before frame {args.frame}')
    background = Image.open(io.BytesIO(frame)).convert('RGB')
    if background.size != (WIDTH, HEIGHT):
        raise ValueError('Supply a portrait 1080 x 1350 BT.709 SDR source for this layout')
    mask = Image.new('L', (WIDTH * SCALE, HEIGHT * SCALE))
    edge = Image.new('L', mask.size)
    for text, size, center_y in LINES:
        line, contour = title_line(text, size, args.chinese, args.latin)
        if line.width > 1010 * SCALE:
            raise ValueError('The selected font exceeds the release title safe area')
        pos = ((mask.width-line.width)//2, center_y * SCALE - line.height//2)
        mask.paste(line, pos)
        edge.paste(contour, pos)
    mask = mask.resize(background.size, Image.Resampling.LANCZOS)
    edge = edge.resize(background.size, Image.Resampling.LANCZOS)
    shadow = Image.new('L', background.size)
    shadow.paste(edge, (0, 2))
    shadow = shadow.filter(ImageFilter.GaussianBlur(2.4)).point(lambda a: round(a * .49))
    result = Image.composite(Image.new('RGB', background.size, '#27191b'), background, shadow)
    result = Image.composite(Image.new('RGB', background.size, '#362328'), result, edge.point(lambda a: round(a * .88)))
    result = Image.composite(Image.new('RGB', background.size, '#fff0d5'), result, mask)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    with args.output.open('xb') as output:
        result.save(output, format='JPEG', quality=97, subsampling=0, optimize=True, icc_profile=profile)
    print(f'Created {args.output} from frame {args.frame}')


def tracks(probe, movie):
    def query(*options):
        command = [probe, '-v', 'error', *options, '-show_data_hash', 'sha256', '-of', 'json', str(movie)]
        return json.loads(subprocess.check_output(command))
    streams = [s for s in query('-show_streams')['streams'] if not s['disposition']['attached_pic']]
    if not any(s['codec_type'] == 'video' for s in streams):
        raise ValueError('Expected a timed video track')
    results = []
    for stream in streams:
        packets = query('-select_streams', str(stream['index']), '-show_packets', '-show_entries',
                        'packet=pts,dts,duration,data_hash,side_data_list')['packets']
        results.append((stream, packets))
    return results


def attach(args):
    from mutagen.mp4 import MP4, MP4Cover
    data = args.jpeg.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if im.format != 'JPEG':
            raise ValueError('Cover must be a JPEG')
        im.verify()
    original = tracks(args.ffprobe, args.movie)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        checked = Path(tmp) / 'checked.mp4'
        shutil.copyfile(args.movie, checked)
        movie = MP4(checked)
        movie['covr'] = [MP4Cover(data, imageformat=MP4Cover.FORMAT_JPEG)]
        movie.save()
        if list(map(bytes, MP4(checked)['covr'])) != [data] or tracks(args.ffprobe, checked) != original:
            raise ValueError('Cover, timed track parameters, or packet verification failed')
        checked.replace(args.output)
    print(json.dumps(dict(output=str(args.output), cover_sha256=hashlib.sha256(data).hexdigest(),
        timed_tracks=[{'type': s['codec_type'], 'packets': len(p)} for s, p in original]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    poster = commands.add_parser('draw', help='Draw the portrait release artwork')
    poster.add_argument('movie', type=Path)
    poster.add_argument('output', type=Path)
    poster.add_argument('--chinese', required=True, type=Path)
    poster.add_argument('--latin', required=True, type=Path)
    poster.add_argument('--frame', default=144, type=int)
    poster.add_argument('--ffmpeg', default='ffmpeg')
    embed = commands.add_parser('embed', help='Set covr on a copy and verify every timed packet')
    embed.add_argument('movie', type=Path)
    embed.add_argument('jpeg', type=Path)
    embed.add_argument('output', type=Path)
    embed.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Choose a new output filename: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'draw':
        draw_poster(args)
    else:
        attach(args)


if __name__ == '__main__':
    main()
