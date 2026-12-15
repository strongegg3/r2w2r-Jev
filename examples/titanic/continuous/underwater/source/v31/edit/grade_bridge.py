"""Grade co-projected marine and studio exposures into the underwater lighting transition."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter


def grade_lut():
    # Shape the cyan midtones and blue reflections. Keep white jewelry highlights neutral.
    def silver_blue(r,g,b):
        luma=.2126*r+.7152*g+.0722*b
        shoulder=luma*(1-luma)
        target=luma + .37*shoulder*(2*luma-1) - .035*shoulder
        saturation=1+.085*(1-luma)
        return tuple(max(0.,min(1.,target+(v-luma)*saturation+tint*shoulder*(1-luma)))
                     for v,tint in zip((r,g,b),(-.024,.004,.040)))
    return ImageFilter.Color3DLUT.generate(33,silver_blue)


SIZE = (1080, 1350)
STUDIO_CUT = 547


def graded_frame(directory, frame, lut):
    path = directory / f'frame_{frame:04d}.png'
    with Image.open(path) as source:
        if source.size != SIZE:
            raise ValueError(f'{path} is {source.size}, expected {SIZE}')
        return np.asarray(source.convert('RGB').filter(lut))


def studio_grade(rgb, gain, frame):
    if frame >= STUDIO_CUT + 25:
        return rgb
    # Extend the original cut exposure backwards for a studio contribution before
    # f547. Its original 25-frame falloff and all subsequent exposure values hold.
    t = np.clip((frame - STUDIO_CUT) / 25., 0, 1)
    scaled_gain = gain * (1 - t*t*(3 - 2*t))
    x = rgb.astype('f4')
    weight = 4 * (x/255) * (1 - x/255)
    return np.rint(x + weight * scaled_gain).clip(0, 255).astype('u1')


def display_linear(codes):
    return np.where(codes <= .04045, codes / 12.92, ((codes + .055) / 1.055)**2.4)


def bridge(marine, studio, gain_file, output, first, last, blend_start, blend_end):
    if not first <= blend_start < blend_end <= last < 617:
        raise ValueError('Choose an inclusive picture range around the lighting transition, before the credits')
    lut = grade_lut()
    gain = np.load(gain_file, allow_pickle=False)
    # These PNGs already carry the Blender display transform. Mix their display-
    # linear intensities, then quantize once using exact sRGB code boundaries.
    decode = display_linear(np.arange(256, dtype='f4') / 255)
    boundaries = display_linear((np.arange(255, dtype='f4') + .5) / 255)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / 'bridge.mkv'
        args = ['ffmpeg', '-nostdin', '-v', 'error', '-y',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', '1080x1350',
                '-framerate', '24', '-i', 'pipe:0', '-an',
                '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                '-c:v', 'ffv1', '-level', '3', '-threads', '6',
                '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                '-color_trc', 'bt709', str(path)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            try:
                for n in range(first, last + 1):
                    if n <= blend_start:
                        rgb = graded_frame(marine, n, lut)
                    elif n >= blend_end:
                        rgb = studio_grade(graded_frame(studio, n, lut), gain, n)
                    else:
                        a = graded_frame(marine, n, lut)
                        b = studio_grade(graded_frame(studio, n, lut), gain, n)
                        t = (n - blend_start) / (blend_end - blend_start)
                        w = t**3 * (10 + t*(-15 + 6*t))
                        linear = decode[a] * (1 - w) + decode[b] * w
                        rgb = np.searchsorted(boundaries, linear).astype('u1')
                    proc.stdin.write(rgb.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('FFV1 encoding failed')
        path.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('marine', type=Path)
    parser.add_argument('studio', type=Path)
    parser.add_argument('gain', type=Path, help='Reference floor exposure correction')
    parser.add_argument('output', type=Path)
    for flag in ('first', 'last', 'blend-start', 'blend-end'):
        parser.add_argument('--' + flag, type=int, required=True)
    a = parser.parse_args()
    bridge(a.marine, a.studio, a.gain, a.output, a.first, a.last, a.blend_start, a.blend_end)
