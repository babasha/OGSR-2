"""Compile source DDS relief, gloss and colour to reusable linear material maps."""
from pathlib import Path
import argparse
import io
import struct

import numpy as np
from PIL import Image
from PySquashfsImage import SquashFsImage
from PySquashfsImage.compressor import LZ4Compressor
import lz4.block


def mip(a):
    h, w, c = a.shape
    return a.reshape(h//2, 2, w//2, 2, c).mean((1, 3))


def write(path, a, normal=False):
    n = len(a)
    header = [124, 0x2100f, n, n, n*4, 0, n.bit_length()] + [0]*11
    header += [32, 65, 0, 32, 255, 65280, 16711680, 4278190080, 0x401008, 0, 0, 0, 0]
    with path.open('wb') as f:
        f.write(b'DDS ' + struct.pack('<31I', *header))
        while True:
            pixels = a
            if normal:
                # Do not normalize before reducing. The lost length of the
                # filtered mean is the subpixel normal variance.
                length = np.linalg.norm(a, axis=2, keepdims=True)
                pixels = np.concatenate([.5+.5*a/np.maximum(length, 1e-6), 1-length], 2)
            f.write(np.rint(255*np.clip(pixels, 0, 1)).astype('u1').tobytes())
            if len(a) == 1:
                break
            a = mip(a)


def linen(game, out):
    """Retain the broad dye and seam, damp the two periodic warp/weft bands.

    The source has 104.5 x 87.5 printed repeats. On the hanging fold these
    land above Nyquist. Filtering the mean in linear light preserves energy.
    """
    src = game/'gamedata/textures/cordon_hd/porch_linen.dds'
    rgb = np.asarray(Image.open(src).convert('RGB'), dtype='f')/255
    rgb = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    for axis, cycles in enumerate((87.5, 104.5)):
        length = rgb.shape[axis]
        hz = np.fft.rfftfreq(length)*length
        response = np.ones_like(hz)
        for harmonic in (1, 2, 3):
            response *= 1 - .94*np.exp(-.5*((hz-cycles*harmonic)/(4*harmonic))**2)
        spectrum = np.fft.rfft(rgb, axis=axis)
        spectrum *= response.reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        rgb = np.fft.irfft(spectrum, n=length, axis=axis).astype('f')
    while len(rgb) > 512:
        rgb = mip(rgb)
    n = len(rgb)
    header = [124, 0x2100f, n, n, n*4, 0, n.bit_length()] + [0]*11
    header += [32, 65, 0, 32, 255, 65280, 16711680, 4278190080, 0x401008, 0, 0, 0, 0]
    with (out/'linen.dds').open('wb') as f:
        f.write(b'DDS ' + struct.pack('<31I', *header))
        while True:
            x = np.clip(rgb, 0, 1)
            srgb = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
            f.write(np.rint(255*np.dstack([srgb, np.ones(x.shape[:2])])).astype('u1').tobytes())
            if len(rgb) == 1:
                break
            rgb = mip(rgb)


def microfinish(channel, rect, strength, size):
    """Tileable material spectrum from the interior of one board or glaze cell.

    The crop uses normalized 1/1024 units. Randomize phase, retaining the
    directional power spectrum. No donor edges or repeated atlas silhouettes.
    """
    x, y, w, h = rect
    sample = channel[y:y+h, x:x+w]
    if sample.shape != (h, w) or min(w, h) < 12:
        raise ValueError('invalid microfinish sample')
    sample = (sample-sample.mean())*np.outer(np.hanning(h), np.hanning(w))
    # Compress long samples to at most one output repeat.
    sample = sample[:size,:size]
    power = np.abs(np.fft.rfft2(sample, s=(size,size), axes=(0,1)))
    phase = np.fft.rfft2(np.random.default_rng(27).standard_normal((size,size)))
    signal = np.fft.irfft2(phase*power/np.maximum(np.abs(phase),1e-8))
    return np.clip((signal-signal.mean())/max(signal.std(),1e-8),-3,3).astype('f')*strength


def generate(game, out, size=512):
    if size < 16 or size & (size-1):
        raise ValueError('expected power of two')
    out.mkdir(exist_ok=True, parents=True)
    LZ4Compressor.uncompress = lambda self, src, size, outsize: lz4.block.decompress(src, uncompressed_size=outsize)
    archive = SquashFsImage.from_file(str(game/'gamedata.sq_textures'))
    lib = Path(__file__).with_name('hd_materials.txt').read_text()
    for row in lib.splitlines():
        if not row or row[0] in '#@':
            continue
        name, path, _, _, metal, *options = row.split()
        native_normal = options[-1:] == ['native_normal']
        if path == '-':
            continue

        path, _, crop = path.partition('#')
        resolution = 1024 if crop else size

        def read(suffix, native=False):
            node = archive.root.select('textures/'+path+suffix+'.dds')
            if not node:
                return None
            im = Image.open(io.BytesIO(node.read_bytes())).convert('RGBA')
            if native:
                return np.asarray(im, 'f')/255
            # Packed alpha is an independent component, never opacity.
            return np.stack([np.asarray(b.resize((resolution, resolution), Image.Resampling.LANCZOS),
                                        'f')/255 for b in im.split()], -1)

        rgb, bump, relief = [read(k) for k in ('', '_bump', '_bump#')]
        if rgb is None:
            raise ValueError(path)
        color = rgb[:, :, :3]
        lum = color @ np.array([.2126, .7152, .0722])
        h = relief[:, :, 3] if relief is not None else lum
        if crop:
            rect = tuple(map(int, crop.split(',')))
            detail = microfinish(h, rect, .042, size)
            h = .5+detail
            lum = .5+detail
            color = np.repeat(lum[:,:,None], 3, axis=2)
            dx = np.roll(h,1,1)-np.roll(h,-1,1)
            dy = np.roll(h,1,0)-np.roll(h,-1,0)
            n = np.stack([dx,dy,np.ones_like(h)],2)
            gloss = lum
        broad = sum(np.roll(h, k, axis) for k in (-3, 3) for axis in (0, 1))*.25
        curve = np.clip(.5+3*(h-broad), 0, 1)
        wear = np.clip((curve-.38)*2 + .35*(1-lum), 0, 1)
        ao = np.clip(1-2*np.maximum(broad-h, 0), 0, 1)
        if not crop and bump is not None:
            source = read('_bump', True) if native_normal else bump
            n = 2*source[:, :, [3, 2, 1]]-1
            gloss = bump[:, :, 0]
        elif not crop:
            dy, dx = np.gradient(h)
            n = np.stack([-.06*dx, -.06*dy, np.ones_like(dx)], 2)
            gloss = lum
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        oxide = np.clip((color[:, :, 0]-color[:, :, 2])*4, 0, 1)
        orm = np.stack([ao, .5+.5*(gloss.mean()-gloss), float(metal)*(1-oxide), wear], 2)
        write(out/(name.lower()+'_orm.dds'), orm)
        write(out/(name.lower()+'_n.dds'), n, True)
        write(out/(name.lower()+'_h.dds'), np.stack([curve, wear, ao, h], 2))
        print(name, path, 'std height / wear', round(float(h.std()), 4), round(float(wear.std()), 4))
    linen(game, out)
    (out/'library.txt').write_text(lib, encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', type=Path)
    parser.add_argument('out', type=Path)
    generate(**vars(parser.parse_args()))
