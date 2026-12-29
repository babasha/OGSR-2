"""Build linear, mipmapped Vulkan height fields from OGSR's packed terrain data."""
import argparse
from pathlib import Path
import struct

import numpy as np
from PySquashfsImage import SquashFsImage
from PySquashfsImage.compressor import LZ4Compressor
import lz4.block


def decode(data, normal=False):
    """Read BC3 alpha and, for packed normals, BC1 blue and green."""
    h, w = struct.unpack_from('<II', data, 12)
    if data[:4] != b'DDS ' or data[84:88] != b'DXT5' or (w,h) != (2048,2048):
        raise ValueError('Expected a 2048x2048 DXT5 detail map')
    blocks = np.frombuffer(data, 'u1', count=w*h, offset=128).reshape(-1,16)
    def expand(palette, indices):
        px = np.take_along_axis(palette, indices, axis=1)
        return px.reshape(h//4,w//4,4,4).transpose(0,2,1,3).reshape(h,w)/255.
    a,b = blocks[:,:2].astype('f').T
    palette = [a,b]
    for i in range(1,7):
        short = (a*(5-i)+b*i)/5 if i<5 else 255*(i-5)
        palette.append(np.where(a>b, (a*(7-i)+b*i)/7, short))
    bits = blocks[:,:8].copy().view('<u8')
    alpha = expand(np.stack(palette,axis=1), ((bits >> np.arange(16,64,3,dtype='uint64')) & 7).astype('u1'))
    if not normal:
        return alpha
    ends = blocks[:,8:12].copy().view('<u2')
    idx = (blocks[:,12:].copy().view('<u4') >> np.arange(0,32,2,dtype='uint32')) & 3
    def channel(shift,mask):
        c,d = ((ends >> shift) & mask).astype('f').T * (255./mask)
        return expand(np.stack([c,d,(2*c+d)/3,(c+2*d)/3],axis=1),idx)
    return alpha,channel(0,31),channel(5,63)


def asphalt(data):
    # No authored asphalt height. Solve for a periodic surface with the
    # measured slopes. Regularization removes long-wavelength drift.
    x,y,z = decode(data,normal=True)
    z = np.maximum(2*z-1,0.3)
    dx = np.exp(2j*np.pi*np.fft.rfftfreq(x.shape[1]))-1
    dy = np.exp(2j*np.pi*np.fft.fftfreq(x.shape[0]))[:,None]-1
    spec = np.conj(dx)*np.fft.rfft2((1-2*x)/z) + np.conj(dy)*np.fft.rfft2((1-2*y)/z)
    height = np.fft.irfft2(spec/(abs(dx)**2+abs(dy)**2+0.045**2))
    return 0.5+0.047*height/max(height.std(),1e-6)


def pack(field):
    h,w = field.shape
    levels = w.bit_length()
    header = [124,0x2100f,h,w,w,0,levels]+[0]*11
    header += [32,0x20000,0,8,255,0,0,0,0x401008,0,0,0,0]
    buf = bytearray(b'DDS '+struct.pack('<31I',*header))
    for level in range(levels):
        buf.extend(np.rint(field*255).astype('u1').tobytes())
        if field.size > 1:
            field = field.reshape(field.shape[0]//2,2,-1,2).mean(axis=(1,3))
    return buf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game',type=Path,help='Directory containing gamedata.sq_textures')
    args = parser.parse_args()
    # SquashFS stores raw blocks, not LZ4 frames (PySquashfsImage 0.9.0).
    LZ4Compressor.uncompress = lambda self,src,size,outsize: lz4.block.decompress(src,uncompressed_size=outsize)
    archive = SquashFsImage.from_file(str(args.game/'gamedata.sq_textures'))
    dest = args.game/'gamedata/textures/detail'
    dest.mkdir(parents=True,exist_ok=True)
    outputs = {}
    for mat in ['grass','earth','yantar','asphalt']:
        name = 'detail_grnd_'+mat
        dst = dest/(name+'_height.dds')
        if dst.exists():
            raise FileExistsError(dst)
        suffix = '_bump.dds' if mat=='asphalt' else '_bump#.dds'
        blob = archive.root.select('textures/detail/'+name+suffix).read_bytes()
        if mat=='asphalt':
            field = asphalt(blob)
        else:
            h = decode(blob)
            # Retain channel ordering and avoid extreme parallax at seams.
            field = 0.5 + (h-np.median(h)) * (0.68 if mat=='grass' else 0.88)
        field = np.clip(field,0.22,0.78)
        if not np.isfinite(field).all() or field.std()<0.005:
            raise ValueError(name)
        print(mat, field.mean(), field.std())
        outputs[dst] = pack(field)
    for dst,buf in outputs.items():
        with dst.open('xb') as f:
            f.write(buf)


if __name__=='__main__':
    main()
