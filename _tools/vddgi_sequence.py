"""Read the Vulkan r_gi_sequence timeline and summarize the Cordon route."""
import argparse
from pathlib import Path
import struct
import numpy as np

STAMP = np.dtype([('time','<f8'), ('eye','<f4',3), ('dir','<f4',3),
                  ('sun','<f4'), ('frame','<u4')])
BOXES = {
    'room': [(211,15,423,157)],
    'walk': [(100,15,535,260)],
    'hall': [(70,22,180,200),(466,20,582,204),(252,59,378,245)],
    'entry': [(100,38,226,215),(244,30,443,320)],
}


def load(path):
    with path.open('rb') as f:
        magic,w,h,n,gx,gy,mode,scale = struct.unpack('<8I', f.read(32))
        if (magic != 0x31515347 or (w,h,n) != (128,72,160) or mode not in (1,2)
                or gx < w or gy < h or path.stat().st_size != 32+n*(40+w*h*32)):
            raise ValueError(f'{path}: invalid sequence header or size')
        stamps = np.fromfile(f, STAMP, n)
        samples = np.fromfile(f, '<f4').reshape(n,h,w,8)
    if (not np.isfinite(samples).all() or not np.all(np.diff(stamps['time']) > 0)
            or not np.all(np.diff(stamps['frame']) == 1)):
        raise ValueError(f'{path}: nonfinite data or discontinuous frames')
    if mode == 2 and samples[32:96,:,:,:2].any():
        raise ValueError(f'{path}: input did not turn off')
    return stamps,samples,(gx,gy),mode,scale


def region(size, name):
    gx,gy = size
    # Last texel in each bin, same integer mapping as gather_resolve.
    x = (np.ceil(np.arange(1,129)*gx/128)-.5)*636/gx
    y = (np.ceil(np.arange(1,73)*gy/72)-.5)*338/gy
    mask = np.zeros((72,128),bool)
    for l,t,r,b in BOXES[name]:
        mask |= ((x>=l)&(x<r))[None,:] & ((y>=t)&(y<b))[:,None]
    return mask


def crossing(series, start, end, cutoff, time):
    below = series[start:end] <= cutoff
    found = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
    if not len(found):
        return None
    i = int(found[0])
    return i, round(1000*(time[start+i]-time[start]))


def sweep(stamps, mask, z, layers):
    # Compare opposite passes at nearly identical camera poses.
    x = stamps['eye'][:,0]
    velocity = np.gradient(x)
    left = np.flatnonzero(velocity < -.001)
    right = np.flatnonzero(velocity > .001)
    if not len(left) or not len(right):
        return None
    pairs = []
    used = set()
    distances = np.linalg.norm(stamps['eye'][left,None]-stamps['eye'][right],axis=2)
    for k in distances.argsort(axis=None):
        i,j = np.unravel_index(k,distances.shape)
        if distances[i,j] > .01:
            break
        a,b = left[i],right[j]
        if a in used or b in used or abs(a-b)<12 or np.linalg.norm(stamps['dir'][a]-stamps['dir'][b])>.0001:
            continue
        used.update((a,b))
        pairs.append((a,b))
    if not pairs:
        return None
    a,b = np.array(pairs).T
    same = mask & (abs(z[a]-z[b]) < .01*np.maximum(z[a],.1)) & (z[a] < 30) & (z[a]>0)
    if not same.any():
        return None
    errors = []
    for layer in layers:
        u,v = layer[a][same],layer[b][same]
        errors.append(round(200*float(abs(u-v).mean()/max((u+v).mean(),1e-8)),2))
    return dict(pairs=len(pairs), points=int(same.sum()), difference_pct=errors)


def measure(path, scene):
    stamps,a,size,mode,scale = load(path)
    if mode != (1 if scene in ('walk','sun') else 2):
        raise ValueError(f'{path}: wrong capture mode for {scene}')
    t = stamps['time']
    raw,spatial,resolved,z,mx,my,weight,age = np.moveaxis(a,3,0)
    mask = region(size,'hall' if scene == 'sun' else scene)
    values = a[:,mask,:3].mean(axis=1,dtype=np.float64)
    out = dict(scale=scale, frames=len(t), seconds=round(float(t[-1]-t[0]),3))
    if mode == 2:
        # Only compare fixed surfaces. The last 32 frames follow recovery.
        stable = mask & (z.max(0)-z.min(0) < .01*np.maximum(z.mean(0),.1)) & (z.mean(0)<30)
        if not stable.any():
            raise ValueError('No stable pixels')
        flicker = []
        for layer in (raw,spatial,resolved):
            v = layer[:,stable]
            delta = np.concatenate([np.diff(v[:32],axis=0),np.diff(v[128:],axis=0)])
            flicker.append(round(100*float(abs(delta).mean()/max(v[:32].mean(),1e-8)),2))
        base = values[:32,2].mean()
        if base <= 0:
            raise ValueError('Unlit region')
        out.update(stable=int(stable.sum()), flicker=flicker,
                   off95=crossing(values[:,2],32,96,.05*base,t),
                   on90=crossing(-values[:,2],96,160,-.90*base,t),
                   residual_pct=round(100*float(values[92:96,2].mean()/base),3))
    elif scene == 'walk':
        jump = (np.abs(np.diff(z,axis=0)) > .1*np.maximum(z[1:],1)) & mask
        reset = jump & (weight[1:]==0)
        if not reset.any():
            raise ValueError('No history resets during camera movement')
        out.update(sweep=sweep(stamps,mask,z,(raw,spatial,resolved)),
                   travel_m=round(float(np.linalg.norm(np.diff(stamps['eye'],axis=0),axis=1).sum()),2),
                   jumps=int(jump.sum()), resets=int(reset.sum()),
                   reset_delta=float(abs(resolved[1:]-spatial[1:])[reset].max()),
                   jump_delta_pct=round(100*float(abs(resolved[1:]-spatial[1:])[jump].mean() /
                                                 max(spatial[1:][jump].mean(),1e-8)),2))
    else:
        switch = np.flatnonzero(np.diff(stamps['sun']) < -0.1)
        if len(switch)!=1 or not 8 <= switch[0] < len(t)-20:
            raise ValueError('Need one sun drop with stable endpoints')
        start = int(switch[0]+1)
        first,last = values[start-8:start].mean(0),values[-16:].mean(0)
        out.update(switch=start, drop_pct=round(100*float(1-last[2]/first[2]),2),
                   settle90=[crossing(values[:,i],start,len(t),last[i]+.1*(first[i]-last[i]),t)
                             if first[i]>last[i] else None for i in range(3)])
    return out, values, t-t[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    for scene in ('room','hall','entry','walk','sun'):
        for scale in (2,0):
            p = args.folder / f'{scene}{scale}.bin'
            metrics = measure(p,scene)[0]
            if metrics['scale'] != scale:
                raise ValueError(f'{p}: wrong scale')
            print(p.stem,metrics)
