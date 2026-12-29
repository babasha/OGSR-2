"""Convert authored 1W OGF UV tags to model material data (Python + NumPy).

Input: mod_overrides/gunslinger/gamedata. Output: a new skin_surfaces.bin
for gamedata/meshes. Rebuild after editing OGF streams or the placement data.
SFS1, then little endian records until EOF: vertex CRC32, count, SkinSurface,
and for weathered/relief surfaces two RGBA8 masks per vertex in OGF order.
"""
import json, struct, zlib, sys
from pathlib import Path
import numpy as np

def chunks(data):
    i=0
    while i<len(data):
        key,n=struct.unpack_from('<II',data,i)
        assert i+8+n<=len(data)
        yield key,data[i+8:i+8+n]
        i+=8+n

def leaves(data):
    c=dict(chunks(data))
    if 9 in c:
        for _,part in chunks(c[9]):
            yield from leaves(part)
    if 3 in c and 2 in c:
        _,count=struct.unpack_from('<II',c[3])
        if count and len(c[3])==8+60*count:
            yield c[3][8:]

def fade(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return 1-t*t*(3-2*t)

def masks(p,profile,back):
    x,y,z=p.T
    edge=np.minimum(abs(abs(x)-1.95),np.minimum(abs(z),abs(z+2.8)))
    border=fade(.01,.52,edge)*(1-fade(.55,.74,abs(x)))
    traffic=fade(.18,1.07,abs(x+.11*np.sin(3*z)))
    rug=abs(np.maximum(abs(x-.036)-.565,abs(z+.57)-.40))
    pail=abs(np.hypot(x+1.57,z+.43)-.12)
    stain=fade(.01,.18,pail)
    residue=fade(0,.065,rug)*.38
    if back and profile==9:
        u,v=x+2.175,7.70-z
        border=fade(.04,.39,np.minimum.reduce([u,6.025-u,v,4.20-v]))
        soot=np.hypot(u-5.364,v-.684)
        desk=np.hypot(abs(u-.99)-.745,abs(v-.515)-.312)
        cot=np.hypot(np.minimum(abs(u-3.017),abs(abs(u-3.04)-1.002)),abs(v-.622)-.321)
        residue=fade(.025,.22,np.minimum.reduce([cot,desk,soot-.31]))
        stain=fade(.36,.91,soot+.075)
    if profile==12:
        traffic=fade(.03,.46,abs(x))
    # T: edge, base, joint, traffic. B: residue, stain, soil, leak.
    data=[border,fade(.02,.36,y),fade(0,.1,abs(y-.968)),traffic,
          residue,stain,fade(.015,.28,y),1-fade(1.83 if profile==11 else 2.22,2.8,y)]
    return np.rint(255*np.stack(data,axis=1)).astype('u1').tobytes()

def build(game):
    spec_dir = Path(__file__).parent / 'ultra_hd'
    origin = np.array(json.loads((spec_dir / 'veranda.json').read_text('utf-8'))['origin'])
    offsets={}
    for line in (game/'levels/l01_escape/level.decor').read_text('cp1251').splitlines():
        a=line.split()
        if a and a[0].startswith('cordon_hd\\'):
            offsets[a[0].split('\\')[-1]]=np.array(a[1:4],float) - origin
    manifest=json.loads((spec_dir / 'house_bundle.json').read_text('utf-8'))
    for item in manifest['placements'].values():
        if 'mesh' not in item or 'position' not in item:continue
        name=item['mesh'].split('\\')[-1]
        offset=np.fromstring(item['position'],sep=',') - origin
        offsets.setdefault(name,offset)
        offsets.setdefault(name+'_rt',offset)
    records={}
    for model in sorted((game/'meshes/cordon_hd').glob('*.ogf')):
        for raw in leaves(model.read_bytes()):
            v=np.frombuffer(raw,'<f').reshape(-1,15)
            u,t=v[:,12:14].T
            profile=round(float(t[0])/8)-8
            row=(profile+8)*8
            for kind,col,dx,dy in [(1,-64,8,2),(2,-96,3,3),(3,-112,3,3)]:
                inside=(abs(u-col)<dx) & (abs(t-row)<dy)
                if not inside.any():continue
                partial=not inside.all()
                assert not partial or kind==1
                assert 1<=profile<=[0,8,5,13][kind]
                off=offsets[model.stem] if kind>1 else np.zeros(3)
                back=model.stem.startswith('refuge_')
                project=(.25,-1/6,.5,.516) if profile==9 and not back else (0,0,0,0)
                if partial:project=(dx,dy,0,0)
                payload=masks(v[:,:3]+off,profile,back) if kind>1 else b''
                key=zlib.crc32(raw)
                rec=struct.pack('<IIII9f',key,len(v),kind,profile,col,row,*off,*project)+payload
                if records.setdefault(key,rec) != rec:
                    raise ValueError(f"Conflicting profiles for the same stream in {model}")
                break
    return b'SFS1'+b''.join(records.values())

if __name__=='__main__':
    data = build(Path(sys.argv[1]))
    with open(sys.argv[2], 'xb') as out:
        out.write(data)
