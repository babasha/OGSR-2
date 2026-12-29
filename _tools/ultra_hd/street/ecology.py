"""Read-only habitat predictors. The graph yields likely walks, not actual NPC traffic."""
from pathlib import Path
import struct, sys, heapq, math
import numpy as np
import cv2
from habitat import Habitat
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from level_geometry import chunks,pools

def navigation(game,level):
    from PySquashfsImage import SquashFsImage
    # vddgi_rooms.extract installed its raw LZ4 block reader during Habitat construction.
    image=SquashFsImage.from_file(str(game/'gamedata.sq_levels'))
    data=image.root.select(f'levels/{level}/level.ai').read_bytes()
    version,n,step,ys,x0,y0,z0,_,_,z1=struct.unpack_from('<II8f',data)
    if version!=8 or len(data)!=56+n*21:raise ValueError('expected SoC 21 byte AI nodes')
    packed=np.ndarray(n,'<u4',data,72,(21,))&0xffffff
    stride=math.floor((z1-z0)/step+1.5)
    y=np.ndarray(n,'<u2',data,75,(21,)).astype(float)*ys/65535+y0
    pts=np.stack((x0+step*(packed//stride),y,z0+step*(packed%stride)),1)
    links=np.stack([(np.ndarray(n,'<u4',data,56+i*23//8,(21,))>>(i*23%8))&0x7fffff for i in range(4)],1)
    return pts,links

def traffic(env,center,points,links):
    x,y,z=points.T
    u,v=np.rint((points[:,[0,2]]-env.origin)*env.ppm).astype(int).T
    img=np.zeros_like(env.height)
    h,w=img.shape
    ix=np.where((u>=0)&(u<w)&(v>=0)&(v<h))[0]
    ix=ix[abs(y[ix]-env.height[v[ix],u[ix]])<.55]
    if len(ix)<2:raise ValueError('no walkable ground in field')
    valid=set(ix.tolist())
    starts=ix[np.linspace(0,len(ix)-1,32).astype(int)]
    # Prefer traversable links in open terrain. Each source contributes one
    # crossing to each distant target instead of marking all walkable nodes.
    for start in starts[::3]:
        costs={start:0.}
        prev={}
        queue=[(0.,start)]
        while queue:
            d,k=heapq.heappop(queue)
            if costs[k]<d:continue
            for j in links[k].tolist():
                if j not in valid:continue
                loss=1+2*abs(y[k]-y[j])+.32/(.3+env.radius[v[j],u[j]])
                if abs(z[j]-center(x[j]))<1.8:loss*=.68
                if d+loss<costs.get(j,1e15):
                    costs[j]=d+loss;prev[j]=k
                    heapq.heappush(queue,(d+loss,j))
        for target in starts[1::3]:
            k=target
            while k in prev:
                img[v[k],u[k]]+=1
                k=prev[k]
    f=cv2.GaussianBlur(img,(0,0),.37*env.ppm)
    print('AI nodes',len(ix),'crossings',int(img.sum()))
    return np.clip(f/max(.001,np.percentile(f,97)),0,1)

def crowns(env,source):
    root=dict(chunks((source/'level').read_bytes()))
    img=np.zeros_like(env.height)
    for _,vis in chunks(root[3]):
        node=dict(chunks(vis))
        if 12 not in node or node[1][1] not in (7,11):continue
        x,y,z,X,Y,Z=struct.unpack_from('<6f',node[1],4)
        if Y-y<.6:continue
        pt=np.rint((np.array([(x+X)/2,(z+Z)/2])-env.origin)*env.ppm).astype(int)
        radii=np.maximum(1,np.int32([(X-x)*.41*env.ppm,(Z-z)*.41*env.ppm]))
        cv2.ellipse(img,pt,radii,0,0,360,1.,-1)
    return cv2.GaussianBlur(img,(0,0),.5*env.ppm)

def field(source,rules,key,diagnostics):
    x,z,w,h=rules['plots'][key]
    if not (1<=w<=62 and 1<=h<=62 and all(q%2==0 for q in (x,z,w,h)) and -512<=x<512 and -512<=z<512):
        raise ValueError('plot requires even metre bounds, max 62m per axis')
    axis=np.array(rules['road']).T
    center=lambda q:np.interp(q,*axis)
    game=source.parents[2]
    env=Habitat(game,source.name,(x,z),(w,h),center,rules['seed'])
    paths=traffic(env,center,*navigation(game,source.name))
    trees=crowns(env,source)
    shade=np.maximum(trees*.83,env.shade)
    rng=np.random.default_rng(rules['seed'])
    def noise(m):
        return cv2.resize(rng.random((round(h/m),round(w/m)),dtype='f'),(w*16,h*16),interpolation=cv2.INTER_CUBIC).clip(0,1)
    sat=lambda q:q.clip(0,1)
    wet=sat(env.moisture+shade*rules['shade_wetness'])
    patch=.52*noise(1.8)+.32*noise(.54)+.16*noise(.21)
    shelter=np.exp(-((env.radius-.49)/.61)**2)
    d=env.street
    fringe=sat((d-rules['open_radius']+.54*(noise(.33)-.5)+.45*(noise(1.2)-.5))/rules['fringe'])
    edge=np.maximum(shelter,np.exp(-((d-2.67)/.65)**2)*.64)
    density=sat((patch-.23)*1.87+rules['edge_density']*edge)*(1-rules['path_loss']*paths)
    density*=.22+.78*sat((noise(.83)-.12)*2.7)
    low=env.mask*sat(fringe*density+.27*sat(1-d/.28)*noise(.68))
    stems=env.mask*fringe*sat((patch-.27)*2.5+edge)*(.84-.45*wet)*(.38+noise(.77))*(1-paths)
    # Neighbourhood competition: broad leaves break up middle-height grass.
    broad=env.mask*fringe*density*sat((wet-.23)*1.78)*noise(.85)
    stems*=1-.44*cv2.GaussianBlur(broad,(0,0),4)
    dry=np.minimum(stems*sat((noise(1.24)-.25)*1.5),rules['straw_share']*(low+stems+broad))
    # Each clump has a dense crown, ragged margins and interstitial litter.
    # Root competition leaves dark hollows even beside a sheltered wall.
    crowns_mid=sat((noise(.47)*.64+noise(.94)*.36-.47)*7)
    nettles=sat((noise(.82)*.74+noise(.28)*.26-.55)*7)
    rough=sat((noise(.24)+.44*noise(.78)-.45)*2.4)
    low*=.05+.95*rough**2
    stems=env.mask*fringe*sat(1.65*crowns_mid**3+.05*rough+.07*edge)*(1.-.83*nettles)*(1.-.6*paths)
    broad=np.maximum(broad,fringe*env.mask*density*.58)*nettles
    dry*=sat((noise(.53)-.48)*4)
    weights=np.stack((low*.21,stems*1.23,broad*1.65,dry*.015),2)
    # Small coherent colonies, individual variants. Indices are relative to the
    # appended model block. Every family has three distinct silhouettes.
    variant=lambda:np.minimum(2,np.int32(noise(.22)*3))
    families=np.stack((variant(),3+variant(),6+variant()+3*(noise(.91)>.9),12+variant()),2)
    litter=(noise(.37)>.61)&(fringe>.2)
    families[:,:,3]=np.where(litter,np.where(noise(.54)>.48,17,15+variant()),families[:,:,3])
    weights[:,:,3]=np.where(litter,.47*env.mask*fringe,weights[:,:,3])
    # Clearance around projected timber and stones including blade overhang.
    for ax,az,bx,bz,radius in rules.get('obstacles',[]):
        zz,xx=np.indices(env.height.shape)/env.ppm
        dx,dz=bx-ax,bz-az
        along=sat(((xx+x-ax)*dx+(zz+z-az)*dz)/max(.00001,dx*dx+dz*dz))
        distance=np.hypot(xx+x-ax-dx*along,zz+z-az-dz*along)
        weights*=sat((distance-radius)/.07)[:,:,None]
    if rules.get('exclude_ground_materials'):
        # Project nearby original props, not bounding boxes bridging open gaps.
        level=dict(chunks(memoryview((source/'level').read_bytes())))
        shaders=bytes(level[2][4:]).decode('cp1251').split(chr(0))
        geom=dict(chunks(memoryview((source/'level.geom').read_bytes())))
        vb=pools(geom[9],True)
        ib=pools(geom[10],False)
        obstacle=np.zeros(env.mask.shape,'u1')
        for _,vis in chunks(level[3]):
            node=dict(chunks(vis))
            if 21 not in node or node[1][1]!=0:continue
            name=shaders[struct.unpack_from('<H',node[1],2)[0]].partition('/')[2].split(',')[0]
            if name not in rules['exclude_ground_materials']:continue
            vi,base,n,ii,start,count=struct.unpack('<6I',node[21])
            stride,pool=vb[vi]
            pos=np.ndarray((n,3),'<f4',pool,base*stride,strides=(stride,4))
            tris=pos[np.frombuffer(ib[ii][1],'<u2',count,start*2).reshape(-1,3)]
            for tri in tris:
                px=np.rint((tri[:,[0,2]]-[x,z])*env.ppm).astype('i')
                u,v=np.clip(px.mean(0).astype(int),0,[w*16-1,h*16-1])
                if abs(tri[:,1].mean()-env.height[v,u])<.35:cv2.fillConvexPoly(obstacle,px,1)
        weights[cv2.dilate(obstacle,np.ones((5,5),'u1'))!=0]=0
    env.map=np.uint8(np.stack([dry,low,broad],2).clip(0,1)*255)
    env.sky=1-shade
    for name,pic in [('growth',env.map[:,:,::-1]),('paths',paths*255),('shade',shade*255),('mid',stems*255)]:
        cv2.imwrite(str(diagnostics/(key+'-'+name+'.png')),np.uint8(pic))
    packed=np.concatenate([np.uint8(cv2.resize(weights,(w*8,h*8),interpolation=cv2.INTER_AREA).clip(0,1)*255),np.uint8(families[1::2,1::2])],2)
    return env,packed

def canopy_markers(packed, first, heights):
    """Representative canopy height for each 2 m slot of the 1/8 m field.

    The GPU still samples the full distribution after jitter. The volume
    bake only sees a fully occupied slot. Match its mean optical depth by
    integrating height times occupancy, including empty root samples.
    """
    h,w,c=packed.shape
    heights=np.asarray(heights,dtype=float)
    if h%16 or w%16 or c!=8 or first+len(heights)>63 or not len(heights):
        raise ValueError('slot grid or marker IDs out of range')
    ids=packed[:,:,4:].astype(int)-first
    if np.any((ids<0)|(ids>=len(heights))):
        raise ValueError('species outside marker table')
    weights=packed[:,:,:4].astype(float)/255.
    depth=(heights[ids]*weights).sum(2)/np.maximum(1.,weights.sum(2))
    target=depth.reshape(h//16,16,w//16,16).mean((1,3))
    return first+np.abs(target[:,:,None]-heights).argmin(2)
