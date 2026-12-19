"""Resolve the liquid/air boundary at reflecting glass from volumetric marker density."""
import numpy as np
from impact_mesh import _march,_taubin
from geometry.water_surface import isolate_drops


def blur(a,coeff):
    r=len(coeff)//2
    for axis in range(3):
        pad=[(0,0)]*3;pad[axis]=(r,r);p=np.pad(a,pad,mode='reflect')
        result=np.zeros_like(a)
        for j,w in enumerate(coeff):
            b=[slice(None)]*3;b[axis]=slice(j,j+a.shape[axis]);result+=w*p[tuple(b)]
        a=result
    return a


def remove_unresolved_air(slab,limit):
    """Six-connected run-length labels. Atmospheric air and resolved air pockets survive."""
    air=slab<.46
    if not air.any():return
    nx,ny,nz=slab.shape
    # Gas spans are contiguous along z. Join overlapping spans in the two
    # transverse directions without a whole-volume voxel flood in Python.
    hits=np.diff(np.pad(air.astype(np.int8),((0,0),(0,0),(1,1))),axis=2)
    start=np.column_stack(np.nonzero(hits==1));end=np.nonzero(hits==-1)[2]
    starts=start[:,2];position=start[:,0]*ny+start[:,1]
    offsets=np.searchsorted(position,np.arange(nx*ny+1))
    parent=np.arange(len(start))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for cell in range(nx*ny):
        lo,hi=offsets[cell:cell+2]
        if lo==hi:continue
        neighbors=[]
        if cell>=ny:neighbors.append(cell-ny)
        if cell%ny:neighbors.append(cell-1)
        for previous in neighbors:
            p,last=offsets[previous:previous+2];q=lo
            while p<last and q<hi:
                if starts[p]<end[q] and starts[q]<end[p]:
                    r=root(p);s=root(q)
                    if r!=s:parent[s]=r
                if end[p]<end[q]:p+=1
                else:q+=1
    groups=np.array([root(k) for k in range(len(start))]);size=np.bincount(groups,weights=end-starts,minlength=len(groups))
    open_set=np.zeros(len(groups),bool)
    # Inner slab continuation and the atmosphere are open boundaries. The
    # glass side, floor and corner faces are impermeable physical boundaries.
    open_set[groups[(start[:,0]==nx-1)|(end==nz)]]=True
    candidates=np.flatnonzero((size[groups]<=limit)&~open_set[groups])
    for p in candidates:
        i,j,k=start[p];slab[i,j,k:end[p]]=np.maximum(.54,slab[i,j,k:end[p]])


def reconstruct(packed,meta,skin):
    grid=packed.astype(np.float32)/255
    origin=np.asarray(meta['mesh_origin']).copy();step=meta['mesh_spacing']
    low=np.flatnonzero(np.quantile(grid,.005,axis=(0,1))<.44)
    lo=max(0,int(low[0])-3) if len(low) else 0
    lo=min(lo,int(round((-.55-origin[2])/step)))
    grid=grid[:,:,lo:];origin[2]+=lo*step
    filled=skin.fill_solid(grid,origin,step)
    surface=blur(filled,(.2,.6,.2))
    # A planar wall cuts the marker kernel footprint in half. Use a broader
    # reflected density estimate in two to three MAC cells near the pane.
    # Blending the *volumetric density* retains folded and breaking crests.
    width=7
    for axis in (0,1):
        m=np.moveaxis(surface,axis,0);g=np.moveaxis(filled,axis,0)
        for side in (1,-1):
            mside=m[::side];base=g[::side][:width+3]
            broad=blur(base,(1/16,4/16,6/16,4/16,1/16))
            weight=.9*(1-np.arange(width,dtype='f')/(width-1))[:,None,None]**2
            mside[:width]+=weight*(broad[:width]-mside[:width])
            # Maximum rejected trapped gas pocket ~ a 3.5 cm-radius sphere.
            remove_unresolved_air(mside[:width],max(1,round(4*np.pi*.035**3/3/step**3)))
    droplets,radii=isolate_drops(grid,surface,origin,step)
    v,faces=_march(surface,.46,origin,step)
    if not len(faces):raise ValueError('Empty three-dimensional liquid surface')
    hx,hy=meta['tank_half_extents']
    onx=np.isclose(abs(v[:,0]),hx,atol=.000002,rtol=0)
    ony=np.isclose(abs(v[:,1]),hy,atol=.000002,rtol=0)
    original=v;v=_taubin(v,faces)
    v[onx,0]=original[onx,0];v[ony,1]=original[ony,1]
    return v.astype(np.float32),faces.astype(np.int32),droplets,radii
