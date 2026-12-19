"""Close genuine scanner boundaries using their adjacent measured curvature."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

HERE=Path(__file__).resolve().parents[1]
from checks.check_glass import stanford_mesh


def contains(points,outline):
    a=outline; b=np.roll(a,-1,axis=0)
    x,y=points.T[:, :, None]
    crosses=(a[:,1]>y)!=(b[:,1]>y)
    den=np.where(b[:,1]!=a[:,1],b[:,1]-a[:,1],1.)
    hit=x < (b[:,0]-a[:,0])*(y-a[:,1])/den+a[:,0]
    return np.sum(crosses & hit,axis=1)%2==1


def loops(faces):
    directed=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    undirected=np.sort(directed,axis=1)
    _,first,counts=np.unique(undirected,axis=0,return_index=True,return_counts=True)
    links={int(b):int(a) for a,b in directed[first[counts==1]]}
    while links:
        a=next(iter(links)); loop=[a];b=links.pop(a)
        while b!=a:
            loop.append(b);b=links.pop(b)
        yield np.asarray(loop)


def patch(vertices,faces,loop):
    centre=vertices[loop].mean(0)
    _,_,axes=np.linalg.svd(vertices[loop]-centre,full_matrices=False)
    local=(vertices-centre)@axes.T
    uv=local[loop,:2]
    # The winding of this new patch opposes the original boundary half-edge.
    area=np.sum(uv[:,0]*np.roll(uv[:,1],-1)-uv[:,1]*np.roll(uv[:,0],-1))
    spacing=np.median(np.linalg.norm(uv-np.roll(uv,1,axis=0),axis=1))*1.15
    X,Y=np.meshgrid(np.arange(uv[:,0].min(),uv[:,0].max(),spacing),
                    np.arange(uv[:,1].min(),uv[:,1].max(),spacing))
    X[1::2,:]+=.5*spacing
    grid=np.column_stack((X.ravel(),Y.ravel()))
    grid=grid[contains(grid,uv)]
    grid=grid[np.min(np.linalg.norm(grid[:,None]-uv[None,:],axis=2),axis=1)>.52*spacing]
    # Fit a local quadratic to the measured boundary and two exterior rings,
    # using normalized coordinates so the fit is similar for all hole sizes.
    shell=set(loop)
    for _ in range(2):
        touched=np.isin(faces,list(shell)).any(axis=1)
        shell.update(faces[touched].ravel().tolist())
    ids=np.fromiter(sorted(shell),int)
    scale=np.linalg.norm(np.ptp(uv,axis=0))
    def basis(p):
        x,y=(p/scale).T
        return np.column_stack((np.ones(len(x)),x,y,x*x,x*y,y*y))
    weights=np.where(np.isin(ids,loop),3.,1.)
    fit=np.linalg.lstsq(basis(local[ids,:2])*weights[:,None],local[ids,2]*weights,rcond=None)[0]
    error=local[loop,2]-basis(uv)@fit
    distance=np.linalg.norm(grid[:,None]-uv[None,:],axis=2)
    W=1./np.maximum(distance,spacing*.08)**2.5
    h=basis(grid)@fit+W@error/W.sum(1)
    # Preserve concavity outside the tiny lost patch; avoid inventing a new
    # lowest scan point or extrapolating a keel beyond the neighbouring data.
    h=np.clip(h,local[ids,2].min(),local[ids,2].max())
    added=np.column_stack((grid,h))@axes+centre
    added[:,2]=np.maximum(added[:,2],vertices[loop,2].min())
    alluv=np.vstack((uv,grid))
    edges=[(i,(i+1)%len(loop)) for i in range(len(loop))]
    out,_,tri,ids_v,_,_=delaunay_2d_cdt([Vector(p) for p in alluv],edges,
                              [list(range(len(loop)))],0,1.e-7,True)
    uv_out=np.asarray(out)
    tri=np.asarray(tri,int)
    tri=tri[contains(uv_out[tri].mean(1),uv)]
    remap=np.asarray([original[0] for original in ids_v])
    tri=remap[tri]
    signed=np.cross(alluv[tri[:,1]]-alluv[tri[:,0]],alluv[tri[:,2]]-alluv[tri[:,0]])
    reverse=(signed*area)<0
    tri[reverse]=tri[reverse][:,[0,2,1]]
    return added,tri


def build():
    original,faces=stanford_mesh()
    vertices=[original]; triangles=[faces]; stats=[]
    count=len(original)
    for loop in loops(faces):
        extra,tri=patch(original,faces,loop)
        idx=np.r_[loop,np.arange(count,count+len(extra))]
        vertices.append(extra);triangles.append(idx[tri]);count+=len(extra)
        stats.append({'boundary_edges':len(loop),'new_vertices':len(extra),'patch_triangles':len(tri)})
    vertices=np.vstack(vertices).astype(np.float32)
    tri=np.vstack(triangles).astype(np.int32)
    assert not list(loops(tri))
    directed=np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    _,counts=np.unique(np.sort(directed,axis=1),axis=0,return_counts=True)
    if (counts!=2).any():
        raise ValueError('Non-manifold scan repair')
    out=HERE/'cache/scan_closed.npz'
    np.savez_compressed(out,vertices=vertices,faces=tri,original_vertex_count=len(original),
                        original_face_count=len(faces))
    report={'source_vertices':len(original),'source_triangles':len(faces),'closed_vertices':len(vertices),
            'closed_triangles':len(tri),'boundaries':stats,'boundaries_after':0,
            'original_coordinates_max_error':float(abs(vertices[:len(original)]-original).max())}
    (HERE/'cache/scan_closed.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':build()
