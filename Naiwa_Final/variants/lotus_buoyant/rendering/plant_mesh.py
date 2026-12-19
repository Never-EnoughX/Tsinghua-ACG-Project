"""The optical skin of a physical lotus, and its fixed nursery pot, in world metres."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np

from dynamics.lotus_geometry import stem_rest, topology,VEINS


POT=np.array([-3.56,-.76])
GROUND=-2.53
LAMINA_THICKNESS=.00155


def unit(rows):
    return rows/np.maximum(np.linalg.norm(rows,axis=-1,keepdims=True),1.e-12)


def ring_faces(count,sides):
    a=np.arange((count-1)*sides).reshape(-1,sides)
    b=np.roll(a,-1,axis=1)
    return np.stack((np.stack((a,b,b+sides),-1),np.stack((a,b+sides,a+sides),-1)),2).reshape(-1,3)


def tube(centres,radii,sides=20):
    p=np.asarray(centres)
    tangent=unit(np.gradient(p,axis=0))
    ref=np.array([0.,1.,0.]) if abs(tangent[:,1]).max()<.93 else np.array([1.,0.,0.])
    u=unit(np.cross(tangent,ref));v=np.cross(tangent,u)
    a=np.arange(sides)*2*np.pi/sides
    surface=p[:,None]+np.asarray(radii)[:,None,None]*(u[:,None]*np.cos(a)[None,:,None]+v[:,None]*np.sin(a)[None,:,None])
    xyz=np.vstack((surface.reshape(-1,3),p[0],p[-1]))
    row=np.arange(sides);nxt=np.roll(row,-1)
    lids=np.vstack((np.stack((np.full(sides,len(xyz)-2),nxt,row),1),
                    np.stack((np.full(sides,len(xyz)-1),row+(len(p)-1)*sides,nxt+(len(p)-1)*sides),1)))
    return xyz,np.vstack((ring_faces(len(p),sides),lids))


def leaf_shell(verts,triangles):
    f=triangles;n=len(verts);norm=np.zeros_like(verts,dtype=float)
    area=np.cross(verts[f[:,1]]-verts[f[:,0]],verts[f[:,2]]-verts[f[:,0]])
    for j in range(3):np.add.at(norm,f[:,j],area)
    edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,ids,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    a,b=edges[ids[count==1]].T
    rim=np.vstack((np.stack((a,b+n,b),1),np.stack((a,a+n,b+n),1)))
    _,_,r,angle=topology()
    if len(r)==n:
        twist=VEINS+.105*r[:,None]*np.sin(2*VEINS+.4)+.037*r[:,None]**2*np.cos(3*VEINS-.35)
        across=r*np.min(abs((angle[:,None]-twist+np.pi)%(2*np.pi)-np.pi),axis=1)
        ribs=np.exp(-(across/(.006+.005*(1-r)))**2)
        thickness=LAMINA_THICKNESS-.00072*np.clip((r-.85)/.15,0,1)+.00265*ribs*(1-r)**.65
    else:thickness=np.full(n,LAMINA_THICKNESS)
    return np.vstack((verts,verts-unit(norm)*thickness[:,None])),np.vstack((f,f[:,::-1]+n,rim))


def lathe(center,profile,sides=112):
    rr,zz=np.array(profile).T
    a=np.arange(sides)*2*np.pi/sides
    xyz=np.stack(np.broadcast_arrays(center[0]+rr[:,None]*np.cos(a),
                                     center[1]+rr[:,None]*np.sin(a),zz[:,None]),-1)
    return xyz.reshape(-1,3),ring_faces(len(rr),sides)


def miniature(hub,rx,ry,gradient,yaw):
    _,f,r,theta=topology()
    edge=1+.079*np.sin(3*theta+.2)+.032*np.sin(6*theta)
    x=rx*r*edge*np.cos(theta);y=ry*r*edge*np.sin(theta)
    z=gradient*x+.15*rx*r**1.5+.043*rx*r**3*np.sin(4*theta)
    c,s=np.cos(yaw),np.sin(yaw)
    xyz=hub+np.stack((c*x-s*y,s*x+c*y,z),-1)
    return leaf_shell(xyz,f)


def fixed():
    profile=[(.001,GROUND),(.39,GROUND),(.43,GROUND+.016),(.43,GROUND+.047),
             (.415,GROUND+.064),(.43,GROUND+.078),(.49,-2.41),(.57,-2.33),
             (.642,-2.22),(.686,-2.10),(.704,-2.021),(.708,-1.972),
             (.721,-1.96),(.728,-1.943),(.724,-1.922),(.709,-1.913),
             (.687,-1.915),(.678,-1.934),(.673,-1.997),(.645,-2.11),
             (.576,-2.24),(.49,-2.32),(.003,-2.36)]
    result=[('celadon stoneware pot','pot',*lathe(POT,profile))]
    # A radially tessellated soil surface has a concave meniscus and coarse
    # aggregates. It meets the *inside* face of the rolled lip.
    m=80;nr=24;a=np.arange(m)*2*np.pi/m;r=np.linspace(.0001,.675,nr)[:,None]
    x=r*np.cos(a);y=r*np.sin(a)
    height=-1.969+.009*(r/.675)**6+.004*np.sin(x*19+2*y)*np.cos(y*22-x*6)
    soil=np.stack(np.broadcast_arrays(x+POT[0],y+POT[1],height),-1)
    result.append(('damp planting loam','soil',soil.reshape(-1,3),ring_faces(nr,m)[:,::-1]))
    for j,(hub,rx,ry,grade,yaw) in enumerate([
            ((-3.65,-.49,-.69),.46,.40,-.55,-.8),
            ((-3.79,-1.11,-.39),.30,.27,-.69,1.9),
            ((-3.94,-.48,-1.28),.22,.20,-.9,.1)]):
        h=np.array(hub);z=np.array([POT[0]+.05,POT[1]+.015,-1.98])
        t=np.linspace(0,1,24)[:,None]
        p=(1-t)*z+t*h+np.sin(t*np.pi)*np.array([-.09+.03*j,.058,0.])
        result.append((f'young lotus petiole {j+1}','stem',*tube(p,np.linspace(.018,.012,len(t)),14)))
        result.append((f'young peltate blade {j+1}','young',*miniature(h,rx,ry,grade,yaw)))
    return result


def whole_plant(vertices,faces,nodes):
    _,_,radius=stem_rest()
    return [('giant lotus blade','leaf',*leaf_shell(vertices,faces)),
            ('continuous load-bearing lotus petiole','stem',*tube(nodes,radius)),*fixed()]


def export(path):
    rest,faces,*_=topology()
    nodes,*_=stem_rest()
    equilibrium=path.parent/'lotus_reference.npz'
    if equilibrium.exists():
        with np.load(equilibrium) as z:rest=z['leaf_vertices'];nodes=z['leaf_stem_nodes'];faces=z['leaf_triangles']
    pieces=whole_plant(rest,faces,nodes)
    vertices=[];triangles=[];labels=[];off=0
    for j,(_,_,v,f) in enumerate(pieces):
        vertices.append(v);triangles.append(f+off);labels.append(np.full(len(f),j,'i'));off+=len(v)
    np.savez_compressed(path,vertices=np.vstack(vertices).astype('f'),faces=np.vstack(triangles).astype('i'),
                        object_id=np.concatenate(labels),names=[name for name,*_ in pieces],materials=[p[1] for p in pieces],
                        source_faces=faces,source_nodes=nodes,source_leaf=rest)


if __name__=='__main__':
    export(Path(__file__).resolve().parents[1]/'cache/plant_rest_render.npz')
