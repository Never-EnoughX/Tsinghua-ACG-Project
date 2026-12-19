"""Extend FLIP density at the true solid; cut only triangles inside its skin."""
import numpy as np


def interp(grid,g,gradient=False):
    g=np.clip(g,0,np.array(grid.shape)-1.00001)
    ij=g.astype(np.int32); f=g-ij
    out=np.zeros(len(g)); grad=np.zeros((len(g),3)) if gradient else None
    for i in (0,1):
        for j in (0,1):
            for k in (0,1):
                x=f[:,0] if i else 1-f[:,0]; y=f[:,1] if j else 1-f[:,1]; z=f[:,2] if k else 1-f[:,2]
                value=grid[ij[:,0]+i,ij[:,1]+j,ij[:,2]+k]
                out+=x*y*z*value
                if gradient:
                    grad[:,0]+=(1 if i else -1)*value*y*z
                    grad[:,1]+=(1 if j else -1)*value*x*z
                    grad[:,2]+=(1 if k else -1)*value*x*y
    return (out,grad) if gradient else out


class Skin:
    def __init__(self,archive,position,R):
        self.sdf=archive['sdf'];self.origin=archive['origin'];self.step=float(archive['spacing'])
        self.position=np.array(position);self.R=R
        box=np.array([self.origin+(np.array(self.sdf.shape)-1)*self.step*[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)])@R.T+self.position
        self.lo=box.min(axis=0);self.hi=box.max(axis=0)

    def sample(self,xyz,normals=False):
        xyz=np.asarray(xyz)
        result=np.full(len(xyz),2.)
        hit=np.flatnonzero(np.all((xyz>=self.lo)&(xyz<=self.hi),axis=1))
        g=((xyz[hit]-self.position)@self.R-self.origin)/self.step
        ok=np.all((g>=0)&(g<=np.array(self.sdf.shape)-1),axis=1)
        if normals:
            val,grad=interp(self.sdf,g[ok],True);n=np.zeros_like(xyz,dtype=float)
            n[hit[ok]]=grad@self.R.T/np.maximum(np.linalg.norm(grad,axis=1)[:,None],1.e-10)
            result[hit[ok]]=val
            return result,n
        result[hit[ok]]=interp(self.sdf,g[ok]);return result

    def fill_solid(self,rho,origin,step):
        # Continue fluid/air density *through* solid along its normal, to avoid
        # manufacturing a second water-air surface that hugs an immersed foot.
        lo=np.maximum(0,np.floor((self.lo-origin)/step).astype(int));hi=np.minimum(rho.shape,np.ceil((self.hi-origin)/step).astype(int)+1)
        if np.any(hi<=lo):return rho
        out=rho.copy()
        for i in range(lo[0],hi[0],12):
            ids=np.stack(np.meshgrid(np.arange(i,min(i+12,hi[0])),np.arange(lo[1],hi[1]),np.arange(lo[2],hi[2]),indexing='ij'),axis=-1).reshape(-1,3)
            p=origin+step*ids;d,n=self.sample(p,True);band=d<1.2*step
            if not band.any():continue
            sample=p[band]+(1.8*step-d[band,None])*n[band]
            ext=interp(rho,(sample-origin)/step)
            alpha=np.clip((1.2*step-d[band])/(1.2*step),0.,1.)
            pos=tuple(ids[band].T);out[pos]=(1.-alpha)*rho[pos]+alpha*ext
        return out

    def clip(self,v,faces,tolerance=.00065):
        d=self.sample(v)-tolerance;sign=d[faces]>=0
        count=sign.sum(axis=1);mixed=faces[(count>0)&(count<3)]
        if not len(mixed):return v,faces[count==3],np.empty(0,int)
        front=mixed[:,[0,1,2]];back=mixed[:,[1,2,0]];cross=(d[front]>=0)!=(d[back]>=0)
        edges=np.sort(np.column_stack((front[cross],back[cross])),axis=1)
        edges,inverse=np.unique(edges,axis=0,return_inverse=True)
        a,b=v[edges[:,0]].copy(),v[edges[:,1]].copy();inside=d[edges[:,0]]<0
        low=np.where(inside[:,None],a,b);high=np.where(inside[:,None],b,a)
        for _ in range(7):
            middle=.5*(low+high);inside=self.sample(middle)<tolerance
            low[inside]=middle[inside];high[~inside]=middle[~inside]
        out=np.concatenate((v,high));intersection=np.zeros_like(front);intersection[cross]=len(v)+inverse.reshape(-1)
        pieces=[faces[count==3]]
        # Sutherland-Hodgman specializes to triangles and quads. Preserve
        # winding and share intersections across faces to keep the rim continuous.
        for code in range(1,7):
            mask=((d[mixed]>=0)@np.array([1,2,4]))==code
            tri=mixed[mask];inter=intersection[mask];poly=[]
            for k in range(3):
                if code & (1<<k): poly.append(tri[:,k])
                if bool(code & (1<<k))!=bool(code & (1<<((k+1)%3))): poly.append(inter[:,k])
            pieces.append(np.column_stack(poly[:3]));
            if len(poly)==4:pieces.append(np.column_stack((poly[0],poly[2],poly[3])))
        return out,np.concatenate(pieces),np.arange(len(v),len(out))
