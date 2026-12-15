"""Map the measured moving belly surface to both the FLIP solid and optical cut."""
from pathlib import Path

import numpy as np
import taichi as ti

from replay_entry_water import ENTRY, Tank


class BellyMap:
    def __init__(self, contact, source):
        self.source = source
        with np.load(contact) as f:
            rotating="bunny_com" in f
            x,y=f["belly_grid_x"],f["belly_grid_y"]
            heights=f["belly_grid_height"]
            vectors=f["belly_grid_delta"]
            self.time=f["time"].copy()
        sx,sy,sz=source["sdf"].shape
        self.spacing=float(source["spacing"])
        self.z=source["origin"][2]+self.spacing*np.arange(sz)
        xx=source["origin"][0]+self.spacing*np.arange(sx)
        yy=source["origin"][1]+self.spacing*np.arange(sy)
        i=np.clip(np.searchsorted(x,xx)-1,0,len(x)-2)[:,None]
        j=np.clip(np.searchsorted(y,yy)-1,0,len(y)-2)[None,:]
        u=np.clip((xx[:,None]-x[i])/(x[i+1]-x[i]),0,1)
        v=np.clip((yy[None,:]-y[j])/(y[j+1]-y[j]),0,1)
        def sample(a):
            return (((1-u)*(1-v))*a[...,i,j]+(u*(1-v))*a[...,i+1,j]+
                    ((1-u)*v)*a[...,i,j+1]+(u*v)*a[...,i+1,j+1]).astype(np.float32)
        self.sample=sample
        self.live_support=((xx>=x[0])&(xx<=x[-1]))[:,None]&((yy>=y[0])&(yy<=y[-1]))[None,:]
        self.height=sample(heights)
        self.delta=sample(vectors)
        self.delta[:, (xx<x[0])|(xx>x[-1]),:]=0
        self.delta[:,:, (yy<y[0])|(yy>y[-1])]=0
        # Monotone, continuous volumetric extension below the measured skin.
        # The entire bellows motion vanishes before reaching the dorsal back.
        peak=float(np.max(np.abs(self.delta)))
        self.depth=.84 if rotating else max(.42,1.4*peak)
        if self.depth<=peak+.01:raise ValueError("The recorded belly compression would invert the fluid solid")
        self.grad=np.gradient(self.delta,self.time,axis=0).astype(np.float32)

    def geometry(self,i):
        d=self.delta[i,:,:,None]; z=self.z[None,None,:]
        base=self.height[:,:,None]-self.depth
        frac=np.clip((z-base)/(self.depth+d),0.,1.)
        iz=np.clip((z-d*frac-self.z[0])/self.spacing,0,len(self.z)-1.0001)
        k=iz.astype(np.int32)
        w=iz-k
        field=self.source['sdf']
        result=(1-w)*np.take_along_axis(field,k,axis=2)+w*np.take_along_axis(field,k+1,axis=2)
        return {**self.source,"sdf":result.astype(np.float32)}


@ti.data_oriented
class BellyTank(Tank):
    def __init__(self,dx,geometry,depth,air_top,belly):
        super().__init__(dx,geometry,depth,air_top)
        shape=geometry["sdf"].shape
        self.rest=ti.field(ti.f32,shape=shape)
        self.rest.from_numpy(geometry["sdf"])
        self.top=ti.field(ti.f32,shape=shape[:2])
        self.top.from_numpy(belly.height)
        self.d0=ti.field(ti.f32,shape=shape[:2])
        self.d1=ti.field(ti.f32,shape=shape[:2])
        self.local_delta=ti.field(ti.f32,shape=shape[:2])
        self.local_rate=ti.field(ti.f32,shape=shape[:2])
        self.layer=belly.depth

    @ti.kernel
    def interpolate_belly(self,u:ti.f32,inv_dt:ti.f32):
        for i,j in self.local_delta:
            self.local_delta[i,j]=(1-u)*self.d0[i,j]+u*self.d1[i,j]
            self.local_rate[i,j]=(self.d1[i,j]-self.d0[i,j])*inv_dt
        for i,j,k in self.sdf:
            d=self.local_delta[i,j]
            raw=self.rest[i,j,k]
            if abs(d)>1.e-7:
                z=self.sdf_origin[2]+k*self.spacing_sdf
                factor=ti.min(1.,ti.max(0.,(z-self.top[i,j]+self.layer)/(self.layer+d)))
                ref=ti.min(ti.max(k-d*factor/self.spacing_sdf,0.),self.sdf_shape[2]-1.0001)
                kk=ti.cast(ti.floor(ref),ti.i32)
                raw=(kk+1-ref)*self.rest[i,j,kk]+(ref-kk)*self.rest[i,j,kk+1]
            self.sdf[i,j,k]=raw

    @ti.func
    def solid_velocity(self,p):
        velocity=self.linear[None]+self.angular[None].cross(p-self.com[None])
        R=self.rotation[None]
        local=R.transpose()@(p-self.origin[None])
        g=(local-self.sdf_origin)/self.spacing_sdf
        i=ti.cast(ti.floor(g[0]),ti.i32); j=ti.cast(ti.floor(g[1]),ti.i32)
        if 0<=i<self.sdf_shape[0]-1 and 0<=j<self.sdf_shape[1]-1:
            u=g[0]-i; v=g[1]-j; change=0.
            for a,b in ti.static(ti.ndrange(2,2)):
                weight=(u if a else (1.-u))*(v if b else (1.-v))
                participation=ti.min(1.,ti.max(0.,(local[2]-self.top[i+a,j+b]+self.layer)/(self.layer+self.local_delta[i+a,j+b])))
                change+=weight*participation*self.local_rate[i+a,j+b]
            velocity+=R@ti.Vector([0.,0.,change])
        return velocity
