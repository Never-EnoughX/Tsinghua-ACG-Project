"""Prune detailed rabbit vertices using a persistent scan BVH and live surface bounds."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import weakref

import numpy as np

HERE=Path(__file__).resolve().parent
D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
_lib=None


def library(build=False):
    global _lib
    if _lib is not None:
        return _lib
    src=HERE/'support_bvh.cpp'
    tag=hashlib.sha256(src.read_bytes()).hexdigest()[:14]
    path=HERE/'.work'/'native'/('support_'+tag+('.dll' if os.name=='nt' else '.so'))
    if not path.exists():
        if not build:
            return None
        compiler=shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            raise RuntimeError('Install a C++17 compiler to enable the scan BVH; the NumPy reference works without it.')
        path.parent.mkdir(parents=True,exist_ok=True)
        output=path.with_name(f'{path.stem}_{os.getpid()}{path.suffix}')
        options=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
        subprocess.run([compiler,'-O3','-ffp-contract=off','-std=c++17','-shared',*options,str(src),'-o',str(output)],check=True)
        output.replace(path)
    lib=C.CDLL(str(path))
    lib.build_scan.argtypes=[D,C.c_int];lib.build_scan.restype=C.c_void_p
    lib.free_scan.argtypes=[C.c_void_p];lib.free_scan.restype=None
    lib.tile_maxima.argtypes=[D,C.c_int,C.c_int,D];lib.tile_maxima.restype=None
    lib.clearance.argtypes=[C.c_void_p,D,D,D,C.c_int,C.c_int,D,C.c_double,C.c_double,D,C.c_int,I]
    lib.clearance.restype=C.c_double
    _lib=lib
    return lib


def array(x):
    return np.ascontiguousarray(x,dtype=np.float64)


class ScanTree:
    def __init__(self,points):
        self.points=points
        self.handle=None

    def __getstate__(self):
        return {'points':self.points,'handle':None}

    def query(self,field,transform,center,cap,method='bvh'):
        transform=array(transform);center=array(center)
        if not field.lib or method=='numpy':
            return numpy_clearance(self.points,transform,center,field,cap)
        if self.handle is None:
            self.handle=field.lib.build_scan(array(self.points),len(self.points))
            weakref.finalize(self,field.lib.free_scan,self.handle)
        out=np.empty(4,np.int32)
        gap=field.lib.clearance(self.handle,transform,center,field.h,*field.h.shape,field.origin,
                                field.dx,cap,field.tiles,int(method=='bvh'),out)
        return gap,*map(int,out)


class SurfaceBounds:
    def __init__(self,heights,origin,dx,make_tiles=True):
        self.h=array(heights);self.origin=array(origin);self.dx=dx;self.lib=library()
        self.tiles=np.empty(tuple((n+7)//8 for n in self.h.shape))
        if self.lib and make_tiles:
            self.lib.tile_maxima(self.h,*self.h.shape,self.tiles)


def numpy_clearance(points,transform,center,field,cap):
    p=points@transform+center
    uv=(p[:,:2]-field.origin)/field.dx
    x,y=uv.T
    mask=(x>=0)&(y>=0)&(x<field.h.shape[0]-1)&(y<field.h.shape[1]-1)&(p[:,2]<cap)
    ids=np.flatnonzero(mask)
    if not len(ids):return np.inf,-1,-1,-1,len(points)
    ix,iy=uv[ids].astype(int).T
    a,b=x[ids]-ix,y[ids]-iy;h=field.h
    top=(1-a)*(1-b)*h[ix,iy]+a*(1-b)*h[ix+1,iy]+(1-a)*b*h[ix,iy+1]+a*b*h[ix+1,iy+1]
    gaps=p[ids,2]-top
    k=int(np.argmin(gaps))
    return float(gaps[k]),int(ids[k]),int(ix[k]),int(iy[k]),len(points)


if __name__=='__main__':
    library(build=True)
    print('Native scan BVH ready.')
