"""Exercise the production GPU kernels on an off-centre wave packet."""
import argparse
import json
from pathlib import Path

import numpy as np

from taichi_water import StaggeredGrid,runtime_info


def check():
    n=289
    x,y=np.meshgrid(np.linspace(-7.2,7.2,n),np.linspace(-7.2,7.2,n))
    ref=np.exp(-((x+1.2)/.44)**2-((y-.8)/.76)**2)
    eta=ref.copy()
    u,v=np.zeros((n,n+1)),np.zeros((n+1,n))
    du=np.ascontiguousarray(.998-.001*(x[:,1:]/7.2)**2)
    dv=np.ascontiguousarray(.998-.001*(y[1:]/7.2)**2)
    grid=StaggeredGrid(eta.shape)
    grid.set_damping(du,dv)
    initial=float(np.sum(ref))
    pressure,flux=.61,.16
    for _ in range(144):
        u[:,1:-1]=du*(u[:,1:-1]-pressure*np.diff(ref,axis=1))
        v[1:-1]=dv*(v[1:-1]-pressure*np.diff(ref,axis=0))
        ref-=flux*(np.diff(u,axis=1)+np.diff(v,axis=0))
        grid.advance(eta,pressure,flux)
    errors={name:float(np.max(abs(actual-wanted))) for name,actual,wanted in
            (("height",eta,ref),("u",grid.u.to_numpy(),u),("v",grid.v.to_numpy(),v))}
    drift=abs(float(eta.sum())-initial)/abs(initial)
    if max(errors.values())>1.e-10 or drift>1.e-11:
        raise ValueError(f"Grid reference mismatch: {errors}, integral drift {drift}")
    return {"runtime":runtime_info(),"grid":[n,n],"steps":144,"max_abs_difference_from_numpy":errors,
            "relative_integral_error":drift}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    report=json.dumps(check(),indent=2)
    print(report,flush=True)
    if args.output:
        args.output.write_text(report,encoding="utf8")
