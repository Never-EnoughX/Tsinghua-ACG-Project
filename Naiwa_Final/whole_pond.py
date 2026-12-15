"""Measure how the solved disturbances travel across the entire pond."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def wave_data(field, reference, indices, probes):
    line = np.column_stack([field[:,j,i] for _,_,_,j,i in probes])
    images = np.stack([field[f] for f in indices])
    if reference is not None:
        line -= np.column_stack([reference[:,j,i] for _,_,_,j,i in probes])
        images -= np.stack([reference[f] for f in indices])
    return line,images


def write_wave_audit(main, empty, preceding, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    time,axis=main["time"],main["water_x"]
    width=cfg["pond_half_width"]
    radii=np.array([.25,.5,.78])*width
    probes=[]
    for ring,r in enumerate(radii):
        for angle in 2*np.pi*np.arange(8)/8:
            x,y=r*np.cos(angle),r*np.sin(angle)
            i,j=np.abs(axis-x).argmin(),np.abs(axis-y).argmin()
            probes.append((ring,float(axis[i]),float(axis[j]),j,i))
    # The entry is measured from the first free surface excursion. For the
    # two controlled differences use the observed contact times from the run.
    wet=np.flatnonzero(np.max(np.abs(main["water_z"]),axis=(1,2))>1.e-5)
    hits=main["bunny_first_contact_s"]
    cases=[("entry",None,float(time[wet[0]] if len(wet) else 0),"Water displaced by the falling character")]
    if len(hits) and hits[0]>=0.:
        cases.append(("bunny",empty["water_z"],float(hits[0]),"Change with the rabbits present"))
    if len(hits)>1 and hits[-1]>=0.:
        cases.append(("last",preceding["water_z"],float(hits[-1]),"Change caused by the last rabbit"))
    fig,axes=plt.subplots(len(cases),4,figsize=(12.2,2.9*len(cases)),squeeze=False,layout="constrained")
    stats={};rows=[]
    for a,(key,base,start,title) in enumerate(cases):
        # For the global entry, the empty pond and the production pond are
        # identical before the first flight. Use the production water here.
        indices=[int(np.argmin(abs(time-(start+tau)))) for tau in (.45,1.20,2.20)]
        line,images=wave_data(main["water_z"],base,indices,probes)
        stop=min(time[-1],start+3.5)
        subset=np.flatnonzero((time>=start)&(time<=stop))
        if not len(subset):
            continue
        limit=max(float(np.quantile(np.abs(images),.988)),1.e-8)
        norm=TwoSlopeNorm(vcenter=0.,vmin=-limit,vmax=limit)
        for k,(frame,picture) in enumerate(zip(indices,images)):
            ax=axes[a,k]
            ink=ax.imshow(picture,origin="lower",extent=[axis[0],axis[-1],axis[0],axis[-1]],
                          norm=norm,cmap="RdBu_r",interpolation="bilinear")
            ax.set_aspect("equal");ax.set_title(f"t = {time[frame]:.2f} s",fontsize=10)
            ax.set_xticks([-5,0,5]);ax.set_yticks([-5,0,5])
            if k==0:
                count=len(hits)
                ax.set_ylabel({"entry":"Character entry","bunny":f"{count} minus zero",
                               "last":f"{count} minus {count-1}"}[key])
            if k==2:
                fig.colorbar(ink,ax=ax,shrink=.7,format="%.3g",label="Height")
        curves=axes[a,3]
        records=[]
        for ring,r in enumerate(radii):
            selected=np.array([p[0]==ring for p in probes])
            # RMS across 8 directions preserves the wave when opposing banks
            # see different signs after asymmetric body/rabbit contacts.
            rms=np.sqrt(np.mean(line[:,selected]**2,axis=1))
            peak=float(max(rms[subset]))
            arrival=np.flatnonzero(rms[subset]>max(1.e-7,.10*peak))
            records.append({"nominal_radius":float(r),"rms_peak":peak,
                            "arrival_10pct_s":float(time[subset[arrival[0]]]) if len(arrival) else None})
            curves.plot(time[subset]-start,rms[subset],lw=1.55,label=f"r = {r:.1f}")
        for f,t in enumerate(time):
            rows.append([key,f,float(t),*line[f].tolist()])
        curves.set_title("Eight directions per radius",fontsize=10)
        curves.set_ylabel("RMS height");curves.set_xlabel("Time since disturbance (s)")
        curves.legend(fontsize=8);curves.grid(alpha=.23)
        curves.spines[["top","right"]].set_visible(False)
        stats[key]={"description":title,"start_s":start,"measurements":records}
    fig.suptitle("Propagation across the simulated pond",fontsize=15)
    fig.savefig(out/"whole_pond.png",dpi=152)
    plt.close(fig)
    with (out/"whole_pond.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["experiment","sample","time_s",*[f"h({x:.2f},{y:.2f})" for _,x,y,_,_ in probes]])
        writer.writerows(rows)
    (out/"whole_pond.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    return stats


if __name__=="__main__":
    from simulate import load_config,run_scene
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",type=Path,default=root/"scene.json")
    p.add_argument("--cache",type=Path,default=root/"results/scene.npz")
    args=p.parse_args()
    cfg=load_config(args.scene)
    with np.load(args.cache,allow_pickle=False) as src:
        main={key:src[key] for key in ("time","water_x","water_z","bunny_first_contact_s")}
    empty,_=run_scene({**cfg,"bunny_count":0})
    before,_=run_scene({**cfg,"bunny_count":max(0,cfg["bunny_count"]-1)}) if cfg["bunny_count"]>1 else (empty,None)
    print(json.dumps(write_wave_audit(main,empty,before,cfg,args.cache.parent),indent=2))
