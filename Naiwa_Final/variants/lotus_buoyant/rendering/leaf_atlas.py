"""Bake attached radial, lateral and tertiary venation into a botanical material atlas."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np
from PIL import Image,ImageDraw

from dynamics.lotus_geometry import VEINS


def twist(a,r):
    return a+.105*r*np.sin(2*a+.4)+.037*r*r*np.cos(3*a-.35)


def make(folder,size=2048):
    folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(678221)
    screen=size*2
    layers=[Image.new('L',(screen,screen)) for _ in range(3)]
    draw=[ImageDraw.Draw(l) for l in layers]

    def trace(layer,r,a,width,alpha):
        px=(.5+r*np.cos(a)/2.25)*screen
        py=(.5-r*np.sin(a)/2.25)*screen
        for i in range(len(px)-1):
            draw[layer].line((px[i],py[i],px[i+1],py[i+1]),fill=int(alpha[i]),
                             width=max(1,round(float(width[i])*screen/2.25)))

    for j,root in enumerate(VEINS):
        r=np.linspace(.008,.994,140)
        trace(0,r,twist(root,r),.0012+.0094*(1-r)**1.5,217-87*r)
        for side in (-1,1):
            adjacent=VEINS[(j+side)%len(VEINS)]
            span=abs((adjacent-root+np.pi)%(2*np.pi)-np.pi)
            for k,seed in enumerate((.11,.235,.372,.514,.652,.802)):
                start=seed+rng.uniform(-.021,.021)
                reach=min(rng.uniform(.155,.24)*(1.12-.25*start),1.-start)
                swing=side*span*rng.uniform(.40,.55)
                wobble=rng.uniform(-.065,.065)
                def lateral(u):
                    radius=start+reach*u
                    theta=twist(root,radius)+swing*(.62*u+.38*u**1.85+wobble*np.sin(u*np.pi))
                    return radius,theta
                t=np.linspace(0,1,48);rad,theta=lateral(t)
                trace(1,rad,theta,(.0011+.0038*(1-t))*(1-.27*start),185-65*t)
                # Tertiaries grow out of their own lateral, forming the
                # characteristic asymmetric fans between adjacent primaries.
                for branch in (.29,.53,.75):
                    u0=branch+rng.uniform(-.055,.055)
                    u=np.linspace(0,1,23);r0,t0=lateral(u0)
                    length=rng.uniform(.042,.090)*(1-.22*start)
                    bend=side*span*rng.uniform(.10,.20)
                    r=r0+length*u
                    ang=t0+bend*(.70*u+.30*u*u)+.019*np.sin(2*j+k)*np.sin(u*np.pi)
                    trace(2,r,ang,.00065+.0015*(1-u),145-70*u)

    masks=[np.asarray(layer.resize((size,size),Image.Resampling.LANCZOS),dtype='f')/255. for layer in layers]
    main,second,third=masks
    coord=(np.arange(size,dtype='f')+.5)*2.25/size-1.125
    x,y=np.meshgrid(coord,-coord);r=np.hypot(x,y);ang=np.arctan2(y,x)
    def noise(n):
        raw=Image.fromarray(rng.integers(0,256,(n,n),dtype=np.uint8))
        return np.asarray(raw.resize((size,size),Image.Resampling.BICUBIC),dtype='f')/255.-.5
    broad=noise(11);local=noise(58);wax=noise(197)
    irregular=.78*broad+.31*local+.09*wax
    sectors=.5+.5*np.cos(7*ang+2.8*r)*np.sin(2*ang+1.2*r)
    edge=np.clip((r-.86)/.14,0,1)**2
    pigment=(.045+.010*sectors+.035*irregular+.024*edge,
             .145+.021*sectors+.057*irregular+.019*edge,
             .081+.014*sectors+.038*irregular-.014*edge)
    scutellum=np.exp(-((r/(.030+.004*np.sin(9*ang)))**4))
    color=np.stack(pigment,2)
    color+=main[:,:,None]*[.053,.048,.021]
    color+=second[:,:,None]*[.040,.040,.012]
    color+=third[:,:,None]*[.021,.022,.007]
    color+=scutellum[:,:,None]*[.044,.035,.001]
    color=np.clip(color,0,1)
    srgb=np.where(color<=.00313,color*12.92,1.055*color**(1/2.4)-.055)
    Image.fromarray(np.uint8(np.round(srgb*255))).save(folder/'blade_pigment.png')
    relief=np.clip(.21+.53*main+.26*second+.15*third+.026*local+.016*wax+.08*scutellum,0,1)
    Image.fromarray(np.uint8(np.round(relief*255))).save(folder/'blade_relief.png')


if __name__=='__main__':
    make(Path(__file__).resolve().parents[1]/'cache/plant_material')
