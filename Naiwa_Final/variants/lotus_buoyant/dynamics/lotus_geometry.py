"""Material coordinates and topology of the giant peltate garden leaf."""
import numpy as np

HUB=np.array([-1.30,-.32,1.52])
VEINS=np.array([.14,.64,1.06,1.50,1.87,2.28,2.74,3.13,3.65,4.05,4.57,4.98,5.37,5.82])
NR,NA=24,96


def surface(r,theta):
    r,theta=np.broadcast_arrays(np.asarray(r,dtype=float),np.asarray(theta,dtype=float))
    edge=1.+.047*np.sin(3*theta-.7)+.028*np.cos(5*theta+.4)+.017*np.sin(7*theta-1.1)
    x=1.23*r*edge*np.cos(theta)+.075*r*r
    y=1.02*r*edge*np.sin(theta)-.035*r*r
    veins=VEINS+.105*r[...,None]*np.sin(2*VEINS+.4)+.037*r[...,None]**2*np.cos(3*VEINS-.35)
    close=np.min(abs((theta[...,None]-veins+np.pi)%(2*np.pi)-np.pi),axis=-1)
    field=(1.-np.exp(-(close/.09)**2))*r**.85
    wave=(.046*np.sin(3*theta+.45)+.029*np.sin(6*theta-.5)+.014*np.cos(10*theta))*r**3.2
    margin=np.clip((r-.92)/.08,0.,1.)
    wave+=margin**2*(3-2*margin)*(.0033*np.sin(15*theta+.48)+.0019*np.sin(23*theta-.77))
    z=-.51*x-.044*y+.134*r**1.72+.019*field+wave
    return HUB+np.stack((x,y,z),axis=-1)


def topology(radial=NR,angular=NA):
    angles=np.arange(angular)*2*np.pi/angular
    radii=np.repeat(np.arange(1,radial+1)/radial,angular)
    theta=np.tile(angles,radial)
    pts=np.vstack((HUB,surface(radii,theta)))
    faces=[]
    for k in range(1,radial+1):
        ring=np.arange(angular)+1+(k-1)*angular
        for j in range(angular):
            a,b=ring[j],ring[(j+1)%angular]
            if k==1:faces.append((0,a,b))
            else:faces.extend(((a-angular,a,b),(a-angular,b,b-angular)))
    return pts,np.array(faces,np.int32),np.r_[0.,radii],np.r_[0.,theta]


def stem_rest():
    # Two joined cubic arcs. At glass height, the stem is still outside the
    # west pane. Its horizontal reach first crosses that pane above the rim.
    pts=np.array([[-3.07,-.74,-1.96],[-3.15,-.72,-.85],[-3.29,-.67,.96],
                  [-2.96,-.62,1.26],[-2.67,-.55,1.53],[-1.53,-.44,.93],HUB])
    t=np.linspace(0,1,19)[:,None]
    def curve(a,b,c,d):return (1-t)**3*a+3*t*(1-t)**2*b+3*(1-t)*t*t*c+t**3*d
    nodes=np.vstack((curve(*pts[:4])[:-1],curve(*pts[3:])))
    d=np.linalg.norm(np.diff(nodes,axis=0),axis=1)
    s=np.r_[0.,np.cumsum(d)]/d.sum()
    radius=.034+.017*(1-s)
    return nodes,s,radius
