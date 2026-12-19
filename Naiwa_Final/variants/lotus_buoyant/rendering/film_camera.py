"""Shot list and camera positions, in the shared glass-tank coordinates."""
import numpy as np
from pathlib import Path


def frog_points(stride=48):
    body_path=Path(__file__).resolve().parents[3]/'assets/naiwa/Naiwa.obj'
    cloud=[];sequence=0
    with body_path.open(encoding='utf8') as stream:
        for line in stream:
            if line.startswith('v '):
                if sequence%stride==0:
                    x,y,z=map(float,line.split()[1:])
                    cloud.append((x,y-1.585,z))
                sequence+=1
    return np.asarray(cloud)


def contact_views(stage):
    """Screen the incoming toy against earlier green-room poses before cutting."""
    if len(stage['time'])<248:
        return {}
    with np.load(Path(__file__).resolve().parents[1]/'cache/scan_closed.npz') as z:
        scan=z['vertices'][np.unique(z['faces'])[::80]]
    views={}
    for j in range(1,5):
        frames=np.arange(43+42*j,53+42*j,2)
        p=stage['bunny_pos'][frames,:j+1]
        q=stage['bunny_quat'][frames,:j+1]
        imag=q[:,:,None,1:];real=q[:,:,None,:1]
        cloud=scan[None,None,:,:]*stage['bunny_radius'][None,:j+1,None,None]
        points=cloud+2*np.cross(imag,np.cross(imag,cloud)+real*cloud)+p[:,:,None,:]
        target=np.r_[p[:,:, :2].mean((0,1)),.55]
        preferred=-25 if j%2 else -135
        radius=3.46 if j%2 else 2.91
        best=None
        for el in ((25,35,45) if j%2 else (15,23,32)):
            elev=np.deg2rad(el)
            for az in range(-180,180,15):
                a=np.deg2rad(az)
                direction=np.array([np.cos(a)*np.cos(elev),np.sin(a)*np.cos(elev),np.sin(elev)])
                off=radius*direction
                xyz=points-(target+off)
                right=np.array([-np.sin(a),np.cos(a),0.]);up=np.cross(direction,right)
                depth=-(xyz@direction)
                xy=np.stack((xyz@right/depth,xyz@up/depth),axis=-1)
                lo,hi=xy.min(2),xy.max(2)
                all_overlap=[]; subject_overlap=[]
                for k in range(1,j+1):
                    rect=np.maximum(0.,np.minimum(hi[:,k,None],hi[:,:k])-np.maximum(lo[:,k,None],lo[:,:k]))
                    area=np.minimum((hi[:,k,None]-lo[:,k,None]).prod(2),(hi[:,:k]-lo[:,:k]).prod(2))
                    overlap=rect.prod(2)/area
                    all_overlap.extend(overlap.ravel())
                    if k==j:subject_overlap=overlap.ravel()
                diff=abs((az-preferred+180)%360-180)
                cost=max(subject_overlap)+.24*max(all_overlap)+.12*np.mean(all_overlap)+.00028*diff
                if best is None or cost<best[0]:
                    best=(cost,off.tolist())
        views[j]=best[1]
    return views


def ensemble_view(stage):
    """Choose one fixed final camera using all five posed scan silhouettes."""
    if len(stage['time'])<250:
        return (2.00,-2.08,5.72),(.16,.08,.40),54.
    with np.load(Path(__file__).resolve().parents[1]/'cache/scan_closed.npz') as z:
        points=z['vertices'][np.unique(z['faces'])[::61]]
    moments=np.arange(226,252,4)
    positions=stage['bunny_pos'][moments]
    q=stage['bunny_quat'][moments]
    imag=q[:,:,None,1:];real=q[:,:,None,:1]
    p=points[None,None,:,:]*stage['bunny_radius'][None,:,None,None]
    swung=p+2*np.cross(imag,np.cross(imag,p)+real*p)
    world=swung+positions[:,:,None,:]
    whole=world.reshape(-1,3)
    if 'frog_position' in stage:
        cloud=frog_points()[None,:,:]
        frog_q=stage['frog_quaternion'][moments]
        im=frog_q[:,None,1:];re=frog_q[:,None,:1]
        body=cloud+2*np.cross(im,np.cross(im,cloud)+re*cloud)+stage['frog_position'][moments,None,:]
        whole=np.vstack((whole,body.reshape(-1,3)))
    target=np.r_[positions[:,:,:2].mean((0,1))*.70+np.array([.16,.08])*.30,.42]
    best=None
    for elevation in (45.,53.,61.,69.,77.):
        tilt=np.deg2rad(elevation)
        for azimuth in range(-180,180,15):
            a=np.deg2rad(azimuth)
            direction=np.array((np.cos(a)*np.cos(tilt),np.sin(a)*np.cos(tilt),np.sin(tilt)))
            eye=target+5.92*direction
            right=np.array([-np.sin(a),np.cos(a),0.])
            up=np.cross(direction,right)
            xyz=world-eye
            depth=-(xyz@direction)
            xy=np.stack((xyz@right/depth,xyz@up/depth),axis=-1)
            lo,hi=xy.min(2),xy.max(2)
            overlaps=[]
            for j in range(1,5):
                extent=np.maximum(0.,np.minimum(hi[:,j,None],hi[:,:j])-np.maximum(lo[:,j,None],lo[:,:j]))
                areas=np.minimum((hi[:,j,None]-lo[:,j,None]).prod(2),(hi[:,:j]-lo[:,:j]).prod(2))
                overlaps.extend((extent.prod(2)/areas).ravel())
            # Establish an angle with readable depth as well as separate toys.
            scene_points=whole-eye
            scene_depth=-(scene_points@direction)
            ux=(scene_points@right)/scene_depth;uy=(scene_points@up)/scene_depth
            centre=5.92*(.5*(ux.min()+ux.max())*right+.5*(uy.min()+uy.max())*up)
            # Keep the frog's full head, toes and all five rabbits within a
            # generous border. The fixed composition spans every late pose.
            focal=min(56.,.90*36./np.ptp(ux),.86*20.25/np.ptp(uy))
            score=max(overlaps)+.25*np.mean(overlaps)+.00035*abs(elevation-61.)+.003*(56.-focal)
            if best is None or score<best[0]:
                best=(score,((eye+centre).tolist(),(target+centre).tolist(),float(focal)))
    return best[1]


def shot(i):
    if i<22:
        return 'seat'
    if i>=226:
        return 'ensemble'
    if any(a<=i<=b for a,b in ((42,53),(84,94),(126,136),(168,178),(210,225))):
        return 'impact'
    return 'wide'


def camera_at(i,mode='film',poses=None,ensemble=None,contacts=None):
    if mode=='film':
        mode=shot(i)
    if mode=='seat':
        return (2.38,-7.04,2.18),(.24,-3.65,.95),51.
    if mode=='wide':
        return (8.65,-4.55,5.68),(.06,-1.21,.69),45.
    if mode=='support':
        return (1.67,.40,.60),(.06,.14,.48),54.
    if mode=='flank':
        return (-1.22,-.84,.73),(.035,.16,.48),53.
    if mode=='flank_motion':
        return (-1.39,-.96,.77),(.035,.16,.60),41.
    if mode=='physical_support':
        centre=np.asarray(poses[i,0])+[0.,0.,.045]
        return centre+[-1.30,-.94,.28],centre,52.
    if mode=='support_motion':
        return (1.81,.43,.66),(.06,.14,.60),39.
    if mode=='impact':
        if i<226:
            j=int(np.clip(np.rint((i-45)/42),0,4))
            if poses is None:
                xy=np.array([.06,.13])
                centre_height=.55
            else:
                frame=45+42*j
                xy=np.mean(poses[frame:frame+4,j,:2],axis=0)
                indices=np.clip(np.arange(i-3,i+4),0,len(poses)-1)
                filtered=np.average(poses[indices,j,2],weights=(1,2,3,4,3,2,1))
                centre_height=np.clip(filtered+.075,.41,.78)
                if j:
                    group=np.mean(poses[frame:frame+4,:j+1,:2],axis=(0,1))
                    xy=.40*xy+.60*group
                    others=np.mean(poses[indices,:j,2])+.065
                    centre_height=.70*centre_height+.30*others
            look=np.r_[xy,centre_height]
            # The lateral shots keep the rear foot and compressed belly rim
            # in profile. The two interleaved wider views establish the frog.
            offsets=((-1.62,-1.18,.31),(2.92,-1.05,1.62),(-2.1,-1.55,.80),
                     (2.92,-.86,1.74),(-2.15,-1.64,.91))
            focals=(46.,44.,44.,41.,41.)
            offset=contacts.get(j,offsets[j]) if contacts else offsets[j]
            eye=np.r_[xy,.55]+offset
            return eye,look,focals[j]
        mode='ensemble'
    if mode=='ensemble':
        if ensemble is not None:
            return ensemble
        return (2.00,-2.08,5.72),(.16,.08,.40),54.
    raise ValueError(mode)


def project(points,i,poses=None,ensemble=None,contacts=None):
    eye,look,lens=camera_at(i,poses=poses,ensemble=ensemble,contacts=contacts)
    forward=np.subtract(look,eye)
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1.])
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    delta=points-eye
    return .5+np.column_stack((delta@right*lens/36,delta@up*lens/(36*9/16)))/(delta@forward)[:,None]
