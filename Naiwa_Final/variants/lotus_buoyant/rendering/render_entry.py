"""Render the deep submersion experiment through an optically continuous tank window."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parents[1]
from rendering.entry_camera import HALF_X, HALF_Y, TOP_WINDOW

from rendering import render_entry_surface as stable
base=stable.base
from fluid.tank_bounds import BOTTOM, RIM_HEIGHT, GLASS_THICKNESS, BOTTOM_GLASS_THICKNESS, GALLERY_FLOOR


def quads_as_mesh(name,quads,material):
    quad=np.asarray(quads,dtype=np.float32)
    faces=4*np.arange(len(quad))[:,None,None]+np.array(((0,1,2),(0,2,3)))
    return base.triangles(name,quad.reshape(-1,3),faces.reshape(-1,3),material)


def tank(floor, back_top=RIM_HEIGHT):
    if abs(back_top-RIM_HEIGHT)>1e-6:
        raise ValueError("The glass rim and the fluid solver must have the same height")
    # This continuous studio sweep lies well outside the clear tank. The
    # horizontal section receives the transmitted shadow below the base.
    backdrop=base.surface("Seamless studio sweep", "B9C3C6",.76)
    ground=GALLERY_FLOOR
    theta=np.linspace(0,np.pi/2,41)
    profile=[(35.,ground),(-6.,ground)]
    profile.extend(zip(-6.-4*np.sin(theta[1:]),ground+4*(1.-np.cos(theta[1:]))))
    profile.append((-10.,30.))
    points=np.array([(x,y,z) for x,z in profile for y in (-42.,42.)])
    faces=(2*np.arange(len(profile)-1)[:,None,None]+np.array(((0,1,3),(0,3,2)))).reshape(-1,3)
    base.triangles("Matte studio cyclorama outside the glass",points,faces,backdrop)

    pane=base.glass("Clear tank glass to air","FFFFFF",1.46,.004)
    inner=np.array([[-HALF_X,-HALF_Y],[HALF_X,-HALF_Y],[HALF_X,HALF_Y],[-HALF_X,HALF_Y]])
    outer=inner+np.sign(inner)*GLASS_THICKNESS
    lower=floor-BOTTOM_GLASS_THICKNESS
    def ring(c,h):
        return (*c,h)
    quads=[]
    for i in range(4):
        j=(i+1)%4
        a,b=outer[i],outer[j]; c,d=inner[i],inner[j]
        h=RIM_HEIGHT
        quads.extend([[ring(a,lower),ring(b,lower),ring(b,h),ring(a,h)],
                      [ring(c,h),ring(a,h),ring(b,h),ring(d,h)]])
    # A bonded glass foot at each corner supports the base. The underside
    # is partitioned around each bond, so it has no fictitious glass-air
    # face over the foot. The remaining 99% of the base is visible from below.
    width=.15
    bx0,by0=outer[0]; bx1,by1=outer[2]
    xs=[bx0,bx0+width,bx1-width,bx1]
    ys=[by0,by0+width,by1-width,by1]
    for i in range(3):
        for j in range(3):
            foot=np.array([[xs[i],ys[j]],[xs[i+1],ys[j]],
                           [xs[i+1],ys[j+1]],[xs[i],ys[j+1]]])
            if i!=1 and j!=1:
                center=foot.mean(axis=0)
                sole=center+(foot-center)*.88
                for a in range(4):
                    b=(a+1)%4
                    quads.append([ring(sole[a],ground),ring(sole[b],ground),
                                  ring(foot[b],lower),ring(foot[a],lower)])
                # At the support contact the solid studio surface terminates
                # light paths; do not duplicate the studio's contact plane.
            else:
                quads.append([ring(c,lower) for c in foot[::-1]])
    quads_as_mesh("Bonded clear vessel, underside and four glass feet",quads,pane)
    return pane


def absorption(mat,strength):
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    volume=nodes.new("ShaderNodeVolumeAbsorption")
    # Red attenuates fastest; a submerged golden mesh remains visible through
    # the observation glass, with a tint dependent on the actual ray path.
    volume.inputs["Color"].default_value=(.40,.83,.93,1.)
    volume.inputs["Density"].default_value=strength
    links.new(volume.outputs[0],nodes.get("Material Output").inputs["Volume"])


def wall_strip(axis,coord,along,lo,hi,outward):
    points=np.zeros((len(along),2,3),dtype=np.float32)
    points[:,:,axis]=coord
    points[:,:,1-axis]=along[:,None]
    points[:,0,2]=lo; points[:,1,2]=hi
    tri=np.array(((0,2,3),(0,3,1)))
    if (axis==0 and outward<0) or (axis==1 and outward>0):
        tri=tri[:,[0,2,1]]
    faces=(2*np.arange(len(along)-1)[:,None,None]+tri).reshape(-1,3)
    return points.reshape(-1,3),faces


def make_water(data,axes,gauges,materials,floor,flat=False):
    verts=np.asarray(data["vertices"]); faces=np.asarray(data["faces"])
    top_mat,wet_mat,pane,drop_mat=materials
    pieces=[(verts,faces,0)]
    dry=[]
    for axis,half,span in ((0,HALF_X,HALF_Y),(1,HALF_Y,HALF_X)):
        along=np.linspace(-span,span,1+round(2*span/.015))
        for sign in (-1,1):
            edge=gauges[-1,:] if axis==0 and sign==1 else (gauges[0,:] if axis==0 else
                 (gauges[:,-1] if sign==1 else gauges[:,0]))
            measured=np.interp(along,axes[1-axis],edge)
            level=np.zeros_like(along) if flat else stable.wall_profile(verts,faces,axis,sign*half,along,measured)
            crest=RIM_HEIGHT
            # Beyond the real rim there is no glass to share with the
            # liquid. Airborne fluid is still shown from its physical mesh
            # or droplet trajectory.
            level=np.minimum(level,crest)
            coord=sign*half
            vs,fs=wall_strip(axis,coord,along,floor,level,sign)
            pieces.append((vs,fs,1))
            vs,fs=wall_strip(axis,coord,along,level,crest,-sign)
            dry.append(base.triangles("Glass with air behind",vs,fs,pane))
    bottom=np.array([[-HALF_X,-HALF_Y,floor],[-HALF_X,HALF_Y,floor],
                     [HALF_X,HALF_Y,floor],[HALF_X,-HALF_Y,floor]])
    pieces.append((bottom,np.array(((0,1,2),(0,2,3))),1))
    ix=0; tris=[]; mids=[]
    for vertices,triangle,material in pieces:
        tris.append(triangle+ix); ix+=len(vertices)
        mids.append(np.full(len(triangle),material,np.int32))
    liquid=base.triangles("Water • free surface and optical volume",np.concatenate([a[0] for a in pieces]),
                          np.concatenate(tris),top_mat)
    liquid.data.materials.append(wet_mat)
    liquid.data.polygons.foreach_set("material_index",np.concatenate(mids))
    liquid.data.update()
    return [liquid,*dry]


def water_materials(pane):
    water=base.glass("Water to air","FFFFFF",1.333,.035)
    wet=base.glass("Water seen from glass","FFFFFF",1.333/1.46,.006)
    drops=base.glass("Separated droplets","FFFFFF",1.333,.028)
    # Place spectral attenuation in bulk water. A repeat tint at each
    # submerged interface would make a folded white sheet unnaturally blue.
    for mat in (water,wet,drops):
        transparent=next(n for n in mat.node_tree.nodes if n.type=="BSDF_TRANSPARENT")
        transparent.inputs["Color"].default_value=(.98,.99,.995,1.)
    for mat in (water,wet):
        absorption(mat,.115)
    return water,wet,pane,drops


def flat_surface():
    x=np.linspace(-HALF_X,HALF_X,121); y=np.linspace(-HALF_Y,HALF_Y,93)
    xx,yy=np.meshgrid(x,y); xyz=np.stack((xx,yy,np.zeros_like(xx)),axis=-1).reshape(-1,3)
    ids=np.arange(xx.size).reshape(xx.shape)[:-1,:-1]
    fa=np.concatenate((np.stack((ids,ids+1,ids+len(x)+1),axis=-1).reshape(-1,3),
                       np.stack((ids,ids+len(x)+1,ids+len(x)),axis=-1).reshape(-1,3)))
    return {"vertices":xyz,"faces":fa},(x,y),np.zeros((len(x),len(y)))


def initial_wet_time(data):
    wet=np.flatnonzero(data["immersed_volume"]>1e-5)
    return float(data["time"][wet[0]]) if len(wet) else .74
