"""The same continuous glass tank and studio surround on both sides of the cut."""
import bpy
import numpy as np


def studio(vessel,floor):
    base=vessel.base
    pane=vessel.tank(floor)
    old=bpy.data.objects.get('Matte studio cyclorama outside the glass')
    if old is not None:
        base.erase(old)
    # A complete infinity cove replaces the old finite sweep, whose open
    # end read as a grey horizontal stripe when the camera shot in reverse.
    ground=vessel.GALLERY_FLOOR
    angle=np.arange(128)*2.*np.pi/128
    xy=np.column_stack((np.cos(angle),np.sin(angle)))
    arc=np.linspace(0.,np.pi*.5,31)[1:]
    profile=[(5.,ground),(9.,ground)]
    profile.extend(zip(9.+4.*np.sin(arc),ground+4.*(1.-np.cos(arc))))
    profile.append((13.,22.))
    points=[(0.,0.,ground)]
    for radius,z in profile:
        points.extend((radius*d[0],radius*d[1],z) for d in xy)
    ring=1+np.arange(128)
    following=np.roll(ring,-1)
    triangles=np.column_stack((np.zeros(128,int),ring,following)).tolist()
    for k in range(len(profile)-1):
        a=ring+128*k;b=following+128*k;c=b+128;d=a+128
        triangles.extend(np.column_stack((a,c,b)).tolist())
        triangles.extend(np.column_stack((a,d,c)).tolist())
    material=base.surface('Mist grey • neutral continuous studio','B7C0C2',.76)
    base.triangles('Continuous studio surround outside the clear glass',points,triangles,material)
    return pane


def optical_water(vessel,data,axes,gauge,materials,floor,legacy=False):
    if legacy:
        return vessel.make_water(data,axes,gauge,materials,floor)
    from rendering import wall_optics
    return wall_optics.make_water(data,axes,gauge,materials,floor)


def physical_drops(vessel,template,data,material,*,require=True):
    if 'drop_physical' not in data:
        if require:raise ValueError('Missing same-step liquid-particle provenance for separated droplets')
        return None
    measured=np.asarray(data['drop_physical'],dtype=bool)
    if measured.shape!=(len(data['drops']),):
        raise ValueError('Different lengths for the fluid-cluster mask and positions')
    if not measured.any():return None
    keys=('drops','radii','drop_axis','drop_aspect')
    measured_data={k:data[k][measured] for k in keys if k in data}
    return vessel.stable.tracked_drops(template,measured_data,material)
