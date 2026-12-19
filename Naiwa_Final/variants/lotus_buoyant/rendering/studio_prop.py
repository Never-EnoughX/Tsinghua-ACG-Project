"""Sculpture, surface finishes and flexible character cradle for the tank film."""
import bpy
import numpy as np
from mathutils import Vector

from geometry.cradle_surface import COLS,ROWS,U,V,smooth


def material(base,name,swatch,rough,coat=0.,metal=0.,grain=False):
    mat=base.surface(name,swatch,rough,metal)
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    shader=nodes.get('Principled BSDF')
    shader.inputs['Coat Weight'].default_value=coat
    shader.inputs['Coat Roughness'].default_value=.30
    noise=nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=95.
    noise.inputs['Detail'].default_value=2.
    tex=nodes.new('ShaderNodeTexCoord')
    if grain:
        mapping=nodes.new('ShaderNodeVectorMath')
        mapping.operation='MULTIPLY'
        mapping.inputs[1].default_value=(2.3,1.1,.15)
        links.new(tex.outputs['Object'],mapping.inputs[0])
        links.new(mapping.outputs[0],noise.inputs['Vector'])
    else:
        links.new(tex.outputs['UV'],noise.inputs['Vector'])
    bump=nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.115 if grain else .085
    bump.inputs['Distance'].default_value=.0018 if grain else .00065
    links.new(noise.outputs['Fac'],bump.inputs['Height'])
    links.new(bump.outputs['Normal'],shader.inputs['Normal'])
    return mat


def sculpted_frame(base,cx,cy,top):
    # A continuous closed silhouette leaves soft highlights over the shoulders.
    edge=np.array([
        (.000,-.375),(.104,-.350),(.181,-.282),(.286,-.193),(.362,-.103),
        (.406,.017),(.414,.107),(.448,.140),(.514,.146),(.569,.120),
        (.595,.067),(.586,-.038),(.551,-.166),(.480,-.294),(.379,-.411),
        (.273,-.511),(.189,-.614),(.153,-.723),(.145,-.853),
        (.123,-.900),(.068,-.920),(.000,-.923)])
    outline=np.vstack((edge,edge[-2:0:-1]*np.array([-1.,1.])))
    path=bpy.data.curves.new('Continuous sculpted silhouette','CURVE')
    path.dimensions='2D';path.resolution_u=12;path.fill_mode='BOTH'
    path.bevel_depth=.035;path.bevel_resolution=5;path.extrude=.074
    spline=path.splines.new('BEZIER');spline.bezier_points.add(len(outline)-1)
    for bp,(x,z) in zip(spline.bezier_points,outline):
        bp.co=(float(x),float(z),0.)
        bp.handle_left_type=bp.handle_right_type='AUTO'
    spline.use_cyclic_u=True
    frame=bpy.data.objects.new('Amber lacquer • continuous sculpted fork',path)
    bpy.context.collection.objects.link(frame)
    frame.location=(cx,cy+.028,top-.088);frame.rotation_euler.x=np.pi/2
    frame.data.materials.append(material(base,'Amber satin lacquer','AA6540',.30,.33,grain=True))
    # A small flush enamel insert and decorative rings give the lower mount
    # a readable visual scale without competing with the white character.
    collar=material(base,'Collar • petrol satin','21484B',.32,.15)
    bronze=material(base,'Chamfer • pale bronze','AE8055',.34,.13,.53)
    for sign in (-1.,1.):
        at=(cx+sign*.519,cy,top)
        end=base.box('Rounded petrol terminal',at,(.151,.301,.088),collar,.039)
        end.rotation_euler.x=-.929
        inset=base.box('Brushed terminal inlay',(at[0]+sign*.034,at[1],at[2]+.002),
                       (.014,.304,.090),bronze,.006)
        inset.rotation_euler.x=end.rotation_euler.x
    stem=top-1.025
    base.box('Metal display foot',(cx,cy,stem+.055),(.390,.368,.112),collar,.049)
    base.box('Bronze reveal',(cx,cy,stem+.004),(.410,.386,.036),bronze,.016)
    stone=material(base,'Plinth • warm museum stone','9E9D8D',.54)
    floor=-2.53
    base.box('Rounded display column',(cx,cy,(floor+stem)/2),
             (.625,.600,stem-floor),stone,.068)


def build(base,staging):
    if tuple(staging['sheet_shape'])!=(ROWS,COLS):
        raise ValueError('The studio renderer requires the calibrated high-resolution cradle')
    surface=staging['ribbon'][0].reshape(ROWS,COLS,3)
    anchor=(surface[0,COLS//2]+surface[-1,COLS//2])*.5
    sculpted_frame(base,*anchor)
    main=material(base,'Moulded rubber • deep petrol','234B50',.37,.12)
    band=base.triangles('Continuous flexible wings and cupped seat',staging['ribbon'][0],staging['faces'],main)
    uv=band.data.uv_layers.new(name='Material coordinates')
    co=np.stack(np.meshgrid((U+1)*.5,(V+1)*.5,indexing='ij'),axis=-1).reshape(-1,2)
    ids=np.empty(len(band.data.loops),np.int32)
    band.data.loops.foreach_get('vertex_index',ids)
    uv.data.foreach_set('uv',np.ascontiguousarray(co[ids],dtype=np.float32).ravel())
    # A point colour attribute follows the moving surface. Its contours stay
    # attached to the actual pocket as the centre takes the character's weight.
    col=band.data.color_attributes.new(name='Moulding',type='FLOAT_COLOR',domain='POINT')
    u=U[:,None];v=V[None,:]
    pocket=np.power((np.abs(u)/.46)**4+(np.abs(v)/1.06)**4,.25)
    inner=1.-smooth((pocket-.87)/.08)
    edge=np.exp(-((pocket-.947)/.025)**2)
    field=np.broadcast_to(np.array(base.rgb('21484C')), (ROWS,COLS,4)).copy()
    field+=inner[:,:,None]*(np.array(base.rgb('AD6649'))-np.array(base.rgb('21484C')))
    field=field*(1.-edge[:,:,None])+edge[:,:,None]*np.array(base.rgb('B69467'))
    col.data.foreach_set('color',np.ascontiguousarray(field,dtype=np.float32).ravel())
    nodes,links=main.node_tree.nodes,main.node_tree.links
    attr=nodes.new('ShaderNodeVertexColor');attr.layer_name='Moulding'
    links.new(attr.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])
    for polygon in band.data.polygons:
        polygon.use_smooth=True
    side=material(base,'Rounded rubber edge','20383B',.39,.07)
    band.data.materials.append(side)
    solid=band.modifiers.new('Closed moulded edge','SOLIDIFY')
    solid.thickness=.025;solid.offset=-1.;solid.material_offset_rim=1
    bevel=band.modifiers.new('Rounded perimeter highlight','BEVEL')
    bevel.limit_method='ANGLE';bevel.angle_limit=.68;bevel.width=.009;bevel.segments=3
    return band
