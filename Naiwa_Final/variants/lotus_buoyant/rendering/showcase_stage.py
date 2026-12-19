"""Optical properties of the glass tank. No motion or geometry is generated here."""
from fluid.tank_bounds import RIM_HEIGHT


def bulk_water(material, *, showcase):
    # Use one volume node per medium. Stacking two volume closures alongside
    # surface closures exceeds the Blender 5.2 Cycles closure budget.
    tree = material.node_tree
    absorption = next(n for n in tree.nodes if n.type == 'VOLUME_ABSORPTION')
    tree.nodes.remove(absorption)
    volume = tree.nodes.new('ShaderNodeVolumePrincipled')
    volume.name = 'Water • absorption and suspended matter'
    volume.inputs['Density Attribute'].default_value = ''
    volume.inputs['Density'].default_value = .232 if showcase else .31
    volume.inputs['Color'].default_value = (.28, .59, .71, 1.) if showcase else (.38, .75, .92, 1.)
    volume.inputs['Absorption Color'].default_value = (.05, .44, .57, 1.) if showcase else (.14, .40, .48, 1.)
    volume.inputs['Anisotropy'].default_value = .07 if showcase else .03
    tree.links.new(volume.outputs[0], tree.nodes['Material Output'].inputs['Volume'])


def single_dielectric(material):
    """A clear dielectric BSDF and the existing direct-shadow transmittance."""
    tree = material.node_tree
    old = tree.nodes['Principled BSDF']
    glass = tree.nodes.new('ShaderNodeBsdfGlass')
    for socket in ('IOR', 'Roughness'):
        glass.inputs[socket].default_value = old.inputs[socket].default_value
    glass.inputs['Color'].default_value = old.inputs['Base Color'].default_value
    mix = next(n for n in tree.nodes if n.type == 'MIX_SHADER')
    tree.links.new(glass.outputs[0], mix.inputs[1])
    tree.nodes.remove(old)
    return glass


def dress_tank(scene, base, materials):
    water, submerged, pane, drops = materials
    for m in (water, submerged, drops):
        single_dielectric(m)
    single_dielectric(pane).inputs['Roughness'].default_value = .014
    shadow = next(n for n in pane.node_tree.nodes if n.type == 'BSDF_TRANSPARENT')
    shadow.inputs['Color'].default_value = (.955, .97, .975, 1.)
    # The top and working faces still share the same rim and physical planes.
    rim = pane.copy()
    rim.name = 'Ground aquarium edge'
    glass = next(n for n in rim.node_tree.nodes if n.type == 'BSDF_GLASS')
    glass.inputs['Color'].default_value = base.rgb('F3FFFC')
    glass.inputs['Roughness'].default_value = .165
    frame = scene.objects["Bonded clear vessel, underside and four glass feet"].data
    frame.materials.append(rim)
    top = [f for f in frame.polygons if abs(f.center.z-RIM_HEIGHT)<1.e-5 and f.normal.z>.99]
    if len(top)!=8:
        raise ValueError(f'Expected eight top triangles in the glass rim, found {len(top)}')
    for face in top:
        face.material_index = len(frame.materials)-1


def illuminate(scene, base, width):
    import bpy
    scene.render.resolution_y = width
    scene.cycles.adaptive_min_samples = min(scene.cycles.samples, 32)
    scene.cycles.adaptive_threshold = .012
    scene.cycles.glossy_bounces = 10
    scene.cycles.max_bounces = 18
    scene.cycles.transmission_bounces = 16
    scene.cycles.sample_clamp_direct = 18.
    scene.view_settings.exposure = -.69
    cove = bpy.data.materials['Mist grey • neutral continuous studio']
    cove.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = base.rgb('96BEC9')
    for obj in scene.objects:
        if obj.type == 'LIGHT':
            obj.data.energy *= .095
            obj.visible_glossy = False
    base.area('Main softbox', (-4.7,-4.4,7.3), (.2,.25,0.), 2120, 2., 2.5, 'FFF0D7')
    base.area('Camera fill', (1.4,5.5,4.), (.2,-.3,.1), 820, 5., 3.4, 'E5F5FF')
    base.area('Rim strip', (5.2,-1.25,4.1), (-.45,.15,0.), 485, .62, 4., 'DAF3FF')
    # Only the large studio windows and rim kicker are visible in reflection.
    # Their highlights follow the normals of the computed liquid triangles.
    reflected = ['Rim strip','Back strip']
    for i in range(3):
        name = f'Roof window {i}'
        base.area(name, (3.4+.67*i,-4.45+.15*i,6.45), (.25,0.,.03), 32., .84, 4.45, 'F3FAFF')
        reflected.append(name)
    base.area('Back strip', (.4,-4.4,7.6), (.45,-.4,0.), 42., 3.25, .28, 'F0FBFF')
    for name in reflected:
        scene.objects[name].visible_glossy=True
        scene.objects[name].data.specular_factor=1.
