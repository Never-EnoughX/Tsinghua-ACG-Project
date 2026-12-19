"""Procedural pigment and cuticle detail bound in the leaf's material coordinates."""
from pathlib import Path
import bpy
import numpy as np

from dynamics.lotus_geometry import topology
from rendering.plant_mesh import whole_plant,leaf_shell,tube
from dynamics.lotus_geometry import stem_rest




def mottled(base,name,swatch,light,dark,rough,scale,bump_distance,coat):
    m=base.surface(name,swatch,rough);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
    b.inputs['Coat Weight'].default_value=coat;b.inputs['Coat Roughness'].default_value=.28
    noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;noise.inputs['Detail'].default_value=3.
    ramp=n.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=base.rgb(dark);ramp.color_ramp.elements[1].color=base.rgb(light)
    l.new(noise.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs[0],b.inputs['Base Color'])
    bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=bump_distance;bump.inputs['Strength'].default_value=.28
    l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
    return m


def materials(base):
    folder=Path(__file__).resolve().parents[1]/'cache/plant_material'
    pigment=bpy.data.images.load(str(folder/'blade_pigment.png'),check_existing=True)
    relief=bpy.data.images.load(str(folder/'blade_relief.png'),check_existing=True)
    relief.colorspace_settings.name='Non-Color'
    blade=base.surface('Lotus epidermis • glaucous cuticle','468C6C',.47)
    n=blade.node_tree.nodes;l=blade.node_tree.links;b=n.get('Principled BSDF')
    b.inputs['Subsurface Weight'].default_value=.035;b.inputs['Subsurface Scale'].default_value=.022
    b.inputs['Coat Weight'].default_value=.075;b.inputs['Coat Roughness'].default_value=.44
    image=n.new('ShaderNodeTexImage');image.image=pigment;image.interpolation='Cubic'
    veins=n.new('ShaderNodeTexImage');veins.image=relief;veins.interpolation='Cubic'
    uv=n.new('ShaderNodeUVMap');uv.uv_map='Material coordinates'
    l.new(uv.outputs['UV'],image.inputs[0]);l.new(image.outputs['Color'],b.inputs['Base Color'])
    wax=n.new('ShaderNodeMapRange');wax.inputs['From Min'].default_value=.07;wax.inputs['From Max'].default_value=.20
    wax.inputs['To Min'].default_value=.53;wax.inputs['To Max'].default_value=.43
    l.new(image.outputs['Color'],wax.inputs['Value']);l.new(wax.outputs[0],b.inputs['Roughness'])
    bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.00095;bump.inputs['Strength'].default_value=.54
    bump.invert=True;l.new(uv.outputs[0],veins.inputs[0]);l.new(veins.outputs['Color'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
    under=mottled(base,'Lotus underside • pale sap green','84AA68','94B377','75A073',.53,95,.00075,.04)
    n,l=under.node_tree.nodes,under.node_tree.links
    uv=n.new('ShaderNodeUVMap');uv.uv_map='Material coordinates'
    veins=n.new('ShaderNodeTexImage');veins.image=relief;l.new(uv.outputs[0],veins.inputs[0])
    sub=n.new('ShaderNodeBump');sub.inputs['Distance'].default_value=.0022;sub.inputs['Strength'].default_value=.65
    l.new(veins.outputs['Color'],sub.inputs['Height']);l.new(sub.outputs[0],n['Principled BSDF'].inputs['Normal'])
    stem=mottled(base,'Petiole • fresh fibrous skin','507B42','779554','426D42',.45,23,.0014,.09)
    pot=mottled(base,'Thrown celadon stoneware','35666B','5D8782','335D56',.28,95,.0018,.32)
    soil=mottled(base,'Rhizome silt • wet soil','3C3024','57493B','221C16',.51,82,.011,.10)
    return dict(leaf=blade,young=blade,underside=under,stem=stem,pot=pot,soil=soil)


def decorate_blade(mesh):
    _,f,r,a=topology()
    if len(mesh.vertices)!=2*len(r):
        raise ValueError('Mesh and UV atlas must use the same physical leaf topology')
    uv=np.stack((r*np.cos(a),r*np.sin(a)),1)/2.25+.5
    uv=np.tile(uv,(2,1))
    loops=np.empty(len(mesh.loops),'i');mesh.loops.foreach_get('vertex_index',loops)
    coords=mesh.uv_layers.new(name='Material coordinates')
    coords.data.foreach_set('uv',np.ascontiguousarray(uv[loops],dtype='f').ravel())
    material=np.zeros(len(mesh.polygons),'i');material[len(f):]=1
    mesh.polygons.foreach_set('material_index',material);mesh.update()


class Plant:
    def __init__(self,base,vertices,faces,nodes):
        self.mats=materials(base);self.objects=[]
        self.faces=faces;self.radius=stem_rest()[2]
        for name,kind,v,f in whole_plant(vertices,faces,nodes):
            obj=base.triangles(name,v,f,self.mats[kind])
            if kind in ('leaf','young'):
                obj.data.materials.append(self.mats['underside']);decorate_blade(obj.data)
            self.objects.append(obj)

    def update(self,move_mesh,vertices,nodes):
        if len(self.objects[0].data.vertices)!=2*len(vertices) or self.faces.max()>=len(vertices):
            raise ValueError('A different leaf topology cannot deform this mesh')
        move_mesh(self.objects[0].data,leaf_shell(vertices,self.faces)[0])
        move_mesh(self.objects[1].data,tube(nodes,self.radius)[0])

    def cast_blade_shadow(self,enabled):
        self.objects[0].visible_shadow=enabled
