"""Sample the packed 16-bit wave-height atlas in world coordinates."""
import hashlib
import json

import bpy


def attach_ripple_field(mat, position, base_normal, cache, timeline):
    meta = json.loads(cache.with_name("ripple_index.json").read_text(encoding="utf8"))
    with cache.open("rb") as stream:
        if meta["cache_sha256"] != hashlib.file_digest(stream,"sha256").hexdigest():
            raise ValueError("Fine surface waves refer to another primary simulation")
    with (cache.parent/meta["source"]).open("rb") as stream:
        if meta.get("event_sha256") != hashlib.file_digest(stream,"sha256").hexdigest():
            raise ValueError("Rebuild ripple_bake.py after changing the near-field drop events")
    if len(timeline)!=len(meta["tiles"]):
        raise ValueError("Fine and primary water fields have different frame clocks")
    nodes,links=mat.node_tree.nodes,mat.node_tree.links

    def vector(name,operation,input_socket,value):
        node=nodes.new("ShaderNodeVectorMath")
        node.name=name
        node.operation=operation
        links.new(input_socket,node.inputs[0])
        node.inputs[1].default_value=value
        return node

    half,dx=meta["half"],meta["dx"]
    edge=(meta["grid"]-1)*dx
    tile=meta["tile_size"]
    w,h=tile*meta["columns"],tile*meta["rows"]
    uv=vector("World to local wave patch","ADD",position,(half,half,0))
    uv=vector("Clamp west and south","MAXIMUM",uv.outputs[0],(0,0,0))
    uv=vector("Clamp east and north","MINIMUM",uv.outputs[0],(edge,edge,0))
    uv=vector("Local metres to atlas","MULTIPLY",uv.outputs[0],(1/(dx*w),1/(dx*h),0))
    tile_shift=vector("Ripple tile offset","ADD",uv.outputs[0],(0,0,0))
    last=None
    for f,k in enumerate(meta["tiles"]):
        if k==last:
            continue
        j,i=divmod(k,meta["columns"])
        tile_shift.inputs[1].default_value=((i*tile+1.5)/w,((meta["rows"]-1-j)*tile+1.5)/h,0)
        tile_shift.inputs[1].keyframe_insert(data_path="default_value",frame=int(timeline[f]))
        last=k
    texture=nodes.new("ShaderNodeTexImage")
    texture.name="Measured droplet-induced waves"
    texture.image=bpy.data.images.load(str(cache.with_name("ripple_tiles.png").resolve()))
    texture.image.colorspace_settings.name="Non-Color"
    texture.interpolation="Linear"
    texture.image.pack()
    links.new(tile_shift.outputs[0],texture.inputs["Vector"])
    bump=nodes.new("ShaderNodeBump")
    bump.name="Slope of the solved ripple field"
    bump.inputs["Distance"].default_value=2*meta["scale"]
    bump.inputs["Strength"].default_value=1.
    links.new(texture.outputs["Color"],bump.inputs["Height"])
    links.new(base_normal,bump.inputs["Normal"])
    links.new(bump.outputs["Normal"],nodes["Principled BSDF"].inputs["Normal"])
