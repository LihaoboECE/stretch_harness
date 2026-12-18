"""Executed by Blender in background mode. Input is data only, never model code."""
from pathlib import Path
from hashlib import blake2b
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def material(name, color):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    shader = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(shader.outputs[0], output.inputs["Surface"])
    if name == "points":
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "rgb"
        links.new(attr.outputs["Color"], shader.inputs["Color"])
    else:
        shader.inputs["Color"].default_value = (*color, 1)
        weight = nodes.new("ShaderNodeLayerWeight")
        shade = nodes.new("ShaderNodeMath")
        shade.operation = 'MULTIPLY_ADD'
        shade.inputs[1].default_value = -.72
        shade.inputs[2].default_value = 1.
        links.new(weight.outputs["Facing"], shade.inputs[0])
        links.new(shade.outputs[0], shader.inputs["Strength"])
    return mat


def mesh(name, vertices, faces, mat, colors=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    data.materials.append(mat)
    if colors is not None:
        attr = data.color_attributes.new(name="rgb", type='FLOAT_COLOR', domain='POINT')
        attr.data.foreach_set("color", np.column_stack([colors, np.ones(len(colors))]).astype('f').ravel())
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def points(name, xyz, rgb, radius, mat):
    if not len(xyz):
        return
    octa = np.vstack([np.eye(3), -np.eye(3)])
    faces = np.array([[0,1,2],[1,3,2],[3,4,2],[4,0,2],[1,0,5],[3,1,5],[4,3,5],[0,4,5]])
    v = (xyz[:, None] + radius * octa).reshape(-1, 3)
    f = (6 * np.arange(len(xyz))[:,None,None] + faces).reshape(-1, 3)
    return mesh(name, v, f, mat, np.repeat(rgb, 6, axis=0))


def main(spec, *, save=True, sync=False):
    cfg = (dict(center=[0, 0, 0], span=0, preview=False) if sync
           else json.loads(spec.read_text(encoding="utf8")))
    folder = spec.parent
    center, span = Vector(cfg["center"]), cfg["span"]
    if not bpy.context.scene.get("inspection_ready"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene["inspection_ready"] = True
    else:
        for item in list(bpy.context.scene.objects):
            if item.type != 'CAMERA' and 'map_revision' not in item:
                bpy.data.objects.remove(item, do_unlink=True)
        bpy.data.orphans_purge(do_recursive=True)
    scene = bpy.context.scene
    if not scene.world:
        scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.009, .016, .030, 1)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 2
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "Standard"
    side = 432
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = side
    scene.render.image_settings.file_format = 'PNG'
    rgb = material("points", (.32, .4, .55))
    gold = material("selected", (1., .62, .035))
    grip = material("SG3 preview" if cfg["preview"] else "SG3 measured", (1., .2, .085) if cfg["preview"] else (.055, .55, 1.))
    tips = material("pads", (.08, 1., .67))
    stats = dict(reused_layers=[], updated_layers=[])
    with np.load(spec if sync else folder / "geometry.npz", allow_pickle=False) as arrays:
        for k in ("scene", "other", "target"):
            if sync and k == "target":
                old = scene.objects.get(k)
                if old:
                    bpy.data.objects.remove(old, do_unlink=True)
                continue
            xyz = arrays[k]
            keep = slice(None) if sync else np.linalg.norm(xyz - np.asarray(center), axis=1) <= span * .82
            if k == "target" and cfg.get("cameras"):
                keep[:] = True
            xyz = xyz[keep]
            colors = arrays[k + "_rgb"][keep]
            # The layer key includes the actual clipped points, so reframing,
            # relabeling or removing a surface cannot leave a previous mesh behind.
            digest = blake2b(xyz.tobytes(), digest_size=16)
            digest.update(colors.tobytes())
            revision = digest.hexdigest()
            old = scene.objects.get(k)
            if old and old.get("map_revision") == revision:
                stats["reused_layers"].append(k)
                continue
            if old:
                bpy.data.objects.remove(old, do_unlink=True)
            if len(xyz):
                colors = (colors / 255.) ** 2.2
                if k == "scene":
                    colors = colors * .32 + [.045, .062, .085]
                layer = points(k, xyz, colors, .008 if k == "scene" else .003,
                               gold if k == "target" else rgb)
                layer["map_revision"] = revision
            if old is not None or len(xyz):
                stats["updated_layers"].append(k)
        for k in arrays.files:
            if k.endswith("_v"):
                mesh(k[:-2], arrays[k], arrays[k[:-2] + "_f"], tips if k.startswith("rubber") else grip)
        if "load" in arrays:
            points("Carried surface (estimated)", arrays["load"], arrays["load_rgb"], .003,
                   material("carried", (.63, .22, 1.)))
    if sync:
        return stats
    path = cfg["path"]
    if len(path) > 1:
        curve = bpy.data.curves.new("Grasp centre path", 'CURVE')
        curve.dimensions, curve.bevel_depth = '3D', .0015
        spline = curve.splines.new('POLY')
        spline.points.add(len(path) - 1)
        for pt, p in zip(spline.points, path):
            pt.co = (*p, 1)
        curve.materials.append(material("path", (.7, .47, 1.)))
        bpy.context.collection.objects.link(bpy.data.objects.new(curve.name, curve))
    points("grasp center", np.array([path[-1]]), np.ones((1, 3)), .004, rgb)
    if cfg["focus"]:
        points("focus", np.array([cfg["focus"]]), np.ones((1, 3)), .006, material("focus", (1., .04, .45)))

    if not scene.camera:
        obj = bpy.data.objects.new("Inspection", bpy.data.cameras.new("Inspection"))
        bpy.context.collection.objects.link(obj)
        scene.camera = obj
    obj = scene.camera
    camera = obj.data
    camera.type, camera.ortho_scale = 'ORTHO', span
    for index, (az, el) in enumerate([(-90, 90), (0, 0), (cfg["azimuth"], cfg["elevation"])]):
        # Top: +X right, +Y up. Side: +Y right, +Z up. Orbit azimuth measured from +X.
        obj.rotation_euler = (math.radians(90-el), 0, math.radians(90+az))
        obj.location = center + obj.rotation_euler.to_matrix() @ Vector((0, 0, span * 2))
        scene.render.filepath = str(folder / f"view{index}.png")
        bpy.ops.render.render(write_still=True)
    if cfg.get("cameras"):
        # Native pinhole RGB-D coordinates, +Z forward and +Y down.
        # Isolate target/load so neither sparse generic geometry nor the hand
        # obscures a discrepancy in the object silhouette.
        for item in scene.objects:
            item.hide_render = item.name not in (cfg.get("target_layer", "target"), "Inspection")
        original = obj.matrix_world.copy()
        camera.type = 'PERSP'
        camera.sensor_fit = 'HORIZONTAL'
        camera.clip_start = .005
        for key, spec in cfg["cameras"].items():
            if key not in ("head", "wrist"):
                raise ValueError("Unknown camera")
            w, h = spec["width"], spec["height"]
            K = np.asarray(spec["K"])
            fx, fy = K[0,0], K[1,1]
            scene.render.resolution_x, scene.render.resolution_y = w, h
            scene.render.pixel_aspect_x = max(1., fy / fx)
            scene.render.pixel_aspect_y = max(1., fx / fy)
            camera.lens = fx * camera.sensor_width / w
            camera.shift_x = (w / 2 - .5 - K[0,2]) / w
            camera.shift_y = (K[1,2] + .5 - h / 2) * fx / (fy * w)
            obj.matrix_world = Matrix((np.asarray(spec["pose"]) @ np.diag([1,-1,-1,1])).tolist())
            scene.render.filepath = str(folder / f"{key}_map.png")
            bpy.ops.render.render(write_still=True)
        for item in scene.objects:
            item.hide_render = False
        obj.matrix_world = original
        camera.type = 'ORTHO'
        camera.sensor_fit = 'AUTO'
        camera.shift_x = camera.shift_y = 0.
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
        scene.render.resolution_x = scene.render.resolution_y = side
    if not save:
        return stats
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                space.region_3d.view_location = center
                space.region_3d.view_distance = span
                space.shading.color_type = "MATERIAL"
                space.overlay.show_overlays = False
    scene.render.filepath = "//inspection.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "workspace.blend"), compress=True)


if __name__ == "__main__":
    if sys.argv[-2] == "--serve":
        root = Path(sys.argv[-1]).resolve()
        for line in sys.stdin:
            try:
                message = json.loads(line)
                sync = bool(message.get("sync"))
                path = (root / ("live.npz" if sync else message["spec"])).resolve()
                path.relative_to(root)
                result = main(path, save=False, sync=sync)
            except Exception as exc:
                result = {"error": str(exc)}
            print("@@RESULT " + json.dumps(result), flush=True)
    else:
        main(Path(sys.argv[-1]))
