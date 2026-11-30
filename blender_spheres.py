"""Headless Blender film rendering from persistent world geometry."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


PRESETS = {
    "archive": {"desaturate": 0.0, "roughness": 0.72, "metal": 0.0, "glow": 0.36, "light": 360},
    "porcelain": {"desaturate": 1.0, "roughness": 0.31, "metal": 0.0, "glow": 0.12, "light": 720},
    "memory": {"desaturate": 0.55, "roughness": 0.47, "metal": 0.08, "glow": 0.64, "light": 210},
    "infrastructure": {"desaturate": 0.38, "roughness": 0.47, "metal": 0.16, "glow": 0.29, "light": 560},
    "sodium": {"desaturate": 0.45, "roughness": 0.36, "metal": 0.16, "glow": 0.18, "light": 1050,
               "palette": ((0.30, 0.44, 0.67), (1.0, 0.67, 0.30)),
               "lights": ((1.0, 0.42, 0.13), (0.21, 0.49, 1.0))},
    "glaze": {"desaturate": 1.0, "roughness": 0.24, "metal": 0.26, "glow": 0.12, "light": 1550,
              "palette": ((0.25, 0.66, 0.90), (1.0, 0.69, 0.35)), "lift": 0.20,
              "lights": ((0.17, 0.58, 1.0), (1.0, 0.64, 0.24))},
    "afterimage": {"desaturate": 1.0, "roughness": 0.36, "metal": 0.1, "glow": 0.30, "light": 1160,
                   "palette": ((0.27, 0.58, 1.0), (1.0, 0.56, 0.19)), "lift": 0.08,
                   "lights": ((0.26, 0.54, 1.0), (1.0, 0.51, 0.17))},
}
WORLD_BASIS = np.array([[1., 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
OPTICAL_BASIS = np.diag([1., -1, -1, 1])


def to_linear(rgb):
    rgb = rgb.astype(np.float32) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def subdivide_path(entries, frames, start, end):
    # Use eased rigid segments, including exact endpoints and without overshoot.
    coordinates = np.linspace(start * (len(entries) - 1), end * (len(entries) - 1), frames)
    for pos in coordinates:
        i = min(int(pos), len(entries) - 2)
        blend = pos - i
        blend = blend * blend * (3 - 2 * blend)
        first, second = entries[i], entries[i + 1]
        a, b = first["motion"], second["motion"]
        yaw = (b["yaw"] - a["yaw"] + 180) % 360 - 180
        motion = (
            a["forward"] + blend * (b["forward"] - a["forward"]),
            a["lateral"] + blend * (b["lateral"] - a["lateral"]),
            a["yaw"] + blend * yaw,
        )
        generation = first["keyframe"] + blend * (second["keyframe"] - first["keyframe"])
        yield motion, generation


def sample_world(path, args):
    with np.load(path, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in ("positions", "colors", "spacing", "confidence", "generated", "keyframe")}
    positions = arrays["positions"]
    ids = np.arange(len(positions))
    if args.voxel > 0:
        _, ids = np.unique(np.floor(positions / args.voxel).astype(np.int32), axis=0, return_index=True)
        ids.sort()
    if len(ids) > args.points:
        ids = np.sort(np.random.default_rng(args.seed).choice(ids, args.points, replace=False))
    return {key: value[ids] for key, value in arrays.items()}, len(positions)


def attribute(mesh, name, values, kind="FLOAT", prop="value"):
    attr = mesh.attributes.new(name=name, type=kind, domain="POINT")
    attr.data.foreach_set(prop, np.asarray(values, dtype=np.float32).ravel())


def make_material(style):
    material = bpy.data.materials.new("Colored ceramic")
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    color = tree.nodes.new("ShaderNodeAttribute")
    color.attribute_name = "sphere_color"
    tree.links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(color.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = style["glow"]
    bsdf.inputs["Metallic"].default_value = style["metal"]
    bsdf.inputs["Roughness"].default_value = style["roughness"]
    return material


def build_geometry(arrays, population, args, style):
    position = arrays["positions"] @ WORLD_BASIS[:3, :3].T
    colors = to_linear(arrays["colors"])
    conf = arrays["confidence"].clip(0, 1)
    gray = (colors @ [0.2126, 0.7152, 0.0722])[:, None]
    if args.preset == "porcelain":
        gray = 0.52 + 0.28 * gray
    colors = colors * (1 - style["desaturate"]) + gray * style["desaturate"]
    if "palette" in style:
        cool, warm = np.asarray(style["palette"])
        # Source points take the cool glaze. Successive additions retain a warmer edge.
        accent = np.where(arrays["generated"], 0.95, 0.20 + 0.52 * gray[:, 0])
        tint = cool + accent[:, None] * (warm - cool)
        colors = (colors + style.get("lift", 0)) * tint
    if args.provenance:
        colors *= (0.44 + 0.56 * conf[:, None])
    radii = arrays["spacing"] * args.sphere_scale * math.sqrt(population / len(position))
    if args.provenance:
        radii *= np.where(arrays["generated"], 1.18 + 0.21 * (1 - conf), 0.9)
        radii *= 0.6 + 0.4 * conf
    else:
        radii.fill(np.median(radii))
    radii = radii.clip(0.004, 0.22)
    mesh = bpy.data.meshes.new("World particles")
    mesh.vertices.add(len(position))
    mesh.vertices.foreach_set("co", position.astype(np.float32).ravel())
    mesh.update()
    attribute(mesh, "sphere_color", np.column_stack((colors, np.ones(len(colors)))), "FLOAT_COLOR", "color")
    attribute(mesh, "radius_m", radii)
    attribute(mesh, "generation", arrays["keyframe"])
    if "rotation" in arrays:
        attribute(mesh, "sphere_euler", arrays["rotation"], "FLOAT_VECTOR", "vector")
    obj = bpy.data.objects.new("Stations", mesh)
    bpy.context.collection.objects.link(obj)
    modifier = obj.modifiers.new("Architecture as spheres", "NODES")
    group = bpy.data.node_groups.new("Persistent architectural particles", "GeometryNodeTree")
    modifier.node_group = group
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    source, output = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")

    radius = nodes.new("GeometryNodeInputNamedAttribute")
    radius.data_type = "FLOAT"
    radius.inputs["Name"].default_value = "radius_m"
    active_radius = radius.outputs["Attribute"]
    reveal = None
    if args.growth:
        generation = nodes.new("GeometryNodeInputNamedAttribute")
        generation.data_type = "FLOAT"
        generation.inputs["Name"].default_value = "generation"
        reveal = nodes.new("ShaderNodeValue")
        reveal.label = "Current generation"
        sub = nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        links.new(reveal.outputs[0], sub.inputs[0])
        links.new(generation.outputs["Attribute"], sub.inputs[1])
        smooth = nodes.new("ShaderNodeMapRange")
        smooth.interpolation_type = "SMOOTHSTEP"
        smooth.inputs["From Min"].default_value = -0.85
        smooth.inputs["From Max"].default_value = 0.0
        links.new(sub.outputs[0], smooth.inputs["Value"])
        scale = nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        links.new(active_radius, scale.inputs[0])
        links.new(smooth.outputs["Result"], scale.inputs[1])
        active_radius = scale.outputs[0]

    ico = nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 1.0
    ico.inputs["Subdivisions"].default_value = args.subdivisions
    shaded = nodes.new("GeometryNodeSetShadeSmooth")
    links.new(ico.outputs["Mesh"], shaded.inputs["Geometry"])
    inst = nodes.new("GeometryNodeInstanceOnPoints")
    links.new(source.outputs["Geometry"], inst.inputs["Points"])
    links.new(shaded.outputs["Geometry"], inst.inputs["Instance"])
    links.new(active_radius, inst.inputs["Scale"])
    if "rotation" in arrays:
        euler = nodes.new("GeometryNodeInputNamedAttribute")
        euler.data_type = "FLOAT_VECTOR"
        euler.inputs["Name"].default_value = "sphere_euler"
        rotation = nodes.new("FunctionNodeEulerToRotation")
        links.new(euler.outputs["Attribute"], rotation.inputs[0])
        links.new(rotation.outputs[0], inst.inputs["Rotation"])
    if reveal is not None:
        show = nodes.new("ShaderNodeMath")
        show.operation = "GREATER_THAN"
        show.inputs[1].default_value = 0.0
        links.new(active_radius, show.inputs[0])
        links.new(show.outputs[0], inst.inputs["Selection"])
    realize = nodes.new("GeometryNodeRealizeInstances")
    links.new(inst.outputs["Instances"], realize.inputs["Geometry"])
    finish = nodes.new("GeometryNodeSetMaterial")
    finish.inputs["Material"].default_value = make_material(style)
    links.new(realize.outputs["Geometry"], finish.inputs["Geometry"])
    links.new(finish.outputs["Geometry"], output.inputs["Geometry"])
    return reveal


def camera_matrix(reference, motion):
    forward, lateral, yaw = motion
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    local = np.array([[c, 0, s, lateral], [0, 1, 0, 0], [-s, 0, c, forward], [0, 0, 0, 1]])
    return WORLD_BASIS @ reference @ local @ OPTICAL_BASIS


def validate_camera(scene, obj, calibration):
    k = calibration["intrinsics"]
    reference = np.array(calibration["camera_to_world"])
    obj.matrix_world = Matrix(camera_matrix(reference, (0, 0, 0)))
    bpy.context.view_layer.update()
    error = 0.0
    for u, v in ((k["cx"], k["cy"]), (k["width"] * 0.2, k["height"] * 0.8)):
        x, y = (u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"]
        world = WORLD_BASIS @ reference @ np.array([x * 3, y * 3, 3, 1])
        ndc = world_to_camera_view(scene, obj, Vector(world[:3]))
        sample_u, sample_v = ndc.x * k["width"] - 0.5, (1 - ndc.y) * k["height"] - 0.5
        error = max(error, abs(sample_u - u), abs(sample_v - v))
    if error >= 0.1:
        raise RuntimeError(f"Camera calibration error {error:.3g} pixels.")
    return error


def add_lighting(style):
    for i, y in enumerate((3.0, 8.0, 14.0, 20.0)):
        light = bpy.data.lights.new(f"Bay {i}", "AREA")
        light.energy = style["light"] * (1 - i * 0.13)
        light.size = 4.5
        light.color = style.get("lights", ((1.0, 0.91, 0.79), (0.91, 0.95, 1.0)))[i % 2]
        obj = bpy.data.objects.new(light.name, light)
        bpy.context.collection.objects.link(obj)
        obj.location = (-2.5 if i % 2 == 0 else 2.5, y, 3.9)
        obj.rotation_euler = (Vector((0, y + 1, 0)) - obj.location).to_track_quat("-Z", "Y").to_euler()


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frames").mkdir(exist_ok=True)
    settings_file = args.output / "settings.json"
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in ("output", "no_video")}
    if settings_file.exists():
        previous = {"height": None, "vertical_shift": 0.0, **json.loads(settings_file.read_text())}
        if previous != settings:
            raise ValueError("Resume uses different render settings. Choose a new output directory.")
    settings_file.write_text(json.dumps(settings, indent=2) + "\n")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Black void")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
    scene.view_settings.view_transform = "Standard"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    if args.metal:
        addon = bpy.context.preferences.addons["cycles"].preferences
        addon.compute_device_type = "METAL"
        addon.get_devices()
        for device in addon.devices:
            device.use = device.type == "METAL"
        scene.cycles.device = "GPU"
    scene.cycles.use_denoising = args.samples >= 8
    scene.cycles.max_bounces = 2
    # Growth changes the evaluated mesh every frame. Retaining its acceleration
    # data on this path increases memory pressure without reusing the geometry.
    scene.render.use_persistent_data = not args.growth
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    cal = json.loads((args.world / "camera.json").read_text())
    state = json.loads((args.world / "state.json").read_text())
    k = cal["intrinsics"]
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * k["height"] / k["width"] / 2) * 2
    scene.render.pixel_aspect_y = k["fx"] / k["fy"]
    camera = bpy.data.cameras.new("Calibrated camera")
    camera.sensor_fit = "HORIZONTAL"
    camera.lens = camera.sensor_width * k["fx"] / k["width"]
    camera.shift_x = (k["width"] / 2 - 0.5 - k["cx"]) / k["width"]
    camera.shift_y = (k["cy"] - k["height"] / 2 + 0.5) / k["width"]
    camera.clip_end = 150
    obj = bpy.data.objects.new("Camera", camera)
    bpy.context.collection.objects.link(obj)
    scene.camera = obj
    ref = np.array(cal["camera_to_world"])
    calibration_error = validate_camera(scene, obj, cal)
    if args.height is not None:
        scene.render.resolution_y = args.height
    camera.shift_y += args.vertical_shift
    arrays, population = sample_world(args.world / "final.npz", args)
    style = PRESETS[args.preset]
    reveal = build_geometry(arrays, population, args, style)
    add_lighting(style)
    count = max(1, round(args.seconds * args.fps))
    trajectory = state["trajectory"]
    if len(trajectory) == 1:
        trajectory = trajectory * 2
    if args.shot == "orbit":
        center = np.median(arrays["positions"], axis=0) @ WORLD_BASIS[:3, :3].T
    started = time.perf_counter()
    rendered = 0
    camera_path = subdivide_path(trajectory, count, args.start_fraction, args.end_fraction)
    for index, (motion, generation) in enumerate(camera_path, start=1):
        path = args.output / "frames" / f"{index:05d}.png"
        if path.is_file():
            continue
        t = (index - 1) / max(count - 1, 1)
        fraction = args.start_fraction + t * (args.end_fraction - args.start_fraction)
        if args.shot == "orbit":
            theta = math.radians(-45 + 110 * fraction)
            position = Vector(center + [13 * math.sin(theta), -13 * math.cos(theta), 4.5])
            quaternion = (Vector(center) - position).to_track_quat("-Z", "Y")
            obj.matrix_world = Matrix.Translation(position) @ quaternion.to_matrix().to_4x4()
        elif args.shot == "detail":
            position = Vector((2.2 + 1.1 * fraction, 4.2 + 2.7 * fraction, -0.25 + 0.55 * fraction))
            target = Vector((4.2, 8.5, 1.3))
            orientation = (target - position).to_track_quat("-Z", "Y")
            obj.matrix_world = Matrix.Translation(position) @ orientation.to_matrix().to_4x4()
        else:
            mat = Matrix(camera_matrix(ref, motion))
            mat @= Matrix.Rotation(math.radians(args.roll * math.sin(index / max(count, 1) * math.pi)), 4, "Z")
            obj.matrix_world = mat
        if reveal is not None:
            reveal.outputs[0].default_value = generation
        temporary = path.with_name(f".{path.name}")
        scene.render.filepath = str(temporary.resolve())
        bpy.ops.render.render(write_still=True)
        temporary.replace(path)
        rendered += 1
    if not args.no_video:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-framerate", str(args.fps),
            "-i", str(args.output / "frames" / "%05d.png"), "-frames:v", str(count),
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "19", "-movflags", "+faststart",
            str(args.output / "film.mp4"),
        ], check=True)
    (args.output / "render.json").write_text(json.dumps({
        "calibration_max_px": calibration_error, "sphere_count": len(arrays["positions"]),
        "seconds": time.perf_counter() - started, "new_frames": rendered, "frames": count,
        "preset": args.preset, "width": args.width, "height": scene.render.resolution_y, "fps": args.fps,
        "samples": args.samples, "growth": args.growth, "provenance": args.provenance,
    }, indent=2) + "\n")


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="infrastructure")
    parser.add_argument("--shot", choices=("path", "detail", "orbit"), default="path")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, help="Optional centered vertical crop for a wide frame.")
    parser.add_argument("--vertical-shift", type=float, default=0.0, help="Vertical reframing in sensor widths.")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--points", type=int, default=55_000)
    parser.add_argument("--voxel", type=float, default=0.0)
    parser.add_argument("--sphere-scale", type=float, default=0.52)
    parser.add_argument("--subdivisions", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--roll", type=float, default=0)
    parser.add_argument("--start-fraction", type=float, default=0)
    parser.add_argument("--end-fraction", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--uniform", action="store_false", dest="provenance")
    parser.add_argument("--no-video", action="store_true")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    args = parser.parse_args(argv)
    if not 0 <= args.start_fraction <= args.end_fraction <= 1:
        parser.error("Path fractions must increase within [0, 1].")
    if min(args.points, args.samples, args.width, args.seconds, args.fps, args.sphere_scale) <= 0:
        parser.error("Render size, time, samples, sphere scale, and point budget must be positive.")
    if args.width % 2 or (args.height is not None and (args.height < 2 or args.height % 2)):
        parser.error("Use positive even image dimensions.")
    return args


if __name__ == "__main__":
    run(parse())
