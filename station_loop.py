"""A looping Blender shot through a repeating bay built from the station study."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_spheres import WORLD_BASIS, build_geometry


PERIOD = 10.0
HALF_WIDTH = 5.7
FLOOR = -2.0


def roof(x):
    return 1.55 + 2.95 * np.sqrt(np.maximum(0, 1 - (x / HALF_WIDTH) ** 2))


def grid(a, b, step):
    return np.arange(a + step / 2, b, step)


def surface(a, b, coordinates):
    u, v = np.meshgrid(a, b, indexing="ij")
    return np.column_stack([np.broadcast_to(value, u.shape).ravel() for value in coordinates(u, v)])


def bay(source):
    rng = np.random.default_rng(42)
    architecture, lights = [], []

    def add(destination, xyz, rgb, radius, jitter=0.0):
        count = len(xyz)
        coordinates = xyz + rng.uniform(-jitter, jitter, xyz.shape)
        colors = np.broadcast_to(rgb, (count, 3)).astype(float)
        colors = np.clip(colors * rng.uniform(0.82, 1.16, (count, 1)), 0, 255)
        destination.append((coordinates, colors.astype(np.uint8), np.full(count, radius)))

    y = grid(-PERIOD / 2, PERIOD / 2, 0.29)
    x = grid(-HALF_WIDTH, HALF_WIDTH, 0.30)
    add(architecture, surface(x, y, lambda a, b: (a, b, roof(a))), (52, 72, 91), 0.088, 0.07)
    for side in (-1, 1):
        x = side * grid(1.32, HALF_WIDTH, 0.24)
        add(architecture, surface(x, y, lambda a, b: (a, b, FLOOR)), (102, 111, 123), 0.095, 0.032)
        z = grid(FLOOR, 1.55, 0.26)
        add(architecture, surface(y, z, lambda a, b: (side * HALF_WIDTH, a, b)), (54, 73, 93), 0.092, 0.055)
        stripe = grid(-PERIOD / 2, PERIOD / 2, 0.15)
        add(lights, np.column_stack((np.full(len(stripe), side * 1.31), stripe, np.full(len(stripe), FLOOR))),
            (80, 184, 225), 0.053)
        add(architecture, np.column_stack((np.full(len(stripe), side * 0.7), stripe, np.full(len(stripe), FLOOR - 0.48))),
            (157, 188, 211), 0.064)
        # A row of illuminated beads forms each sign band.
        for height in (0.19, 0.42):
            sign_y = grid(-3.4, -1.3, 0.17)
            add(lights, np.column_stack((np.full(len(sign_y), side * 5.61), sign_y, np.full(len(sign_y), height))),
                (255, 140, 37), 0.056)
        # Round piers connect the two platform levels to the overhead rib.
        angle = np.arange(20) * math.tau / 20
        z = grid(FLOOR, 2.96, 0.18)
        for center_y in (-0.21, 0.21):
            add(architecture, surface(angle, z, lambda a, b: (
                side * 5.08 + 0.37 * np.cos(a), center_y + 0.38 * np.sin(a), b,
            )), (162, 113, 79), 0.113, 0.022)

    # Two structural ribs and one illuminated inner rim read as a repeated arch.
    x = grid(-5.27, 5.27, 0.11)
    for center_y in (-0.28, 0.0, 0.28):
        for offset in (-0.25, -0.06, 0.13):
            xyz = np.column_stack((x, np.full(len(x), center_y), roof(x) + offset))
            add(architecture, xyz, (169, 125, 93), 0.116, 0.033)
    rim_x = grid(-5.21, 5.21, 0.135)
    add(lights, np.column_stack((rim_x, np.full(len(rim_x), -0.32), roof(rim_x) - 0.39)),
        (255, 155, 62), 0.077)
    for edge in (-2.5, 2.5):
        x = grid(-4.8, 4.8, 0.23)
        add(lights, np.column_stack((x, np.full(len(x), edge), roof(x) - 0.18)),
            (34, 101, 156), 0.042)
    for sleeper in grid(-PERIOD / 2, PERIOD / 2, 0.64):
        x = grid(-1.08, 1.08, 0.23)
        add(architecture, np.column_stack((x, np.full(len(x), sleeper), np.full(len(x), FLOOR - 0.64))),
            (94, 104, 118), 0.102, 0.021)

    # Preserve the seed station's mottled ceiling color and lateral structure as a relief panel.
    with np.load(source, allow_pickle=False) as data:
        positions, colors = data["positions"], data["colors"]
    ceiling = (positions[:, 1] < -2) & (positions[:, 2] > 7.4) & (positions[:, 2] < 10.1)
    candidates = np.flatnonzero(ceiling & (np.abs(positions[:, 0]) < 5.45))
    if not len(candidates):
        raise ValueError("The source scene contains no station ceiling samples.")
    ids = rng.choice(candidates, min(1900, len(candidates)), replace=False)
    x, down, depth = positions[ids].T
    y = (depth - 7.4) / 2.7 * 8.8 - 4.4
    z = roof(x) - 0.13 + 0.025 * down
    add(architecture, np.column_stack((x, y, z)), colors[ids], 0.093, 0.018)
    return architecture, lights


def tile(groups, bays, twist):
    xyz, rgb, spacing = (np.concatenate(items) for items in zip(*groups))
    offsets = np.arange(-2, bays - 2, dtype=float)[:, None, None] * [0, PERIOD, 0]
    locations = (xyz[None] + offsets).reshape(-1, 3)
    if twist:
        x, y, z = locations.T.copy()
        theta = twist * y / PERIOD
        c, s = np.cos(theta), np.sin(theta)
        locations[:, 0], locations[:, 2] = c * x - s * z, s * x + c * z
    locations = locations @ WORLD_BASIS[:3, :3]
    count = len(locations)
    arrays = {"positions": locations, "colors": np.tile(rgb, (bays, 1)),
              "spacing": np.tile(spacing, bays), "generated": np.zeros(count, bool),
              "confidence": np.ones(count), "keyframe": np.zeros(count)}
    if twist:
        arrays["rotation"] = np.column_stack((np.zeros(count), -theta, np.zeros(count)))
    return arrays


def add_strings(bays, twist):
    fixtures = []
    for index in range(-2, bays - 2):
        for x, energy, color in (
            (-2.9, 660, (0.18, 0.52, 1.0)), (2.9, 860, (1.0, 0.48, 0.20)),
        ):
            light = bpy.data.lights.new("Bay light", "AREA")
            light.energy, light.color, light.size = energy, color, 3.1
            obj = bpy.data.objects.new("Bay light", light)
            bpy.context.collection.objects.link(obj)
            position = Vector((x, index * PERIOD - 1.45, 3.45))
            rotation = Matrix.Rotation(-twist * position.y / PERIOD, 3, "Y")
            obj.location = rotation @ position
            obj.rotation_euler = rotation.to_euler()
            fixtures.append((light, energy, -1 if x < 0 else 1))
    return fixtures


def pose(camera, t, twist):
    angle = math.tau * t
    position = Vector((0.30 * math.sin(angle), -3.5 + PERIOD * t, -0.32 + 0.12 * math.sin(angle)))
    aim = Vector((-0.16 * math.sin(angle), position.y + 12, -0.42))
    rotation = Matrix.Rotation(-twist * position.y / PERIOD, 3, "Y")
    camera.location = rotation @ position
    camera.rotation_euler = (rotation @ (aim - position).to_track_quat("-Z", "Y").to_matrix()).to_euler()


def encode(output, fps, filename):
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
        "-i", str(output / "frames/%05d.png"), "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", str(output / filename),
    ], check=True)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    frames = args.output / "frames"
    frames.mkdir(exist_ok=True)
    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("output", "proof")
    }
    config = args.output / "settings.json"
    if config.exists() and {"twist": 0, "style": "spheres", "no_denoise": False, **json.loads(config.read_text())} != settings:
        raise ValueError("Resume requires the original render settings.")
    config.write_text(json.dumps(settings, indent=2) + "\n")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Void")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.55
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = not args.no_denoise
    scene.cycles.max_bounces = 1
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.fps = args.fps
    camera = bpy.data.cameras.new("Continuous camera")
    camera.lens = 23
    camera.clip_end = (args.bays - 4.2) * PERIOD
    obj = bpy.data.objects.new("Continuous camera", camera)
    bpy.context.collection.objects.link(obj)
    scene.camera = obj

    twist = math.radians(args.twist)
    if args.style == "lego":
        from station_lego import build_lego_station

        build_lego_station(args.world / "final.npz", roof, FLOOR, PERIOD, args.bays, twist)
        scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.15
        scene.cycles.max_bounces = 3
    else:
        architecture, lights = bay(args.world / "final.npz")
        for groups, style in (
            (architecture, {"desaturate": 0.12, "roughness": 0.37, "metal": 0.22, "glow": 0.09}),
            (lights, {"desaturate": 0.0, "roughness": 0.31, "metal": 0.0, "glow": 3.2}),
        ):
            arrays = tile(groups, args.bays, twist)
            options = SimpleNamespace(preset="loop", provenance=True, sphere_scale=1 / 0.9,
                                      growth=False, subdivisions=1 if groups is architecture else 2)
            build_geometry(arrays, len(arrays["positions"]), options, style)
    fixtures = add_strings(args.bays, twist)

    count = round(args.seconds * args.fps)
    timeline = [(frames / f"{i + 1:05d}.png", i / count) for i in range(count)]
    # Render the exact virtual endpoint separately. It is deliberately excluded
    # from the timeline so the loop takes a normal forward step at the join.
    checks = [(args.output / "start.png", 0), (args.output / "mid.png", 0.5), (args.output / "endpoint.png", 1)]
    for path, t in checks if args.proof else timeline + checks:
        if path.exists():
            continue
        pose(obj, t, twist)
        for light, energy, side in fixtures:
            light.energy = energy * (1 + side * 0.26 * math.sin(math.tau * t))
        file = path.with_name(f".{path.name}")
        scene.render.filepath = str(file.resolve())
        bpy.ops.render.render(write_still=True)
        file.replace(path)
    if not args.proof:
        encode(args.output, args.fps, "loop.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-stream_loop", "1",
            "-i", str(args.output / "loop.mp4"), "-c", "copy",
            "-movflags", "+faststart", str(args.output / "two-cycles.mp4"),
        ], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--world", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--width", type=int, default=576)
    cli.add_argument("--height", type=int, default=324)
    cli.add_argument("--samples", type=int, default=10)
    cli.add_argument("--fps", type=int, default=15)
    cli.add_argument("--seconds", type=float, default=8)
    cli.add_argument("--bays", type=int, default=12)
    cli.add_argument("--twist", type=float, default=0, help="Helical rotation in degrees per bay.")
    cli.add_argument("--style", choices=("lego", "spheres"), default="lego",
                     help="Choose the toy-brick station (default) or the original bead style.")
    cli.add_argument("--no-denoise", action="store_true",
                     help="Disable Cycles denoising on builds without OpenImageDenoise.")
    cli.add_argument("--proof", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if min(args.width, args.height, args.samples, args.fps) < 1 or args.width % 2 or args.height % 2:
        cli.error("Use positive even image dimensions and positive samples and fps.")
    if not math.isfinite(args.twist):
        cli.error("Twist must be finite.")
    if args.bays < 7 or not math.isfinite(args.seconds) or round(args.seconds * args.fps) < 2:
        cli.error("Use at least seven bays and two frames.")
    run(args)
