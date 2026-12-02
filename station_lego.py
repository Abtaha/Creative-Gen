"""Studded toy-brick geometry for the repeating CreativeGen station bay."""

import math

import bpy
import numpy as np

PITCH = 0.25  # 40 stud units per 10 m bay, in scene coordinates.
GAP = 0.014
PALETTE = {
    "cream": (0.82, 0.65, 0.38),
    "blue": (0.018, 0.13, 0.47),
    "teal": (0.012, 0.43, 0.51),
    "red": (0.67, 0.033, 0.022),
    "yellow": (0.97, 0.47, 0.017),
    "dark": (0.034, 0.060, 0.096),
    "gray": (0.17, 0.22, 0.28),
    "tile": (0.30, 0.37, 0.42),
    "white": (0.83, 0.87, 0.89),
    "light": (0.72, 0.88, 1.0),
}
FACE_NAMES = list(PALETTE) + ["relief-0", "relief-1", "relief-2", "relief-3"]


def relief(source):
    """Take four plastic swatches and a brick layout from the source ceiling."""
    with np.load(source, allow_pickle=False) as data:
        x, down, depth = data["positions"].T
        mask = (abs(x) < 5.45) & (down < -2) & (depth > 7.4) & (depth < 10.1)
        colors = np.asarray(data["colors"][mask], dtype=float) / 255
        x, depth = x[mask], depth[mask]
    if not len(colors):
        raise ValueError("The source scene contains no station ceiling samples.")
    luma = colors @ [0.2126, 0.7152, 0.0722]
    order = np.argsort(luma, kind="stable")
    palette = []
    for group in np.array_split(colors[order], 4):
        srgb = np.median(group if len(group) else colors, axis=0)
        linear = np.where(srgb < 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        palette.append(tuple(0.68 * linear + [0.028, 0.042, 0.060]))
    # Bin the sampled world positions onto the same grid as the molded vault.
    ix = np.clip(np.rint(2*x).astype(int) + 11, 0, 22)
    iy = np.clip(((depth-7.4)/2.7*10).astype(int), 0, 9)
    cells = ix*10 + iy
    mass = np.bincount(cells, minlength=230)
    total = np.bincount(cells, weights=luma, minlength=230)
    means = np.divide(total, mass, out=np.full(230, np.median(luma)), where=mass > 0)
    layout = np.searchsorted(np.quantile(luma, [0.25, 0.50, 0.75]), means)
    return palette, layout.reshape(23, 10)


class BayMesh:
    def __init__(self):
        self.vertices, self.faces, self.face_materials = [], [], []

    def append(self, vertices, faces, color):
        offset = len(self.vertices)
        self.vertices.extend(vertices)
        self.faces.extend(tuple(offset + i for i in face) for face in faces)
        self.face_materials.extend([FACE_NAMES.index(color)] * len(faces))

    def box(self, x, y, z, w, d, h, color):
        vertices = [(x + a*w/2, y + b*d/2, z + c*h/2) for c in (-1, 1)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.append(vertices, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                               (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], color)

    def stud(self, x, y, z, color, axis="top"):
        n, radius, height = 12, 0.076, 0.050
        vertices = []
        for end in (-0.006, height):
            for j in range(n):
                angle = math.tau*j/n
                u, v = radius*math.cos(angle), radius*math.sin(angle)
                dx, dy, dz = {"top": (u, v, end), "front": (u, -end, v),
                              "down": (u, -v, -end)}[axis]
                vertices.append((x+dx, y+dy, z+dz))
        faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
        faces += [(i, (i+1)%n, (i+1)%n+n, i+n) for i in range(n)]
        self.append(vertices, faces, color)

    def plate(self, x, y, top, nx, ny, color, *, height=0.10, studs=True):
        self.box(x, y, top-height/2, nx*PITCH-GAP, ny*PITCH-GAP, height, color)
        if studs:
            for i in range(nx):
                for j in range(ny):
                    self.stud(x+(i-(nx-1)/2)*PITCH, y+(j-(ny-1)/2)*PITCH, top, color)

    def warp(self, twist, period):
        points = np.asarray(self.vertices)
        x, y, z = points.T.copy()
        theta = twist * y / period
        return np.column_stack((np.cos(theta)*x-np.sin(theta)*z, y,
                                np.sin(theta)*x+np.cos(theta)*z))


def build_bay(roof, floor, period, layout):
    b = BayMesh()
    # Main sidewalls: offset the masonry bond every other course.
    for side in (-1, 1):
        for row in range(15):
            for col in range(10):
                y = -4.5 + col + (0.5 if row % 2 else 0.0)
                z = floor + 0.15 + row * 0.30
                tone = {0: "dark", 1: "blue", 2: "teal", 8: "red", 9: "blue",
                        12: "blue", 13: "dark", 14: "dark"}.get(row, "cream")
                b.box(side*5.55, y, z, 0.40, 1-GAP, 0.30-GAP, tone)
        # Platform plates, bright studded safety strips, and power rails.
        for col in range(10):
            y = -4.5 + col
            b.plate(side*1.48, y, floor, 2, 4, "yellow")
            for x, tone in ((2.23, "gray"), (3.23, "tile"), (4.23, "gray"), (5.23, "tile")):
                b.plate(side*x, y, floor, 4, 4, tone, studs=(x == 2.23 or x == 4.23))
            b.box(side*0.74, y, floor-0.39, 0.12, 1-GAP, 0.10, "dark")
            b.box(side*0.74, y, floor-0.33, 0.064, 1-GAP, 0.04, "white")
        # Alternating color brickwork on each thick pier.
        for row in range(17):
            tone = "red" if row in (3, 4, 12) else ("blue" if row % 4 else "teal")
            z = floor + 0.15 + row*0.30
            b.box(side*4.67, 0, z, 0.83 if row%2 else 0.91, 0.97, 0.30-GAP, tone)
            if row % 2 == 0:
                for x in (-0.25, 0.0, 0.25):
                    b.stud(side*4.67+x, -0.485, z, tone, axis="front")
        # Molded metro emblem and two stud fasteners, visible from the approach.
        sx, sy, sz = side*3.80, -0.61, 1.58
        b.box(sx, sy, sz, 0.91, 0.16, 0.60, "blue")
        b.box(side*4.24, -0.50, sz, 0.34, 0.28, 0.16, "dark")
        emblem = ("10001", "11011", "10101", "10001", "10001")
        for row, pixels in enumerate(emblem):
            for col, pixel in enumerate(pixels):
                if pixel == "1":
                    b.box(sx+(col-2)*0.080, sy-0.092, sz+(2-row)*0.080,
                          0.077, 0.034, 0.077, "white")
        for dx in (-0.34, 0.34):
            b.stud(sx+dx, sy-0.079, sz, "yellow", axis="front")
        # Two toy-scale benches assembled from contrasting plates.
        for y in (-2.75, 2.75):
            for dy in (-0.63, 0.63):
                b.box(side*3.98, y+dy, floor+0.24, 0.52, 0.26, 0.46, "red")
            b.plate(side*3.95, y, floor+0.52, 3, 7, "teal", height=0.13)
            b.box(side*4.24, y, floor+0.75, 0.17, 1.74, 0.43, "teal")
    for col in range(20):
        y = -4.75 + col*0.5
        b.plate(0, y, floor-0.54, 8, 1, "dark", height=0.17)
    b.box(0, 0, floor-0.73, 2.48, period-GAP, 0.16, "gray")

    # Stepped vault, with an inset relief tiled from the generative world.
    for ix in range(-11, 12):
        x = ix*0.5
        underside = round(float(roof(x))/0.15)*0.15
        for iy in range(10):
            y = -4.5+iy
            tone = f"relief-{layout[ix+11, iy]}"
            b.box(x, y, underside+0.235, 0.50-GAP, 1-GAP, 0.49, tone)
            if (ix+iy) % 3 == 0:
                for dy in (-0.25, 0.25):
                    b.stud(x, y+dy, underside-0.01, tone, axis="down")
        if abs(x) <= 4.75:
            tone = "yellow" if ix % 5 == 0 else ("red" if ix % 5 == 1 else "blue")
            b.box(x, 0, underside-0.10, 0.50-GAP, 1.16, 0.37, tone)
            b.stud(x, -0.58, underside-0.10, tone, axis="front")
        if abs(x) <= 4.25 and ix % 2 == 0:
            for y in (-2.5, 2.5):
                b.box(x, y, underside-0.11, 0.90, 0.24, 0.23, "white")
                b.box(x, y, underside-0.24, 0.75, 0.17, 0.045, "light")
    return b


def build_lego_station(source, roof, floor, period, bays, twist):
    swatches, layout = relief(source)
    b = build_bay(roof, floor, period, layout)
    mesh = bpy.data.meshes.new("One molded station bay")
    mesh.from_pydata(b.warp(twist, period).tolist(), [], b.faces)
    palette = {**PALETTE, **dict(zip(FACE_NAMES[-4:], swatches))}
    for name in FACE_NAMES:
        color = (*palette[name], 1.0)
        material = bpy.data.materials.new(name)
        material.diffuse_color = color
        material.use_nodes = True
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.28
        bsdf.inputs["Coat Weight"].default_value = 0.22
        if name == "light":
            bsdf.inputs["Emission Color"].default_value = color
            bsdf.inputs["Emission Strength"].default_value = 3.5
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", b.face_materials)
    mesh.update()
    first = bpy.data.objects.new("Molded bay 0", mesh)
    bpy.context.collection.objects.link(first)
    bevel = first.modifiers.new("Molded edge highlights", "BEVEL")
    bevel.width, bevel.segments, bevel.limit_method = 0.013, 2, "ANGLE"
    bevel.harden_normals = True
    bpy.context.view_layer.objects.active = first
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    for i in range(-2, bays-2):
        if i == 0:
            continue
        obj = first.copy()
        obj.name = f"Molded bay {i}"
        obj.location.y = i*period
        obj.rotation_euler.y = -i*twist
        bpy.context.collection.objects.link(obj)
