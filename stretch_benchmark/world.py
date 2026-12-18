"""Compose a benchmark episode from the harness kitchen, Stretch and local object models."""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STRETCH = Path(os.environ.get("STRETCH_MUJOCO_DIR") or ROOT.parent / "stretch_mujoco").resolve()
ASSETS = STRETCH / "third_party/robocasa/robocasa/models/assets"


def catalogue():
    from .curriculum import catalogue as lessons
    original = {t["id"]: t for t in (json.loads(s) for s in
                (HERE / "tasks.jsonl").read_text(encoding="utf8").splitlines())}
    return {**original, **lessons()}


# (centre x, centre y, half-width, half-depth, surface z, contact geom).
# Subregions share their parent surface. Trays have independent physical bottoms.
ZONES = {
    "island": (1.35, -.15, .52, .90, .78, "island_top"),
    "center": (1.35, -.15, .32, .38, .78, "island_top"),
    "island_breakfast": (1.35, .47, .33, .22, .78, "island_top"),
    "table": (-1.96, -.98, .40, 1.38, .73, "table"),
    "table_end": (-1.96, -1.98, .37, .33, .73, "table"),
    "breakfast": (-1.96, -1.98, .37, .33, .73, "table"),
    "counter": (2.30, 2.18, 1.84, .37, .84, "counter_top"),
    "prep": (2.95, 2.10, .52, .24, .84, "counter_top"),
    "inner": (2.72, 2.32, 1.03, .14, .84, "counter_top"),
    "shelf": (1.65, -2.30, 1.58, .23, .59, "shelf"),
    "shelf_left": (2.44, -2.30, .75, .23, .59, "shelf"),
    "shelf_right": (.86, -2.30, .75, .23, .59, "shelf"),
    "yellow": (-1.96, -1.98, .33, .29, .75, "yellow"),
    "blue": (2.76, -2.30, .39, .20, .61, "blue"),
    "gray": (3.75, 2.13, .32, .26, .86, "gray"),
    "recycle": (.51, -2.30, .38, .20, .61, "recycle"),
}


def points(xs, ys):
    return [(x, y) for y in ys for x in xs]


# The first and last pairs on each long surface are separated for instance selection.
SLOTS = {
    "table": points([-1.88, -2.08], [.12, -.52, -1.16]),
    "island": points([1.19, 1.41], [-.77, -.17, .49]),
    "counter": [(1.72, 2.05), (1.92, 2.05), (2.27, 2.09), (2.67, 2.12),
                (3.10, 2.05), (3.31, 2.05)],
    "shelf": points([1.08, 1.30, 1.60, 1.87, 2.09, 2.23], [-2.28]),
    "toaster": [(1.29, 1.93)], "sink": [(.77, 1.97)],
    "far_island": [(1.73, .42)], "in_front": [(1.53, .0)], "behind_bottle": [(1.65, .0)],
    "center": [(1.35, -.36), (1.35, -.15), (1.35, .06)],
    "blue": [(2.58, -2.29), (2.84, -2.29)], "yellow": [(-1.96, -2.12), (-1.96, -1.87)],
    "recycle": [(.35, -2.30)],
    "island_edge": [(1.815, y) for y in [-.69, -.22, .33]],
    "table_edge": [(-1.62, y) for y in [-.17, -.72, -1.23]],
    "counter_edge": [(x, 1.87) for x in [1.78, 2.20, 2.66]],
    "overhang": [(x, 1.845) for x in [1.84, 2.20, 2.57]],
    "floor_island": [(.56, -.55), (.52, .25)], "far_floor": [(2.20, -.42)],
    "floor_table": [(-1.22, -.90), (-1.14, -1.35), (-1.21, -.48)],
    "floor_counter": [(2.08, 1.44), (2.51, 1.39), (2.94, 1.44)],
    "fridge_front": [(-.43, 1.49), (-.10, 1.36), (.16, 1.49)],
    "aisle": [(-.55, -.34), (-.85, -.52), (-1.08, -.68), (-1.29, -.80)],
}
PARENT = dict(toaster="counter", sink="counter", far_island="island", in_front="island",
              behind_bottle="island", island_edge="island", table_edge="table",
              counter_edge="counter", overhang="counter")


def source_surface(obj):
    key = PARENT.get(obj["source"], obj["source"])
    return ZONES[key][4:] if key in ZONES else (0., "floor")


def numbers(values):
    return " ".join(f"{v:.8g}" for v in values)


def box(world, name, pos, size, color, **kwargs):
    return ET.SubElement(world, "geom", name=name, type="box", pos=numbers(pos),
                         size=numbers(size), rgba=color, **kwargs)


def furniture(world, task):
    for key in ("table", "shelf"):
        x, y, w, d, z, _ = ZONES[key]
        box(world, key, (x, y, z-.025), (w, d, .025), ".58 .39 .24 1")
        for i, (dx, dy) in enumerate(points([.07-w, w-.07], [.07-d, d-.07])):
            box(world, f"{key}_leg{i}", (x+dx, y+dy, z/2), (.035, .035, z/2), ".38 .26 .18 1")
        if key == "shelf":
            box(world, "shelf_lower", (x, y, .18), (w, d, .025), ".58 .39 .24 1")
    used = {item.get(k) for item in task["objects"] for k in ("source", "goal")}
    colors = dict(yellow=".95 .73 .10 1", gray=".46 .46 .47 1",
                  blue=".12 .42 .86 1", recycle=".20 .60 .31 1")
    for name in sorted(used.intersection(colors)):
        x, y, w, d, z, _ = ZONES[name]
        box(world, name, (x,y,z-.01), (w,d,.01), colors[name])
        for i, sign in enumerate((-1, 1)):
            box(world, f"{name}_x{i}", (x+sign*(w-.005),y,z+.009), (.005,d,.009), colors[name])
            box(world, f"{name}_y{i}", (x,y+sign*(d-.005),z+.009), (w,.005,.009), colors[name])
    for name in sorted(used.intersection({"prep", "breakfast", "island_breakfast", "table_end"})):
        x,y,w,d,z,_ = ZONES[name]
        box(world, name+"_mat", (x,y,z+.0002), (w,d,.0002), ".63 .74 .56 1",
            contype="0", conaffinity="0")
    if "sink" in used:
        box(world, "sink_basin", (.77,2.32,.844), (.20,.13,.004), ".38 .44 .47 1")
    if task["id"] == "R14":
        box(world, "island_divider", (1.50,.36,.98), (.025,.27,.20), ".52 .38 .24 1")


def build(task):
    if "curriculum" in task:
        from .curriculum import build as build_lesson
        return build_lesson(task)
    from harness_sim.scene import add_fixture, stretch_xml
    robotdir = STRETCH / "stretch_mujoco/models"
    robot = stretch_xml(robotdir).getroot()
    robot.find("compiler").set("assetdir", str(robotdir / "assets"))
    kitchen = ET.parse(ROOT / "harness_sim/kitchen.xml").getroot()
    for kind, path, pos, scale in [
        ("fridge", "fridges/modern", "-.15 2.16 .90", 1.80),
        ("toaster", "toasters/vintage", "1.25 2.19 .95", .31),
    ]:
        add_fixture(kitchen, ASSETS / "fixtures" / path / "model.xml", kind+"_", pos, scale)
    world = kitchen.find("worldbody")
    furniture(world, task)
    assets = json.loads((HERE / "assets.json").read_text())
    loaded = set()
    for obj in task["objects"]:
        rest = assets[obj["category"]]
        model = rest["asset"]
        prepared = ET.parse(HERE / "objects" / f"{model}.xml")
        if model not in loaded:
            for asset in prepared.findall("asset/*"):
                if "file" in asset.attrib:
                    parts = Path(asset.get("file").replace(chr(92), "/")).parts
                    asset.set("file", str(ASSETS.joinpath(*parts[parts.index("objects"):])))
                kitchen.find("asset").append(asset)
            loaded.add(model)
        body = prepared.find("worldbody/body")
        for el in body.iter():
            if "name" in el.attrib:
                el.set("name", obj["id"]+"__"+el.get("name"))
        body.set("name", obj["id"])
        x, y = SLOTS[obj["source"]][obj["slot"]]
        z, _ = source_surface(obj)
        body.set("quat", numbers(rest["quat"]))
        body.set("pos", numbers((x, y, z+rest["z"]+.0002)))
        world.append(body)
    for section in ("asset", "worldbody"):
        robot.find(section).extend(kitchen.find(section))
    for name, fovy in [("d405_rgb","58"), ("d435i_camera_rgb","42")]:
        robot.find(f".//camera[@name='{name}']").set("fovy", fovy)
    return ET.tostring(robot, encoding="unicode")
