"""Deterministic, single-table manipulation lessons (no model-service dependency)."""

from copy import deepcopy
from itertools import product
import xml.etree.ElementTree as ET

VERSION = 1
TOUCH_VARIANT_VERSION = 2
TABLE_Z = .74
HEAD_PAN = -1.4
# Near face first; each face has two patch positions. The table hides the bottom.
TOUCH_FACES = ("near", "top", "x_positive", "x_negative", "far")
FACE_NORMALS = dict(near=(1, 1), top=(2, 1), x_positive=(0, 1),
                    x_negative=(0, -1), far=(1, -1))


def catalogue():
    tasks = {}

    def add(level, number, title, *, shape="box", distance=.16, half=.09, **criteria):
        key = f"C{level}-{number:02d}"
        tasks[key] = dict(id=key, skill=title, instruction="", curriculum=dict(
            version=VERSION, level=f"1.{level-10}", split="fixed", variant=0,
            shape=shape, start=[0., -.65], destination=[distance, -.65],
            goal_half=[half, half], settle_s=.5, linear_speed=.03, angular_speed=.35,
            **criteria), objects=[dict(id="target", category=shape, source="training_table")])

    for i, (part, width) in enumerate((("finger", .04), ("left_finger", .04),
                                      ("left_pad", .04), ("left_pad", .02), ("left_pad", .01)), 1):
        add(11, i, "Touch without disturbance", touch=dict(part=part, width=width, dwell_s=.1),
            max_displacement=.005, max_rotation_deg=3.)
    add(12, 1, "Free short transfer", shape="sponge", distance=.10, half=.065)
    add(12, 2, "Free longer transfer", shape="sponge", distance=.22, half=.065)
    add(12, 3, "Free precise transfer", shape="sponge", distance=.22, half=.043)
    add(12, 4, "Transfer a bottle by any means", shape="bottle", distance=.22, half=.10)
    add(13, 1, "Keep a box upright", final_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    add(13, 2, "Place a bottle upright", shape="bottle", final_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    add(13, 3, "Lay a bottle horizontally", shape="bottle", final_axis=dict(horizontal=True, tolerance_deg=15))
    for i, angle in enumerate((15, 10, 5), 4):
        add(13, i, "Lay bottle toward the blue end", shape="bottle",
            final_axis=dict(direction=[1, 0, 0], tolerance_deg=angle))
    add(14, 1, "Push using a finger", method=dict(kind="push", part="finger"))
    add(14, 2, "Push the marked face", method=dict(kind="push", part="finger", width=.04))
    add(14, 3, "Push with the left pad", method=dict(kind="push", part="left_pad", width=.02))
    add(14, 4, "Grasp at the marked band", shape="bottle",
        method=dict(kind="grasp", part="pads", band=.025))
    add(14, 5, "Grasp at band and place upright", shape="bottle",
        method=dict(kind="grasp", part="pads", band=.025),
        final_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    add(15, 1, "Carry through a waypoint", shape="bottle", airborne=True, waypoints=[[.08, -.65, .94, .05]])
    add(15, 2, "Keep the bottle upright in flight", shape="bottle", airborne=True,
        flight_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    add(15, 3, "Carry through a path corridor", shape="bottle", airborne=True,
        corridor=dict(points=[[0., -.65, .81], [0., -.65, .96], [.16, -.65, .96], [.16, -.65, .81]], radius=.055))
    add(15, 4, "Carry around one obstacle", shape="bottle", airborne=True,
        obstacles=[dict(pos=[.08, -.65, .81], size=[.025, .035, .07])],
        waypoints=[[.08, -.79, .96, .045]])
    add(15, 5, "Carry upright around two obstacles", shape="bottle", airborne=True, distance=.28,
        obstacles=[dict(pos=[.08, -.65, .81], size=[.025, .035, .07]),
                   dict(pos=[.20, -.76, .81], size=[.025, .035, .07])],
        waypoints=[[.08, -.79, .96, .045], [.20, -.62, .96, .045]],
        flight_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    add(15, 6, "Tilt then straighten at two waypoints", shape="bottle", airborne=True, distance=.24,
        waypoints=[[.07, -.65, .98, .04], [.17, -.65, .98, .04]],
        waypoint_axes=[dict(direction=[.5, 0, .866025403784], tolerance_deg=10),
                       dict(direction=[0, 0, 1], tolerance_deg=10)],
        final_axis=dict(direction=[0, 0, 1], tolerance_deg=15))
    # The marked near face is pushed away from the robot, along its normal.
    for key in ("C14-01", "C14-02", "C14-03"):
        tasks[key]["curriculum"]["destination"] = [0., -.81]
    return {key: materialize(task) for key, task in tasks.items()}


def dimensions(shape):
    return {"box": [.03, .025, .04], "sponge": [.035, .025, .018], "bottle": [.025, .025, .07]}[shape]


def contact_patch(shape, rule):
    """Object-local patch center, normal axis and half extents for view and judge."""
    size = dimensions(shape)
    axis, sign = FACE_NORMALS[rule.get("face", "near")]
    tangent = [i for i in range(3) if i != axis]
    center = [0., 0., 0.]
    center[axis] = sign * size[axis]
    half = [rule["width"]/2] * 3
    half[axis] = .0002
    for i, offset in zip(tangent, rule.get("offset", [0., 0.])):
        if abs(offset) + rule["width"]/2 > size[i] + 1e-9:
            raise ValueError("Contact patch extends past the object face")
        center[i] = offset
    return center, axis, sign, half


def materialize(task, split="fixed", variant=0):
    if split not in ("fixed", "train", "test") or not 0 <= variant < 10 or (split == "fixed" and variant):
        raise ValueError("fixed requires variant 0; train/test variants are 0 through 9")
    task = deepcopy(task)
    c = task["curriculum"]
    # Ten disjoint table positions in each split.
    dx = 0. if split == "fixed" else ((variant - 4.5) * .006 + (.003 if split == "test" else 0.))
    dy = 0. if split == "fixed" else (.015 if split == "test" else -.015)
    for key in ("start", "destination"):
        c[key][0] += dx
        c[key][1] += dy
    for point in c.get("waypoints", []):
        point[0] += dx
        point[1] += dy
    for point in c.get("corridor", {}).get("points", []):
        point[0] += dx
        point[1] += dy
    for obstacle in c.get("obstacles", []):
        obstacle["pos"][0] += dx
        obstacle["pos"][1] += dy
    if "touch" in c and split != "fixed":
        rule = c["touch"]
        face = TOUCH_FACES[variant//2]
        axis, _ = FACE_NORMALS[face]
        tangent = [i for i in range(3) if i != axis]
        room = [dimensions(c["shape"])[i] - rule["width"]/2 for i in tangent]
        # Keep the complete patch within one face, including the 4 cm lessons.
        # Train and held-out test use different in-face offsets, on the same faces.
        offset = [(1 if variant % 2 else -1) * .6 * room[0],
                  (-.6 if split == "train" else .6) * room[1]]
        rule.update(face=face, offset=offset)
        c["version"] = TOUCH_VARIANT_VERSION
    c.update(split=split, variant=variant)
    task["instruction"] = instruction(c)
    return task


def instruction(c):
    part_names = dict(finger="either gripper finger", left_finger="the left gripper finger",
                      left_pad="only the left rubber finger pad", pads="both rubber finger pads")
    text = [f"Single-table training: the target is the {c['shape']} on the table to the robot's right."]
    if "touch" in c:
        rule = c["touch"]
        text += [f"Touch the red square using {part_names[rule['part']]} for at least 0.1 seconds, then withdraw.",
                 "Throughout the task keep the object within 5 mm and 3 degrees of its initial pose. Other robot contact outside the marked region or with other parts is forbidden."]
        if "face" in rule:
            surface = "top face" if rule["face"] == "top" else "vertical side face"
            text += [f"The red square is on a {surface}. Its location varies between scenes. "
                     "Inspect the current marker and choose a suitable approach direction; "
                     "change camera view or robot stance if the marker is hidden."]
    else:
        text += ["Move the entire object inside the green outlined rectangle, then release it onto the table and withdraw."]
    if "method" in c:
        rule = c["method"]
        if rule["kind"] == "push":
            text += [f"Push using {part_names[rule['part']]}; keep the object supported by the table throughout."]
            if "width" in rule:
                text += ["All robot contact must stay inside the red square."]
        else:
            text += ["Grasp using both rubber finger pads inside the red middle band, lift at least 2 cm clear of the table, and maintain this grasp throughout flight. All robot contact must stay in that band."]
    for key in ("final_axis", "flight_axis"):
        if key not in c:
            continue
        rule = c[key]
        pose = ("horizontal" if rule.get("horizontal") else
                "upright, with its top pointing up" if rule["direction"] == [0, 0, 1] else
                "horizontal, with its red cap pointing toward the blue end of the goal outline")
        phase = "after release" if key == "final_axis" else "whenever it is off the table, including lift and lowering"
        text += [f"Keep the object {pose} {phase}, within {rule['tolerance_deg']} degrees."]
    if c.get("airborne"):
        text += ["Carry the object at least 2 cm clear of the table. Maintain finger contact whenever it is off the table, and do not land it again until the entire object is inside the goal."]
    if c.get("waypoints"):
        text += ["While carrying, move the object's center through the translucent yellow sphere(s) in order (smallest marker first)."]
    if c.get("waypoint_axes"):
        text += ["At the first sphere, tilt the bottle 30 degrees toward the blue end of the goal outline (10-degree tolerance). At the second sphere, hold it upright within 10 degrees. Rotation between these regions is free."]
    if c.get("corridor"):
        text += [f"Once off the table, keep the object's center within {c['corridor']['radius']*100:g} cm of the yellow path, including lifting and lowering."]
    if c.get("waypoints") or c.get("corridor"):
        text += ["The yellow spheres and path are nonphysical guides; the object and gripper may pass through them."]
    if c.get("obstacles"):
        text += ["Neither the object nor any robot part may touch the purple obstacles at any time."]
    text += ["Finish with no robot contact and keep the object stable for 0.5 seconds (linear speed below 3 cm/s and angular speed below 0.35 rad/s). Use current observations to locate all markers."]
    return " ".join(text)


def build(task):
    from harness_sim.scene import stretch_xml
    from .world import STRETCH, box, numbers
    c = task["curriculum"]
    models = STRETCH / "stretch_mujoco/models"
    root = stretch_xml(models).getroot()
    root.set("model", task["id"])
    root.find("compiler").set("assetdir", str(models / "assets"))
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", diffuse=".8 .8 .8")
    box(world, "floor", [0, 0, -.025], [3, 3, .025], ".65 .66 .68 1")
    box(world, "training_table", [.10, -.77, TABLE_Z-.025], [.57, .30, .025], ".72 .63 .48 1")
    for i, (x, y) in enumerate(product((-.40, .60), (-1.0, -.54))):
        box(world, f"table_leg_{i}", [x, y, (TABLE_Z-.05)/2], [.025, .025, (TABLE_Z-.05)/2], ".4 .3 .2 1")
    size = dimensions(c["shape"])
    body = ET.SubElement(world, "body", name="target", pos=numbers([*c["start"], TABLE_Z+size[2]+.0002]))
    ET.SubElement(body, "freejoint", name="target_joint")
    physical = dict(name="target_collision", mass=".12", friction=".7 .005 .0001", rgba=".9 .65 .12 1")
    if c["shape"] == "bottle":
        ET.SubElement(body, "geom", type="cylinder", size=numbers([size[0], size[2]]), **physical)
        ET.SubElement(body, "geom", name="red_cap", type="cylinder", size=numbers([size[0]+.0002, .005]),
                      pos=numbers([0, 0, size[2]-.0046]), rgba=".9 .05 .05 1", contype="0", conaffinity="0", mass="0")
    else:
        ET.SubElement(body, "geom", type="box", size=numbers(size), **physical)
    rule = c.get("touch", c.get("method", {}))
    if "width" in rule:
        center, axis, sign, half = contact_patch(c["shape"], rule)
        center[axis] += sign * .0002
        box(body, "contact_patch", center, half,
            ".95 .03 .03 1", contype="0", conaffinity="0", mass="0")
    if "band" in rule:
        ET.SubElement(body, "geom", name="contact_band", type="cylinder", size=numbers([size[0]+.0003, rule["band"]]),
                      rgba=".9 .05 .05 1", contype="0", conaffinity="0", mass="0")
    if "touch" not in c:
        x, y = c["destination"]
        w, h = c["goal_half"]
        for i, sign in enumerate((-1, 1)):
            box(world, f"goal_x{i}", [x+sign*w, y, TABLE_Z+.0004], [.001, h, .0003],
                ".05 .2 .95 1" if sign == 1 else ".05 .75 .15 1", contype="0", conaffinity="0")
            box(world, f"goal_y{i}", [x, y+sign*h, TABLE_Z+.0004], [w, .001, .0003],
                ".05 .75 .15 1", contype="0", conaffinity="0")
    for i, point in enumerate(c.get("waypoints", [])):
        ET.SubElement(world, "geom", name=f"waypoint_{i}", type="sphere", pos=numbers(point[:3]),
                      size=str(point[3]), rgba="1 .8 .1 .18", contype="0", conaffinity="0")
        ET.SubElement(world, "site", name=f"waypoint_label_{i}", type="sphere", pos=numbers(point[:3]),
                      size=str(.004*(i+1)), rgba="1 .6 0 1")
    points = c.get("corridor", {}).get("points", [])
    for i, (a, b) in enumerate(zip(points, points[1:])):
        ET.SubElement(world, "geom", name=f"path_{i}", type="capsule", fromto=numbers(a+b),
                      size=".002", rgba="1 .8 0 .5", contype="0", conaffinity="0")
    for i, obstacle in enumerate(c.get("obstacles", [])):
        box(world, f"obstacle_{i}", obstacle["pos"], obstacle["size"], ".65 .1 .8 1")
    ET.SubElement(world, "camera", name="training_view", pos="1.2 .7 1.8", xyaxes="-.761 .649 0 -.319 -.374 .871")
    for name, fovy in (("d405_rgb", "58"), ("d435i_camera_rgb", "42")):
        root.find(f".//camera[@name='{name}']").set("fovy", fovy)
    return ET.tostring(root, encoding="unicode")


def reference(task):
    c = task["curriculum"]
    return dict(kind="curriculum_reference", task=task["id"], instruction=task["instruction"],
                criteria=c, steps=["Inspect the target and visible markers in current head/wrist views.",
                "Use observe3d and live gripper poses to plan the specified contact or transfer.",
                "Execute move_gripper waypoints with optional open_fraction, checking visual feedback.",
                "Withdraw and verify the final state."],
                note="Criteria use simulator world coordinates for teacher analysis only; do not supply them to the policy.")
