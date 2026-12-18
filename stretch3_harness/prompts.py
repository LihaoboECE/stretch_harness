"""Schemas shared by the benchmark operator and wrist planner."""
from math import pi
from typing import NamedTuple
from .gripper_path import POSE_AXES


TOOLS = {
    "scan_360": {
        "description": "Refresh the surrounding geometry map from the current base position. Holds the arm, points the head forward and down, then turns the base counterclockwise in eight 45-degree steps. Each reached heading adds fresh head RGB-D to the map. Use where there is room to turn. Returns completed and views_mapped.",
        "properties": {},
    },
    "move_gripper": {
        "description": (
            "Move the gripper, adjust finger opening or combine both in one path. "
            "An open_fraction by itself changes only the fingers. With pose fields it starts with the arm move. "
            "Omit open_fraction to leave the current finger command unchanged. "
            "The robot measures the start at execution. Exclude the start from waypoints. "
            "Use absolute map coordinates and fixed-axis XYZ Euler angles. Omitted components carry forward "
            "from the preceding target or the measured start. Each waypoint must reach standstill before the "
            "next is sent. Arrival tolerance at the grasp centre is 0.015 m and 0.05 rad. On failure "
            "read failed_waypoint (1-based), completed_waypoints, measured_pose_map and reason."
        ),
        "properties": {
            "waypoints": {
                "type": "array", "minItems": 1,
                "description": "Final target for link_grasp_center, optionally preceded by intermediate targets. Each specifies any of x, y, z, roll, pitch, yaw, open_fraction. Check clearance for the fingers and any held object along the route.",
                "items": {
                    "type": "object", "minProperties": 1, "additionalProperties": False,
                    "properties": {**{axis: {"type": "number"} for axis in POSE_AXES},
                                   "open_fraction": {"type": "number", "minimum": 0, "maximum": 1,
                                       "description": "Absolute finger opening from 0 closed to 1 open. Not width or force."}},
                },
            },
            "command_head": {
                "type": "boolean", "default": True,
                "description": "False omits the head pan/tilt command throughout this path.",
            },
        },
        "required": ["waypoints"],
        "examples": [{"waypoints": [{"pitch": 0.15}], "command_head": False}],
    },
    "navigate_to": {
        "description": "Plan a checked route to a map station.",
        "properties": {
            "x": {
                "type": "number",
                "description": "Absolute final x coordinate of the base origin in map, in metres; not a forward distance or x offset.",
            },
            "y": {
                "type": "number",
                "description": "Absolute final y coordinate of the base origin in map, in metres; not a sideways distance or y offset.",
            },
            "yaw": {
                "type": "number",
                "description": "Absolute final heading about map +Z, in radians: 0 faces map +X; positive is toward map +Y (counterclockwise from above). This is the final heading, not the amount to rotate.",
            },
        },
        "required": ["x", "y", "yaw"],
    },
    "look_at": {
        "description": "Set absolute head joint angles in radians: pan in [-pi, pi/4] ([-180, 45] degrees), tilt in [-pi/2, 0] ([-90, 0] degrees). Positive pan looks left; negative tilt looks down. Sends once and returns target_reached plus measured angles after stopping, without automatic correction.",
        "properties": {
            "pan": {
                "type": "number",
                "minimum": -pi,
                "maximum": pi / 4,
                "description": "Absolute head pan joint angle relative to the body, in radians, in [-pi,pi/4]. Zero looks forward; positive looks left. This is not map yaw.",
            },
            "tilt": {
                "type": "number",
                "minimum": -pi / 2,
                "maximum": 0,
                "description": "Absolute head tilt joint angle, in radians, in [-pi/2,0]. Zero is level; negative tilts down. This is not a relative rotation.",
            },
        },
    },
    "observe3d": {
        "description": "Read every stored 3D surface point of one named instance. points_xyz is a list of absolute [x,y,z] in map metres. surface_continuity.score is the fraction of retained points with local surface support on all sides (null if none are evaluable). wrist_view_novelty_deg is the smallest angular difference between the latest successful wrist view and any previous wrist view of this instance, measured at the current mapped centre (null until comparable views exist).",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "description": "Exact existing object name returned by SAM3, preserving spelling, case, language and any suffix. Use SAM3 first if the object has no map name.",
            },
            "hold": {"type": "boolean", "description": "True tracks this instance in both cameras, replacing any previous hold. False releases this instance. Omit to read its points without changing tracking."},
        },
        "required": ["name"],
    },
    "birdseye": {
        "description": "Identify furniture and locate objects in the original-colour birdseye image. Use the second, aligned navigation map to choose a reachable base waypoint and inspect the route. The same result contains start_status, waypoint_map_xy and sample_map_xy in map metres.",
        "properties": {},
    },
    "query_object": {
        "description": "List all named objects in the semantic map when called without arguments. Supply an exact name to return its current point-cloud centre in absolute map XYZ metres.",
        "properties": {"name": {"type": "string", "minLength": 1, "description": "Exact mapped object name."}},
        "required": [],
    },
    "delete_object": {
        "description": "Remove a stale named instance from the current semantic map. Releases its name for SAM3. Keep the surface of a grasped object. Geometry and other instances are preserved.",
        "properties": {"name": {"type": "string", "minLength": 1, "description": "Exact mapped instance name to remove."}},
        "required": ["name"],
    },
    "back_project": {
        "description": "Back-project one pixel from this round's displayed head_rgb or wrist_rgb into absolute map XYZ metres, using that same snapshot's registered depth, intrinsics and camera pose. Select visible target material inside the cyan live outline; map-filled sides, seam pixels and invalid depth are rejected. Returns point_xyz, native_pixel, depth_m, capture_ns and an annotated image. No SAM3 or movement. Reobserve after movement before choosing new pixels. The result is a surface point, not an object center or a ready-to-execute gripper pose.",
        "properties": {
            "camera": {"type": "string", "enum": ["head", "wrist"],
                       "description": "Select this round's head_rgb or wrist_rgb composite."},
            "row": {"type": "integer", "minimum": 0,
                    "description": "Zero-based displayed pixel row, increasing downward; use rgb_size_wh. Not normalized."},
            "col": {"type": "integer", "minimum": 0,
                    "description": "Zero-based displayed pixel column, increasing rightward. Not normalized."},
            "window_radius": {"type": "integer", "minimum": 0, "maximum": 5, "default": 0,
                              "description": "Native-depth window radius. Default 0 uses exactly the nearest native pixel. An explicit positive radius uses median valid depth in the square window along that pixel's ray; avoid edges or mixed surfaces and inspect returned depth_range_m."},
        },
        "required": ["camera", "row", "col"],
        "examples": [{"camera": "wrist", "row": 120, "col": 320}],
    },
    "sam3": {
        "description": "Segment on this round's displayed head or wrist composite using text, foreground/background clicks, or a box alone. When text misses a visible object, mark a foreground point inside it. Only live RGB with valid depth updates the named semantic cloud. Inspect the returned mask.",
        "properties": {
            "threshold": {
                "type": "number", "minimum": 0, "maximum": 1,
                "description": "Optional minimum score for this call (normally 0.5): detection confidence for text, predicted mask quality for clicks or a box alone.",
            },
            "camera": {
                "type": "string",
                "enum": ["head", "wrist"],
                "description": "Required camera choice: head selects this round's head_rgb; wrist selects this round's wrist_rgb. Both supply RGB-D for semantic mapping; bbox must use the selected image's coordinates.",
            },
            "name": {
                "type": "string",
                "minLength": 1,
                "description": "Proposed name or exact mapped instance name; exclude '->'. An unmatched depth-supported candidate for an occupied name returns name_conflict with its centre distance in metres. The whole call leaves the map intact.",
            },
            "prompt": {
                "type": "string",
                "minLength": 1,
                "description": "English object category for text detection. With points, clicks guide this frame and the text supplies a category for later automatic refreshes. Omit for purely visual prompting.",
            },
            "points": {
                "type": "array", "minItems": 1,
                "description": "Clicks on one instance in normalized coordinates of the whole composite. x increases right, y down. Use label 1 inside the target and optionally label 0 on adjacent background or another object. Supply at least one positive click unless a bbox is provided.",
                "items": {"type": "object", "additionalProperties": False, "required": ["x", "y", "label"],
                          "properties": {"x": {"type": "number", "minimum": 0, "maximum": 1},
                                         "y": {"type": "number", "minimum": 0, "maximum": 1},
                                         "label": {"type": "integer", "enum": [0, 1]}}},
            },
            "voxel_size_m": {
                "type": "number", "exclusiveMinimum": 0,
                "description": "Semantic voxel edge length in metres for the measured instances. Choose e.g. 0.1 for a large table or 0.005 for the surface of a cup to grasp. Omit to keep each instance's size (new instances default to 0.04). A finer grid needs new observations to recover detail.",
            },
            "bbox": {
                "type": "array",
                "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": 4,
                "maxItems": 4,
                "description": "Normalized [xmin,ymin,xmax,ymax] on the whole composite. A box alone, or together with points, prompts the instance mask directly. With text and no points it selects one text detection by overlap.",
            },
        },
        "required": ["camera", "name"],
        "examples": [
            {"camera": "wrist", "name": "cup", "points": [
                {"x": 0.51, "y": 0.59, "label": 1}, {"x": 0.64, "y": 0.66, "label": 0}]},
            {"camera": "head", "name": "cup", "bbox": [0.42, 0.38, 0.56, 0.72]},
        ],
    },
}

for _tool in TOOLS.values():
    _tool["schema"] = {
        "type": "object",
        "properties": _tool["properties"],
        "required": _tool.get("required", list(_tool["properties"])),
        "additionalProperties": False,
    }

TOOLS["sam3"]["schema"]["anyOf"] = [{"required": [field]} for field in ("prompt", "points", "bbox")]


class VlmProfile(NamedTuple):
    system_prompt: str
    tools: dict


OBSERVATION_TOOLS = frozenset(("compare_object", "repair_object", "observe3d", "birdseye", "sam3", "back_project", "query_object", "delete_object", "refresh_map"))
