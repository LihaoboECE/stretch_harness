"""Stream completed map updates to the existing Rerun 0.18 desktop viewer."""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from text_dynamem.object_visualization import log_object_centers


class MapViewer:
    def __init__(self):
        rr.init("Stretch3 live map", spawn=False)
        rr.serve(
            open_browser=False,
            web_port=9090,
            ws_port=9877,
            server_memory_limit="1GB",
        )
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial3DView(
                        name="Geometry / map frame",
                        origin="/world",
                        contents=["/world/geometry/**", "/world/robot/**"],
                    ),
                    rrb.Vertical(
                        rrb.Spatial3DView(
                            name="Semantic objects / map frame",
                            origin="/world",
                            contents=["/world/semantic/**", "/world/robot/**"],
                        ),
                        rrb.TextDocumentView(
                            name="Mapping progress", origin="/mapping_progress"
                        ),
                    ),
                    column_shares=[2, 1],
                ),
                collapse_panels=False,
            )
        )
        print("Rerun map stream: ws://127.0.0.1:9877 (viewer 0.18.0)", flush=True)

    def log_geometry(self, world, robot):
        rr.set_time_sequence("map_update", world.geometry_count + world.semantic_count)
        points, colors = world.geometry_points()
        rr.log("world/geometry", rr.Points3D(points, colors=colors, radii=0.015))
        rr.log(
            "world/robot/body",
            rr.Points3D(robot["body_points"], colors=[150, 160, 170], radii=0.008),
        )
        x, y, yaw = robot["base_pose"]
        joints = robot["key_joints"]
        rr.log(
            "world/robot/directions",
            rr.Arrows3D(
                origins=[[x, y, 0.1], joints["gripper"], joints["arm_base"]],
                vectors=0.3
                * np.asarray(
                    [
                        [np.cos(yaw), np.sin(yaw), 0],
                        robot["gripper_direction"],
                        robot["arm_direction"],
                    ]
                ),
                colors=[[255, 50, 50], [30, 220, 70], [40, 100, 255]],
                labels=["base", "gripper", "arm"],
                radii=0.012,
            ),
        )
        self.log_progress(world)

    def log_semantics(self, world):
        rr.set_time_sequence("map_update", world.geometry_count + world.semantic_count)
        cloud = world.semantic
        rr.log(
            "world/semantic/points",
            rr.Points3D(cloud.points, colors=cloud.rgb, radii=0.025),
        )
        log_object_centers("world/semantic/objects", cloud.centers)
        self.log_progress(world)

    def log_progress(self, world):
        rr.log(
            "mapping_progress",
            rr.TextDocument(
                f"Geometry frames: {world.geometry_count}\n\n"
                f"Semantic updates: {world.semantic_count}\n\n"
                f"Semantic points: {len(world.semantic.points)}\n\n"
                f"Named objects: {len(world.semantic.centers)}\n\n"
                "Geometry updates during motion too. SAM3 and object deletion update semantics.\n\n"
                "Red: base heading. Green: gripper. Blue: arm. Coordinates: map, meters."
            ),
        )
