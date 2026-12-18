"""A canonical linearization of benchmark steps."""



def plan(task):
    if "curriculum" in task:
        from .curriculum import reference
        return reference(task)
    steps = []

    active = {}
    def call(name, arguments, purpose):
        steps.append(dict(**active, tool=name, arguments=arguments, purpose=purpose))

    call("query_object", {}, "Locate the target using the current overhead view and semantic map. Move to another viewpoint if needed.")
    for o in sorted((o for o in task["objects"] if "goal" in o), key=lambda o:o["stage"]):
        k = o["id"]
        active = dict(stage=o["stage"], item=k)
        def pose(label, keys):
            return {axis:f"${{{k}.{label}.{axis}}}" for axis in keys.split()}
        def gripper_pose(label, purpose):
            call("move_gripper", {"waypoints": f"${{{k}.{label}.waypoints}}"}, purpose)

        call("navigate_to", pose("source_stance","x y yaw"), f"Stage {o['stage']}: navigate to a reachable viewpoint for {o['source']}.")
        call("sam3", {"camera":"head", "name":k, "prompt":o["category"].replace("_"," "),
                      "bbox":f"${{{k}.visible_bbox}}"}, "Identify the requested instance in the current image. Use the wrist camera if needed.")
        call("observe3d", {"name":k}, "Inspect the grasp surface and reposition if needed.")
        call("move_gripper", {"waypoints":[{"open_fraction":1}]}, "Open the gripper for the grasp.")
        gripper_pose("pregrasp", "Bring the intended contact area into the wrist camera's field of view.")
        gripper_pose("grasp", "Align the open fingers around the object.")
        call("move_gripper", {"waypoints":[{"open_fraction":0}]}, "Close the fingers on the object.")
        gripper_pose("lift", "Lift and verify the grasp before transport.")
        call("navigate_to", dict(pose("goal_stance","x y yaw"), carrying=True), f"Carry the object to a reachable placement pose at {o['goal']}.")
        gripper_pose("above_goal", "Move above a clear placement spot.")
        gripper_pose("release", "Lower the object to the support surface in the requested position.")
        call("move_gripper", {"waypoints":[{"open_fraction":1}]}, "Release the object.")
        gripper_pose("retreat", "Withdraw the gripper and verify that the object rests in place.")
    return dict(kind="symbolic_reference", task=task["id"], instruction=task["instruction"],
                transfers=[{key:o[key] for key in ("stage","id","source","goal")}
                           for o in task["objects"] if "goal" in o],
                preserve=[o["id"] for o in task["objects"] if o.get("protect")],
                condition=task.get("condition", {}), steps=steps)
