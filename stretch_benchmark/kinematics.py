"""Align the benchmark's private Pinocchio solvers with the simulated Stretch."""
import numpy as np
from scipy.spatial.transform import Rotation


def arm_geometry(model, data):
    """Read robot mounts at reset. No scene objects or task coordinates are exported."""
    base = data.body("base_link")
    # The planar map retains yaw only. Keep the settled chassis tilt and height
    # in the first mount, leaving the virtual base translation horizontal.
    rotation = base.xmat.reshape(3, 3)
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    rotation = Rotation.from_euler("z", -yaw).as_matrix() @ rotation
    origin = np.array([0., 0., base.xpos[2]])
    mounts = {}
    for name in ("joint_lift", "joint_arm_l3", "joint_arm_l2", "joint_arm_l1", "joint_arm_l0",
                 "joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll"):
        joint = model.joint(name)
        # Include any fixed links between the actuated joints.
        body = model.body(joint.bodyid[0])
        chain = [body]
        while body.parentid[0] != base.id and not model.body(body.parentid[0]).jntnum[0]:
            body = model.body(body.parentid[0])
            chain.append(body)
        for link in reversed(chain):
            origin = origin + rotation @ link.pos
            rotation = rotation @ Rotation.from_quat(np.roll(link.quat, -1)).as_matrix()
        mounts[name] = dict(xyz=origin.tolist(), rotation=rotation.tolist(),
                            limits=joint.range.tolist())
        rotation, origin = np.eye(3), np.zeros(3)
    return mounts


def align_arm(kinematics, mounts):
    """Keep URDF grasp axes and joint conventions, using MuJoCo link placements."""
    import pinocchio as pin

    solver = kinematics.manip_ik_solver
    model = solver.model
    for name, mount in mounts.items():
        joint = model.getJointId(name)
        transform = pin.SE3(np.array(mount["rotation"]), np.array(mount["xyz"]))
        if name == "joint_wrist_roll":
            # MuJoCo puts the roll joint on the SG3 body. In the URDF this
            # body is a fixed, coaxial child of the roll joint.
            sg3 = model.frames[model.getFrameId("link_gripper_s3_body")]
            transform = transform * sg3.placement.inverse()
        model.jointPlacements[joint] = transform
        index = solver.controlled_joints_by_name[name]
        low, high = mount["limits"]
        model.lowerPositionLimit[index] = max(low, model.lowerPositionLimit[index])
        model.upperPositionLimit[index] = min(high, model.upperPositionLimit[index])
    kinematics.arm_mounts = mounts
