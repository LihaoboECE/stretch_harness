"""One fresh physics world, GPU map, VLM session and physical score per episode."""

import asyncio
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
import json
import os
import traceback
from threading import Event, Lock
from time import monotonic, time_ns

import mujoco
import numpy as np
import zmq

from harness_sim.bridge import cameras, socket
from harness_sim.client import SimRobot
from harness_sim.panel import serve_panel
from harness_sim.protocol import ACTION, OBS, SERVO, STATE, wait_for_kitchen
from stretch3_harness.controller import Controller
from stretch3_harness.rpc import MapClient
from .judge import create_judge
from .robot import BenchmarkRobot
from .kinematics import arm_geometry, align_arm
from .world import HERE, build
from .dual_agent import outer_profile
from .wrist_search import WristPlanner
from .navigation import Navigator, plan_route
from .navigation_runtime import NavigationRuntime
from .navigation_arm import check_adjustment, move_arm, travel_boxes
from .navigation_space import Scene
from .blender_workspace import BlenderSession, find_blender
from .lookahead import Lookahead
from stretch3_harness.loop import VlmLoop
from .session import agent_models, fresh_map, operator_recorder

MAP = "tcp://127.0.0.1:16557"


def check_simulation(worker):
    if worker.done():
        raise RuntimeError("Simulation stopped unexpectedly; see simulation.log") from worker.exception()


@contextmanager
def simulate(robot, judge, lock, viewer, path, control=None):
    window = nullcontext()
    if viewer:
        from mujoco.viewer import launch_passive
        window = launch_passive(robot.model, robot.data)
    stop = Event()
    with window as win, zmq.Context() as context, ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        state = socket(stack, context, zmq.PUB, STATE)
        actions = socket(stack, context, zmq.SUB, ACTION)
        camera = pool.submit(cameras, robot, context, lock, stop,
                             **({"preview": control.preview} if control else {}))

        def step():
            n = max(1, round(.02/robot.model.opt.timestep))
            last_pose = None
            next_sample = 0.
            while not stop.is_set():
                tick = monotonic()
                if camera.done():
                    camera.result()
                    if not stop.is_set():
                        raise RuntimeError("Camera publisher stopped unexpectedly")
                    return
                with lock:
                    while actions.poll(0):
                        robot.action(actions.recv_pyobj())
                    if getattr(judge, "per_physics_step", False):
                        robot.advance(n, observer=judge.sample)
                    else:
                        robot.advance(n)
                        judge.sample(robot.data)
                    message = robot.state()
                    state.send_pyobj(message)
                    t = float(robot.data.time)-judge.start
                    if t >= next_sample:
                        next_sample = t+.10
                        pose = message["base_pose"].tolist()
                        if (last_pose is None or math.dist(pose[:2],last_pose[:2]) >= .01 or
                                abs(math.remainder(pose[2]-last_pose[2], 2*math.pi)) >= .02):
                            path.write(json.dumps(dict(t=round(t,3), base_map_xyt=pose))+"\n")
                            last_pose = pose
                if win and win.is_running():
                    win.sync()
                stop.wait(max(0, .02-(monotonic()-tick)))
        worker = pool.submit(step)

        def report_failure(future):
            error = future.exception()
            if error is not None:
                stop.set()
                print(f"[simulation] Worker failed: {error}", flush=True)
                with Path(path.name).with_name("simulation.log").open("a", encoding="utf8") as log:
                    traceback.print_exception(error, file=log)

        worker.add_done_callback(report_failure)
        try:
            wait_for_kitchen()
            yield worker
        finally:
            stop.set()
            worker.result()
            camera.result()


def initial_map(client, maps, navigator, *, startup_scan):
    """Run on the robot I/O thread after the map service is ready."""
    if not client.prepare_navigation()["target_reached"]:
        raise RuntimeError("Startup transport posture not reached.")
    if startup_scan:
        return navigator.scan(0, client, maps)["text"]
    if not client.look_at(0., -.6)["target_reached"]:
        raise RuntimeError("Startup head angle not reached.")
    maps.call("scan_view", after_ns=time_ns())
    print("[scan] Single forward view mapped without base rotation.", flush=True)
    return None


def run(task, rounds, panel_port, viewer, *, startup_scan=True, skydive=False):
    blender_bin = find_blender()
    control = None
    if skydive:
        from harness_sim.control import ScreenOperator
        from stretch3_harness.loop import build_model_from_env
        control = ScreenOperator(task["id"], task["instruction"])
        wrist = None
        if os.getenv("VLM_WRIST_MODEL") or os.getenv("VLM_MODEL"):
            wrist = build_model_from_env("wrist")
        models = dict(outer=control.model(), wrist=wrist or control.offline_wrist())
    else:
        models = agent_models()
    model_names = {role: client.model_name for role, client in models.items()}
    print("[models]", json.dumps(model_names), flush=True)
    directory = HERE/"runs"/(task["id"]+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    directory.mkdir(parents=True)
    for key in ("SAM3_DIR", "ROBOT_URDF_DIR"):
        if os.environ.get(key):
            os.environ[key] = os.path.abspath(os.environ[key])
    previous = Path.cwd()
    try:
        os.chdir(directory)
        return _run(task, rounds, panel_port, viewer, directory, models, model_names, blender_bin,
                    startup_scan=startup_scan, control=control)
    finally:
        os.chdir(previous)


def _run(task, rounds, panel_port, viewer, directory, models, model_names, blender_bin, *, startup_scan, control=None):
    print(f"Episode: {directory}", flush=True)
    scene = build(task)
    (directory/"scene.xml").write_text(scene, encoding="utf8")
    (directory/"task.json").write_text(json.dumps(dict(task, round_budget=rounds), ensure_ascii=False, indent=2), encoding="utf8")
    model = mujoco.MjModel.from_xml_string(scene)
    robot = BenchmarkRobot(model)
    mounts = arm_geometry(model, robot.data)
    judge = create_judge(task, model, robot.data)
    lock = Lock()
    status = "interrupted"
    final = None
    monitor = None

    def save_result():
        if control:
            final.update(operator_mode="skydive", screen_commands=control.commands)
        final.update(status=status, model=model_names["outer"], agent_models=model_names,
                     round_budget=rounds, grasp_mode="direct", dual_agent=True, wrist_planner="c12_search",
                     startup_scan=startup_scan and "curriculum" not in task,
                     reasoning_effort=os.getenv("VLM_REASONING_EFFORT"),
                     wrist_reasoning_effort=os.getenv("VLM_WRIST_REASONING_EFFORT") or os.getenv("VLM_REASONING_EFFORT"),
                     human_input_count=monitor.injected_count if monitor is not None else 0)
        (directory/"result.json").write_text(json.dumps(final, ensure_ascii=False, indent=2)+"\n", encoding="utf8")

    try:
        with ExitStack() as stack:
            if "curriculum" in task:
                judge.trace = stack.enter_context((directory/"object_path.jsonl").open("w", encoding="utf8", buffering=1))
            path = stack.enter_context((directory/"base_path.jsonl").open("w", encoding="utf8", buffering=1))
            monitor = stack.enter_context(serve_panel(directory, panel_port, control=control))
            monitor.agents.report(0, "initializing")
            worker = stack.enter_context(simulate(robot, judge, lock, viewer, path, control))
            stack.enter_context(fresh_map(directory, address=MAP, ports=(OBS, STATE, SERVO),
                                          worker=worker, arm_mounts=mounts))
            client = SimRobot(check_simulation=lambda: check_simulation(worker))
            stack.callback(client.close)
            align_arm(client.model, mounts)
            # Keep the map REQ socket on one thread for its entire lifetime.
            io = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot"))

            def on_robot(function, *args, **kwargs):
                return io.submit(function, *args, **kwargs).result()

            maps = on_robot(MapClient, MAP)
            stack.callback(on_robot, maps.close)
            controller = Controller(client, maps, compare_map=True, track_carry=True)

            def sim_time():
                with lock:
                    return round(float(robot.data.time) - judge.start, 3)

            navigator = Navigator(directory, robot, lock, monitor.agents.report)
            calls = stack.enter_context((directory / "calls.jsonl").open("w", encoding="utf8", buffering=1))
            calls_lock = Lock()

            @contextmanager
            def log(number, name, arguments):
                entry = dict(round=number, tool=name, arguments=arguments, start=sim_time())
                try:
                    check_simulation(worker)
                    yield entry
                except Exception as exc:
                    entry["error"] = str(exc)
                    raise
                finally:
                    entry["end"] = sim_time()
                    with calls_lock:
                        calls.write(json.dumps(entry, ensure_ascii=False) + "\n")

            def route(start, goal):
                # Only a draft. Replan from measured geometry before any real drive.
                reader = MapClient(MAP, timeout=3)
                try:
                    view = reader.call("route_preview")
                    scene = Scene.read(Path(view["file"]), view["period"])
                    with lock:
                        scene.arm_boxes = travel_boxes(robot, robot.base())
                    drive, hit = plan_route(np.asarray(start), np.asarray(goal), scene, Event())
                    if hit:
                        raise ValueError(str(hit))
                    return drive.samples.tolist()
                finally:
                    reader.close()

            def execute(name, arguments):
                with log(loop.round, name, arguments) as entry:
                    if name == "refresh_map" and not arguments.get("name"):
                        result = dict(text=maps.call("scan_view", after_ns=time_ns()), images=[])
                    elif name == "scan_360":
                        if client.held_target:
                            raise ValueError("Release observe3d hold before a scan.")
                        result = navigator.scan(loop.round, client, maps)
                    elif name == "travel_arm":
                        axis, target = next(iter(arguments.items()))
                        view = maps.call("route_preview")
                        scene = Scene.read(Path(view["file"]), view["period"])
                        if not len(scene.points):
                            raise ValueError("No measured geometry for arm clearance")
                        hit = check_adjustment(robot, lock, scene, axis, target, Event())
                        outcome = dict(target_reached=False, reason=hit) if hit else dict(
                            target_reached=move_arm(client, axis, target))
                        result = dict(text=outcome, images=[])
                    else:
                        result = controller.execute(name, arguments)
                    entry["result"] = result["text"]
                    return result

            profile = outer_profile(wrist_search=True)
            recorder = operator_recorder(models["outer"], directory, profile, monitor)
            blender = BlenderSession(blender_bin, directory / "blender")
            stack.callback(blender.close)
            blender.follow(directory / "map/pointclouds.npz")
            planner = WristPlanner(models["wrist"], directory, client, blender, profile)
            planner.report = monitor.agents.wrist
            if control is None:
                planner.ahead = Lookahead(models["outer"], directory, route,
                                          profile.tools["move_gripper"]["schema"]["properties"]["waypoints"])
            runtime = NavigationRuntime(navigator, client, MAP, log)
            loop_type = VlmLoop
            if control:
                from harness_sim.control import ScreenLoop
                loop_type = ScreenLoop
                control.check_worker = lambda: check_simulation(worker)
            loop = loop_type(recorder, controller.snapshot, monitor, profile=profile, execute=execute,
                           runtime=runtime, planner=planner, io_executor=io,
                           human_input=monitor.drain_input, pending_input=monitor.has_pending_input)
            if control:
                control.attach(loop)
            if "curriculum" in task:
                from .curriculum import HEAD_PAN
                motion = on_robot(client.look_at, HEAD_PAN, -.6)
                if not motion["target_reached"]:
                    raise RuntimeError(f"Training view could not be reached: {motion}")
                on_robot(maps.call, "scan_view", after_ns=time_ns())
            else:
                monitor.agents.report(0, "scanning" if startup_scan else "capture")
                scan = on_robot(initial_map, client, maps, runtime.navigator, startup_scan=startup_scan)
                if scan is None:
                    planner.startup_single_view = True
                elif not scan["completed"]:
                    planner.startup_partial = scan

            async def settle():
                until = sim_time() + (.60 if "curriculum" in task else .36)
                while sim_time() < until:
                    check_simulation(worker)
                    await asyncio.sleep(.02)

            async def episode():
                nonlocal final, status
                instruction = task["instruction"]
                areas = {o["goal"] for o in task["objects"] if "goal" in o}
                legend = {"recycle":"The shallow green tray is the recycling area.", "prep":"The light green mat on the counter marks the prep area.",
                          "breakfast":"The light green mat on the dining table marks the breakfast area.",
                          "island_breakfast":"The light green mat on the island marks the breakfast area."}
                instruction = " ".join([instruction, *(text for name, text in legend.items() if name in areas)])
                if control:
                    control.instruction = instruction
                for i in range(rounds):
                    check_simulation(worker)
                    await loop.step([instruction] if i == 0 else [])
                    if control and control.ending:
                        break
                    if runtime.task:
                        continue  # Consume the drive receipt before scoring or taking another action.
                    await settle()
                    with lock:
                        progress = judge.report()
                    # Scoring stays in the monitor. Never send privileged state to the planner.
                    monitor.agents.report(loop.round, "score", score=progress["score"], placed=progress["placed"])
                    if progress["success"]:
                        break
                monitor.agents.report(loop.round, "draining")
                if runtime.task:
                    if control:
                        await runtime.stop(interrupt=True)
                    await runtime.drain(loop)
                    await settle()
                monitor.close_input()
                with lock:
                    report = dict(judge.report(), events=list(judge.events))
                await loop.finish()
                check_simulation(worker)
                final = report
                status = "finished"
                monitor.agents.report(loop.round, status, success=report["success"], score=report["score"])

            async def managed_episode():
                try:
                    await episode()
                except BaseException:
                    await runtime.stop(interrupt=True)
                    await planner.close()
                    raise
                finally:
                    (directory/"tool_history.json").write_text(
                        json.dumps(loop.tool_history, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

            asyncio.run(managed_episode())
    finally:
        if status != "finished":
            with lock:
                final = dict(judge.report(), events=list(judge.events))
        save_result()
        print(json.dumps({k:v for k,v in final.items() if k != "events"}, ensure_ascii=False), flush=True)
    return directory
