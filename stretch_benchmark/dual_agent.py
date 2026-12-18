"""One robot owner and one asynchronous, read-only wrist planner."""
import asyncio
from dataclasses import dataclass, field
import json
from math import remainder, tau
from subprocess import TimeoutExpired
from time import monotonic

import numpy as np
from jsonschema import validate, ValidationError
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelRequest, ModelResponse, SystemPromptPart, TextPart, ToolCallPart, UserPromptPart
from rpent.planner.request_log import RecordingModel
from stretch3_harness.compact_context import compact, robot_state
from stretch3_harness.scene_compare import revision
from stretch3_harness.gripper_path import POSE_AXES, waypoint_pose
from stretch3_harness.prompts import OBSERVATION_TOOLS, TOOLS, VlmProfile
from .blender_workspace import Workspace, check_start, motion_key, read_snapshot, robot_model, SnapshotRobot
from .pickup import approach, choose_pickup, prepare_clearance, validate_pickup


OUTER = """You operate Stretch 3. Own perception, map quality, navigation, delegation
and execution. Follow the human's task and constraints across rounds. Stop instructions
override all activity. Briefly state the purpose and call tools. Use English unless asked otherwise.
Map coordinates are absolute metres, XYZ Euler radians. Base +X forward, +Y left, arm extends
right. Gripper poses target link_grasp_center. Only pixels inside the cyan outline are live.

Build task-relevant surfaces before delegating. Use head and wrist RGB-D, sam3 with the
same instance name, refresh_map(name) for both views, or compare_object and repair_object
for specific discrepancies. Look for contact surfaces, support and clearance. A stored
center is not a fresh measurement. Use a different view for occlusion. Don't repeat static
measurements. Batch independent work. Never delete or remap a carried object. Verify
retention from relative motion and support. Keep the arm pose when navigating with a load.

For an ordinary round object with clear approach and overhead space, map once
and prefer graspgenx_pick with lift_m for a checked pickup in one move. Batch sam3 and pickup when the name
is known. reachable_xyz is a conservative sample, not an IK limit. Try the current
station before repositioning. Check retention after lifting. Use move_gripper
directly for known routes, including placement in open space. Reserve consult_blender
for precise marks, tight passages, unusual constraints or unresolved grasp failures.
Own navigation and camera positioning. Send one complete wrist goal with constraints,
destination and measured evidence. The investigator chooses the route.

Batch consult_blender with independent work when useful. While it plans, turn the head,
map the next destination, check a navigation route or supply requested detail.
When asked for detail, measure the missing surface now. observe3d reads an existing
instance only. For unmapped clearance use distinct back_project pixels, refresh_map
or change view then measure. The suggested tool and label are optional. Resume with
yield_plan after measuring, or override directly if this investigation cannot help.
A ready path stays queued. Finish useful preparation, then call yield_plan once to
execute it. If busy it will wait. No polling, duplicate planning or waypoint approval.
Moving the base, wrist or fingers invalidates the path. Cancel for a major scene change.
Never assume a command succeeded. Check the measured outcome and current scene."""


INNER = """Plan only the requested Stretch 3 wrist path using the latest observed map.
No robot authority. Use absolute map metres and XYZ Euler radians at link_grasp_center,
arm toward base right. Blue hand is measured, red is a trial, mint pads, gold target,
purple estimated load and pink measured focus. Check swept space including the load.
Pad gaps are unsigned samples, IK is waypoint-only. Missing points do not imply clearance.
Compare nearest_map_xyz_m with target and support bounds. Scene points can include the target.

Explore the full brief in one route where possible. Batch up to eight preview_move
alternatives from the same start, estimating goal_progress and remaining_decisions.
Combine poses, finger opening and closure as appropriate. Prefer useful progress and
balanced stable contact. Closing retracts the fingers. For round objects contact_fit
reports pad gaps (negative overlap), local center offset (+X shallow), estimated first
touch and a contact_hint. Correct shallow or one-sided grips before proposing.
Use inspect only if a different view matters. Propose a rendered ID promptly when
supported. It can be executed as submitted. Use scope=progress only for a useful
partial path requiring new state. Request a specific observation if blocked by missing
geometry. Request observable surfaces or pixels, never invented map names. If prior
measurements cannot resolve the gap, try a different path, propose useful progress or
report_limit instead of repeating the same request. Never certify a physical result."""


def tool(description, **properties):
    return dict(description=description, schema=dict(type="object", properties=properties,
                required=list(properties), additionalProperties=False))


TEXT = {"type": "string", "minLength": 1}
XYZ = dict(type="array", minItems=3, maxItems=3, items=dict(type="number"))
CONSULT = tool("Plan a whole wrist goal in the background for precision or fewer trials. "
               "Give the exact mapped target (empty only for free space), constraints and surface evidence. "
               "Can accompany independent observations.",
               goal=TEXT, evidence=TEXT, target={"type": "string"})
CONSULT["schema"]["properties"]["focus_m"] = dict(XYZ, description="Measured map XYZ of mark or contact site in m.")
INSPECT = tool("Reframe measured or latest preview views. Map center, width in m, orbit angles in degrees.",
               center=XYZ,
               span=dict(type="number", minimum=.06, maximum=5),
               azimuth=dict(type="number", minimum=-360, maximum=360),
               elevation=dict(type="number", minimum=-90, maximum=90))
SENSING = ("look_at", "back_project", "sam3", "refresh_map", "observe3d", "birdseye")
READS = {"query_object", "observe3d", "back_project", "birdseye"}
CARRYING = {"candidate", "uncertain", "moving_with_gripper", "retained_likely"}
BLENDER_BATCH_LIMIT = 8
ESTIMATES = dict(
    goal_progress=dict(type="number", minimum=0, maximum=1,
                       description="Fraction of the current geometric brief achieved by this route (1 = complete)."),
    remaining_decisions=dict(type="integer", minimum=0, maximum=20,
                             description="Estimated further outer decisions to finish this brief after the route."))


WRIST_GUIDANCE = """Use move_gripper directly for clear motions. Use Blender for precise contacts,
uncertain approaches, or parameter search. Give a spatial goal, measured evidence,
allowed contacts and stop boundaries. Leave timing and outcome verification to yourself.
Use control_wrist alone for live refinement and execution at the current station.
For a virtual investigation use plan_wrist_path. You may prepare independent observations
while it plans. Approve with execute_wrist_path(job), or cancel_plan for a changed scene.
If asked for a specific missing surface, measure it before resume_wrist_path(job).
Never assume success. Verify grasp and release from the latest views. For placement
with unchanged grip and orientation estimate release z from destination surface z
plus placement_reference.offset_m. Check clearance for the entire object."""


def outer_profile(*, wrist_search=False):
    tools = dict(TOOLS, refresh_map=tool("Refresh head geometry or a stationary named surface from both cameras."))
    tools["refresh_map"]["schema"]["properties"]["name"] = dict(TEXT, description=(
        "Optional stationary instance to update from both head and wrist RGB-D. Omit for head geometry."))
    tools["compare_object"] = tool("Check one mapped instance against this round's cameras before a repair.", name=TEXT)
    repair = tool("Compare and repair a stationary target. support removes probable support-plane "
                  "leaks, extra removes contradicted samples, fill adds measured missing samples. "
                  "Optionally limit to a map sphere with center_m and radius_m. Call alone.",
                  name=TEXT, mode=dict(type="string", enum=["support", "extra", "fill"]))
    repair["schema"]["properties"].update(center_m=XYZ, radius_m=dict(type="number", exclusiveMinimum=0))
    tools["repair_object"] = repair
    pick = tool("Refresh a stationary SAM3 target and compare grasps. Call last. Supply lift_m to "
                "authorize one checked approach, closure and vertical lift now. Omit lift_m for "
                "planning only. No motion on failed checks. Verify the measured result.", name=TEXT)
    pick["schema"]["properties"]["lift_m"] = dict(type="number", exclusiveMinimum=0,
        description="Requested vertical lift in metres for a routine pickup with clear space above.")
    tools["graspgenx_pick"] = pick
    tools["observe3d"] = dict(tools["observe3d"], description=(
        "Read stored surface bounds, percentiles, continuity and viewpoint novelty. Full points "
        "are available in Blender. Optional hold tracks a stationary object with the head."))
    from .navigation import navigation_profile
    tools["travel_arm"] = dict(description="Adjust one body-relative joint at rest after a swept clearance check. "
        "Use metres for lift/arm and radians for wrist_yaw. Do not change the fingers.",
        schema=dict(type="object", minProperties=1, maxProperties=1, additionalProperties=False,
                    properties={k: dict(type="number") for k in ("lift", "arm", "wrist_yaw")}))
    prompt = OUTER
    if wrist_search:
        tools.pop("graspgenx_pick")
        prompt = OUTER.split("For an ordinary round object")[0] + WRIST_GUIDANCE
    return navigation_profile(VlmProfile(prompt, tools))


def transit_tools():
    wait = tool("Wait for navigation completion or human input. Call alone.")
    wait["schema"]["properties"]["on_progress"] = dict(type="boolean",
        description="Also wake on first view or after 0.35 m or 0.6 rad of progress.")
    return dict(query_object=TOOLS["query_object"],
                observe3d=tool("Read a stored surface without moving the head.", name=TEXT),
                wait_for_event=wait, stop_navigation=tool("Brake and return to stationary observation.", reason=TEXT))


def parse(call, tools):
    if call.tool_name not in tools:
        raise ValueError(f"Unavailable tool {call.tool_name}. Use registered tools.")
    args = call.args_as_dict()
    validate(args, tools[call.tool_name]["schema"])
    json.dumps(args, allow_nan=False)
    return args


def preview_candidates(calls, tools):
    """Keep speculative estimates separate from executable waypoint arguments."""
    actions, estimates = [], []
    for call in calls:
        args = dict(parse(call, tools))
        estimates.append({k: args.pop(k) for k in ESTIMATES if k in args})
        actions.append(dict(tool="move_gripper", arguments=args))
    return actions, estimates


def image(data):
    return BinaryContent(data=data, media_type="image/png")


def dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def request(system, content):
    return [ModelRequest(parts=[SystemPromptPart(system), UserPromptPart(content)])]


def execution_record(call):
    """Compare against the waypoint actually attempted, including partial paths."""
    result = call.get("outcome", {})
    record = dict(tool=call["tool"], arguments=call["arguments"],
                  status=result.get("status", call["status"]))
    if "target_reached" in result:
        record["reached"] = result["target_reached"]
    if call.get("message") or result.get("reason"):
        record["reason"] = result.get("reason") or call["message"]
    measured = result.get("measured_pose_map")
    if call["tool"] != "move_gripper" or not measured or "start_pose_map" not in result:
        return record
    record["measured"] = measured
    if record["status"] == "invalid_step":
        return record
    waypoints = call["arguments"]["waypoints"]
    end = result.get("failed_waypoint", len(waypoints))
    target = result["start_pose_map"]
    for wp in waypoints[:end]:
        target = waypoint_pose(target, wp)
    record.update(waypoint=end, target=target)
    # IK failures have no executed endpoint for the failed waypoint.
    if record["status"] != "ik_failed":
        record["measured_minus_target"] = {
            k: round(measured[k] - target[k] if k in POSE_AXES[:3] else remainder(measured[k] - target[k], tau), 6)
            for k in POSE_AXES}
    return record


def narrows(waypoints, measured):
    for wp in waypoints:
        if "open_fraction" in wp:
            if measured is None or wp["open_fraction"] < measured:
                return True
            measured = wp["open_fraction"]
    return False


def points_for(snapshot, name):
    return snapshot["semantic_points"][snapshot["semantic_labels"] == name]


def major_change(old, new):
    """Ignore additions and resampling. Require geometric evidence of a changed target."""
    if not len(new):
        return "target removed from map"
    if revision(old) == revision(new):
        return
    from scipy.spatial import cKDTree
    distances = cKDTree(new).query(old)[0]
    if np.mean(distances < .008) > .8:
        return
    shift = np.linalg.norm(np.median(new, axis=0) - np.median(old, axis=0))
    if shift > .03 and np.median(distances) > .012:
        return "target displaced"
    if min(len(old), len(new)) >= 10:
        axes = []
        for points in (old, new):
            values, vectors = np.linalg.eigh(np.cov(points.T))
            # Only compare a well-defined long axis or surface normal.
            gaps = np.diff(values) / max(values[-1], 1e-9)
            axes.append((vectors, gaps))
        for i, axis in ((0, 0), (1, 2)):
            if min(gaps[i] for _, gaps in axes) > .25:
                cosine = abs(axes[0][0][:, axis] @ axes[1][0][:, axis])
                if cosine < np.cos(np.deg2rad(25)):
                    return "target orientation changed"
    if np.median(distances) > .025:
        return "target surface changed"


def visible_change(current, name):
    state = current["text"]
    if any(o["name"] == name for obs in state.get("possibly_missing_objects", {}).values() for o in obs):
        return "live view exposes the former target location"
    depth = [v[name] for v in current.get("map_depth", {}).values() if name in v]
    reliable = [r["live_minus_map_m_p10_50_90"] for r in depth if r["valid_pixels"] >= 20]
    if reliable and all(q[0] > .04 for q in reliable):
        return "live depth is behind the target"
    track = state.get("grasp_tracking", {})
    if track.get("name") == name and track.get("status") == "lost":
        return "tracked object lost"


@dataclass
class Job:
    brief: dict
    origin: int
    task: asyncio.Task | None = None
    ready: dict | None = None
    detail: dict | None = None
    previous_request: dict | None = None
    last_preview: dict | None = None
    evidence_start: int = 0
    evidence: list = field(default_factory=list)
    dispatched: dict | None = None
    reference: dict | None = None
    target_points: np.ndarray | None = None

    authorized: bool = False
    segments: int = 0
    refreshed: bool = False
    wrist_image: bytes | None = None
    requested: bool = False
    references: list = field(default_factory=list)
    routes: list = field(default_factory=list)
    limits: list = field(default_factory=list)

    def request_detail(self, detail):
        self.detail = detail
        self.evidence_start = len(self.evidence)

    def needs_measurement(self):
        return bool(self.detail and self.previous_request and len(self.evidence) == self.evidence_start)


class BlenderPlanner:
    wrist_search = False
    inner_prompt = INNER

    def __init__(self, backend, directory, robot, blender, profile):
        self.report = None
        self.directory = directory / "blender"
        self.map_file = directory / "map/pointclouds.npz"
        self.inner = RecordingModel(backend, self.directory, self.inner_prompt)
        self.robot, self.blender = robot, blender
        self.geometry = robot_model()
        self.external = profile.tools
        self.job = self.review = self.grasp_candidate = None
        self.ahead = None
        self.notice = None
        self.reads = set()
        self.last_motion = None
        self.serial = 0
        self.configure_tools()

    def configure_tools(self):
        move = self.external["move_gripper"]
        props = dict(move["schema"]["properties"], **ESTIMATES)
        self.virtual = {
            "preview_move": dict(move, description="Virtual only. " + move["description"],
                                 properties=props, schema=dict(move["schema"], properties=props)),
            "inspect": INSPECT,
            "propose": tool("Submit a rendered route for execution.", preview_id=TEXT,
                            reason=TEXT, verify=TEXT, scope=dict(type="string", enum=["progress", "complete"])),
            "need_observation": tool("Identify one missing spatial measurement obtainable with the named tool.",
                                     missing=TEXT, tool=dict(type="string", enum=list(SENSING)), path_change=TEXT),
            "report_limit": tool("Report a geometric limitation when no useful segment fits the brief.",
                                 geometry=TEXT, alternative=TEXT),
        }
        self.virtual["need_observation"]["schema"]["properties"]["name"] = dict(
            TEXT, description="Optional suggested surface name. Omit if unknown.")
        self.virtual["propose"]["schema"]["properties"]["need_observation"] = self.virtual["need_observation"]["schema"]

    def log(self, **event):
        if self.report:
            self.report(int(self.folder.name.split("_")[1]), event)
        with (self.folder / "handoff.jsonl").open("a", encoding="utf8") as stream:
            print(dump(dict(event, elapsed_s=round(monotonic() - self.started, 3))), file=stream)
        print("[dual-agent] " + dump(event)[:300], flush=True)

    async def cancel(self, reason):
        if self.ahead:
            self.ahead.discard()
        job, self.job = self.job, None
        if not job:
            return
        if job.task:
            job.task.cancel()
            await asyncio.gather(job.task, return_exceptions=True)
        self.log(cancelled=reason, origin=job.origin)

    async def close(self):
        await self.cancel("episode ended")

    def workspace(self, folder, snapshot, state, brief, robot):
        return Workspace(self.blender, folder, snapshot, state, robot, self.geometry,
                         brief["target"], brief.get("focus_m"))

    async def pickup(self, args, report, current, number, refresh, pending_input):
        """Only an explicit lift request from the owner can turn a plan into motion."""
        name = args["name"]
        brief = dict(target=name, goal=f"Pick up and lift {args['lift_m']:g} m")
        self.serial += 1
        self.log(started=brief, origin=number, investigation=self.serial)
        try:
            if self.job:
                raise ValueError("Another wrist task is active")
            state = current["text"]
            source = await asyncio.to_thread(read_snapshot, self.map_file)

            def search():
                work = self.workspace(self.folder, source, state, brief, SnapshotRobot(state))
                return choose_pickup(work, report, args["lift_m"], f"j{self.serial:03d}_00")

            self.log(checking="GraspGen-X", count=1 + len(report.get("alternatives", [])))
            ident, trial = await asyncio.to_thread(search)
            self.log(submitted=ident, scope="complete")
            proposal = dict(preview_id=ident, scope="complete", reason=brief["goal"],
                            verify="Check retention from the measured motion and live views.")
            self.job = Job(brief, number, ready=dict(proposal=proposal, trial=trial,
                           source=source, start=state, pickup=True))
            ready = await self.receive(current, refresh, pending_input)
            if ready:
                return ready[1][0]
        except (ValueError, RuntimeError, OSError, TimeoutExpired) as exc:
            self.notice = dict(error=str(exc)[:300])
            self.log(rejected=self.notice["error"])

    async def investigate(self, job, ask, state, folder, serial):
        """No live robot, RPC or execution tools. Render only for an actual investigation."""
        brief = job.brief
        robot = await asyncio.to_thread(SnapshotRobot, state)
        snapshot = await asyncio.to_thread(read_snapshot, self.map_file)
        target = brief["target"]
        if target and job.target_points is not None:
            if reason := major_change(job.target_points, points_for(snapshot, target)):
                return dict(error=reason)
        workspace = await asyncio.to_thread(self.workspace, folder, snapshot, state, brief, robot)
        info, png = await asyncio.to_thread(workspace.current)
        fields = ("base_pose", "gripper_pose_map", "joint_angles", "measured_open_fraction",
                  "reachable_xyz", "grasp_tracking")
        context = ["Wrist task " + dump(brief), "Start " + dump(robot_state({k: state[k] for k in fields if k in state})),
                   "Geometry " + dump(compact({k: info[k] for k in (
                       "target_bounds_m", "pads", "contact_fit", "carried") if k in info}))]
        if job.reference:
            reference = job.reference.copy()
            if "waypoints" in reference:
                reference.pop("proposed_actions", None)
            context.append("Optional grasp geometry " + dump(compact(reference)))
        if self.last_motion and (job.evidence or not self.last_motion.get("reached", True)):
            context.append("Last measured motion " + dump(compact(self.last_motion)))
        if job.previous_request:
            context.append("Previous request (not a measurement) " + dump(job.previous_request))
            if job.last_preview:
                context.append("Previous trial only. Re-preview from the latest state before proposing " +
                               dump(compact(job.last_preview)))
        latest, previews, history = [image(png)], {}, []
        seen = set()
        for step in range(1, 7):
            tools = self.virtual.copy()
            if not previews:
                tools.pop("propose")
            if step == 6:
                tools = {k: v for k, v in tools.items() if k in ("propose", "need_observation", "report_limit")}
            content = [*context, *latest]
            if history:
                content.append("Trials " + dump(compact(history[-8:])))
            if job.evidence:
                content.append("Recent measured results " + dump(compact(job.evidence[-5:])))
            self.log(planning=step, investigation=serial)
            _, calls = await ask(request(INNER, content), model=self.inner, tools=tools)
            key = f"j{serial:03d}_{step:02d}"
            try:
                if calls[0].tool_name in ("inspect", "preview_move"):
                    self.log(checking=calls[0].tool_name, count=len(calls), investigation=serial)
                    refreshed = await asyncio.to_thread(read_snapshot, self.map_file)
                    if target and (reason := major_change(points_for(snapshot, target), points_for(refreshed, target))):
                        return dict(error=reason)
                    snapshot = refreshed
                    workspace = await asyncio.to_thread(self.workspace, folder, snapshot, state, brief, robot)
                if all(c.tool_name == "preview_move" for c in calls):
                    if len(calls) > BLENDER_BATCH_LIMIT:
                        raise ValueError("Compare up to eight paths.")
                    candidates, estimates = preview_candidates(calls, tools)
                    signature = (frozenset(map(motion_key, candidates)), revision(points_for(snapshot, target)))
                    if signature in seen:
                        history.append(dict(error="Already checked. Select a rendered ID or change the route."))
                        continue
                    seen.add(signature)
                    reports, rendered = await asyncio.to_thread(workspace.batch, key, candidates, estimates=estimates)
                    history.extend(reports)
                    if not rendered:
                        prefixes = list(zip(candidates, reports))
                        variants, guesses = [], []
                        for action, report, estimate in zip(candidates, reports, estimates):
                            if "joint_arm_l" in report.get("rejected", "") and "failed_waypoint" in report:
                                for variant in workspace.rotation_variants(action, report["failed_waypoint"]):
                                    variants.append(variant)
                                    guesses.append(estimate)
                        if variants:
                            self.log(checking="rotation", count=min(len(variants), BLENDER_BATCH_LIMIT))
                            checked, rendered = await asyncio.to_thread(
                                workspace.batch, key + "_turn", variants[:BLENDER_BATCH_LIMIT],
                                estimates=guesses[:BLENDER_BATCH_LIMIT])
                            history.extend(checked)
                            prefixes.extend(zip(variants, checked))
                    if not rendered:
                        partial = [dict(action, arguments=dict(action["arguments"],
                                   waypoints=action["arguments"]["waypoints"][:r["failed_waypoint"]-1]))
                                   for action, r in prefixes if r.get("failed_waypoint", 0) > 1]
                        if partial:
                            partial.sort(key=lambda a: len(a["arguments"]["waypoints"]), reverse=True)
                            partial = partial[:BLENDER_BATCH_LIMIT]
                            reports, rendered = await asyncio.to_thread(workspace.batch, key + "_partial", partial)
                            history.extend(reports)
                            history.append(dict(partial="Only earlier waypoints fit. Use progress if unfinished."))
                    if rendered:
                        latest = []
                        for ident, (trial, view) in rendered.items():
                            previews[ident] = trial, snapshot
                            latest.extend([ident, image(view)])
                    self.log(previews=list(rendered), investigation=serial)
                    continue
                if len(calls) != 1:
                    raise ValueError("Only preview_move may be batched.")
                call = calls[0]
                args = parse(call, tools)
                if call.tool_name == "inspect":
                    ident = next(reversed(previews), None)
                    action = previews[ident][0]["action"] if ident else None
                    _, png = await asyncio.to_thread(workspace.preview, key, action, args)
                    latest = ["Reframed " + (ident or "measured"), image(png)]
                elif call.tool_name == "propose":
                    ident = args["preview_id"]
                    if ident not in previews:
                        raise ValueError("Select a rendered ID from this investigation.")
                    trial, source = previews[ident]
                    self.log(submitted=ident, scope=args["scope"], investigation=serial)
                    return dict(proposal=args, trial=trial, source=source, start=state)
                else:
                    if call.tool_name == "need_observation":
                        if previews:
                            ident = next((key for key in reversed(previews) if key in args["missing"]),
                                         next(reversed(previews)))
                            job.last_preview = dict(id=ident, action=previews[ident][0]["action"])
                        self.log(request=args, investigation=serial)
                    return {call.tool_name: args}
            except (ValueError, ValidationError, AssertionError) as exc:
                self.log(invalid_trial=str(exc)[:280], investigation=serial)
                history.append(dict(error=str(exc)[:280]))
        return dict(error="No path selected in six decisions.")

    def start(self, ask, current):
        job = self.job
        self.serial += 1
        self.log(started=job.brief, origin=job.origin, investigation=self.serial)
        job.task = asyncio.create_task(self.investigate(job, ask, current["text"], self.folder, self.serial))

    def validate_motion(self, current, args):
        state = current["text"]
        if narrows(args["waypoints"], state.get("measured_open_fraction")) and not (
                current["images"].get("head_rgb") and current["images"].get("wrist_rgb")
                and state.get("measured_open_fraction") is not None):
            raise ValueError("Closing requires live head and wrist views and a measured opening.")
        check_start(self.robot, state["gripper_pose_map"], state["joint_angles"]["gripper_rad"], state["base_pose"])

    async def collect(self):
        """Collect once. A finished investigation cannot preempt the owner's work."""
        job = self.job
        try:
            result = await job.task
            job.task = None
            if "need_observation" in result:
                job.request_detail(result["need_observation"])
            elif "proposal" not in result:
                self.notice = result
                await self.cancel(str(result)[:300])
            else:
                job.ready = result
                self.log(ready=result["proposal"]["preview_id"], origin=job.origin)
        except Exception as exc:
            self.notice = dict(error=str(exc)[:320] or type(exc).__name__)
            await self.cancel(self.notice["error"])

    async def receive(self, current, refresh, pending_input=None):
        job = self.job
        if job.task:
            await self.collect()
        if not job.ready:
            return
        result, job.ready = job.ready, None
        try:
            # The outer loop checks queued operator input just before dispatch.
            if self.wrist_search:
                await self.measure(current, refresh, job, dispatch=True)
            elif refresh:
                await refresh()
            brief, state = job.brief, current["text"]
            target = brief["target"]
            latest = await asyncio.to_thread(read_snapshot, self.map_file)
            source = result["source"]
            if target:
                reason = visible_change(current, target) or major_change(
                    points_for(source, target), points_for(latest, target))
                if not reason and job.target_points is not None:
                    reason = major_change(job.target_points, points_for(latest, target))
                if reason:
                    raise ValueError(reason)
            if str(source.get("carried_name", "")) != str(latest.get("carried_name", "")):
                raise ValueError("Carried object changed")
            trial = result["trial"]
            args = trial["action"]["arguments"]
            start = result["start"]
            check_start(self.robot, start["gripper_pose_map"], start["joint_angles"]["gripper_rad"], start["base_pose"])
            # Refresh collision evidence and IK without a render or another model call.
            work = self.workspace(self.folder, latest, state, brief, self.robot)
            if result.get("pickup"):
                if state.get("grasp_tracking", {}).get("status") in CARRYING:
                    raise ValueError("Possible load already in hand")
                prepare_clearance(work)
            fresh = work.trial(trial["action"])
            if brief.get("view_only"):
                from .wrist_view import check_view
                check_view(fresh)
            if result.get("pickup"):
                validate_pickup(fresh)
            for label, pad in fresh["pads"].items():
                before = trial["pads"][label].get("sampled_min_map_gap_m")
                if before is not None and before > .015 and pad.get("sampled_min_map_gap_m", 1) < .002:
                    raise ValueError("New obstruction along the finger path")
            old_gap = trial.get("carried", {}).get("sampled_min_scene_gap_m")
            if old_gap is not None and old_gap > .015 and fresh.get("carried", {}).get("sampled_min_scene_gap_m", 1) < .002:
                raise ValueError("New obstruction along the carried path")
            self.validate_motion(current, args)
            if pending_input and pending_input():
                raise ValueError("Human input during pickup planning")
        except Exception as exc:
            self.notice = dict(error=str(exc)[:320] or type(exc).__name__)
            await self.cancel(self.notice["error"])
            return
        job.dispatched = result["proposal"]
        self.review = dict(job=job.origin, target=target, **job.dispatched)
        if job.authorized:
            # Live wrist segments leave gaze control with the outer operator.
            args = dict(args, command_head=False)
            job.segments += 1
            self.review.update(authorized=True, segment=job.segments)
        self.log(dispatch=self.review, action=dict(trial["action"], arguments=args))
        return ModelResponse(parts=[TextPart(job.dispatched["reason"])]), [ToolCallPart("move_gripper", args)]

    def record_round(self, entry):
        for call in entry["calls"]:
            name, args = call["tool"], call["arguments"]
            if call["status"] == "not_executed":
                continue
            outcome = call.get("outcome", {})
            if name not in OBSERVATION_TOOLS or name in ("sam3", "refresh_map", "repair_object", "delete_object"):
                self.reads.clear()
            if name in ("move_gripper", "navigate_to", "travel_arm", "scan_360", "graspgenx_pick") or (
                    name == "delete_object" and self.grasp_candidate and args.get("name") == self.grasp_candidate["name"]):
                self.grasp_candidate = None
            if name == "graspgenx_pick" and outcome.get("status") == "plan_ready":
                self.grasp_candidate = dict(name=args["name"], **{k: outcome.get(k) for k in (
                    "proposed_actions", "recommended_open_fraction", "reference_status")})
                if outcome.get("waypoints_map"):
                    self.grasp_candidate["waypoints"] = approach(outcome)
            if name == "move_gripper":
                self.last_motion = execution_record(call)
                job = self.job
                if job and job.dispatched:
                    done = job.dispatched
                    self.log(executed=self.last_motion)
                    reached = (call["status"] == "executed" and outcome.get("target_reached")
                               and outcome.get("completed_waypoints") == len(args["waypoints"]))
                    if done["scope"] == "progress" and reached:
                        job.dispatched = job.reference = job.target_points = None
                        job.evidence = [dict(completed=done["reason"], verify=done["verify"])]
                        job.previous_request = job.last_preview = None
                        job.refreshed = False
                        job.routes.clear()
                        job.limits.clear()
                        job.references.clear()
                        job.request_detail(done.get("need_observation"))
                        if job.detail:
                            self.log(request=job.detail, origin=job.origin)
                    else:
                        if self.ahead and self.ahead.task:
                            if reached and self.ahead.origin == job.origin:
                                self.ahead.completed = True
                            else:
                                self.ahead.discard()
                        self.job = None
            if call["status"] != "executed":
                continue
            if self.ahead:
                self.ahead.remember(entry["round"], name, args, outcome)
            if name in READS:
                self.reads.add((name, dump(args)))
            if self.job and name in (*SENSING, "repair_object", "compare_object"):
                job = self.job
                if job.detail or args.get("name", job.brief["target"]) == job.brief["target"]:
                    data = {k: outcome[k] for k in (
                        "point_xyz", "updated", "center", "updated_cameras", "objects", "geometry_count",
                        "point_count", "bounds_m", "percentiles_5_95_m", "regions_m", "views") if outcome.get(k)}
                    if not data or outcome.get("updated") is False:
                        continue
                    if any(e.get("tool") == name and e["arguments"].get("name") == args.get("name")
                           and e.get("data") == data for e in job.evidence):
                        continue
                    job.evidence.append(dict(tool=name, arguments=args, data=data))
                    if job.detail:
                        self.log(measured=name, surface=args.get("name"), origin=job.origin)
        # A skipped pickup (e.g. no SAM match) never created a dispatch to finish.
        if self.ahead and not self.job and not self.ahead.completed:
            self.ahead.discard()

    async def plan(self, ask, messages, current, number, *, new_input=False, refresh=None):
        self.folder = self.directory / f"round_{number:03d}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.started, self.review = monotonic(), None
        if new_input:
            await self.cancel("New human input")
            self.grasp_candidate = None
        if current["text"].get("navigation_in_progress"):
            # The wrist planner uses a measured stationary start. Never create or dispatch
            # a path against the departure snapshot while the base is in motion.
            tools = transit_tools()
            prompts = messages()
            for _ in range(3):
                response, calls = await ask(prompts, tools=tools)
                try:
                    parsed = [(c.tool_name, parse(c, tools)) for c in calls]
                    if len(parsed) != 1:
                        raise ValueError("Send one independent read, wait or stop.")
                    return response, calls
                except (ValueError, ValidationError, AssertionError) as exc:
                    prompts[0].parts[1].content.append("Not dispatched during navigation. " + str(exc)[:200])
            return response, [ToolCallPart("wait_for_event", {})]
        if self.wrist_search:
            self.height.annotate(current["text"])
            if self.job and self.job.authorized:
                segment = await self.live_segment(ask, current, refresh)
                if segment:
                    return segment
        if self.job and self.job.brief["target"]:
            if reason := visible_change(current, self.job.brief["target"]):
                await self.cancel(reason)
                self.notice = dict(error=reason)
        if current["text"].get("held_observe", {}).get("updated_cameras"):
            held = current["text"]["held_observe"].get("name")
            self.reads = {(k, a) for k, a in self.reads if json.loads(a).get("name") != held}
        if self.job and not (self.job.task or self.job.ready or self.job.detail):
            self.start(ask, current)
        if self.job and self.job.task and self.job.task.done():
            await self.collect()
        system, prompt = (messages() if callable(messages) else messages)[0].parts
        content = list(prompt.content)
        if number == 1 and getattr(self, "startup_partial", None):
            content.append("Startup scan incomplete: " + dump(self.startup_partial))
        if self.notice:
            content.append("Last investigation " + dump(self.notice))
            self.notice = None
        state = current["text"]
        track = state.get("grasp_tracking", {})
        if self.ahead and (draft := self.ahead.take(state)):
            content.append(draft)
        carrying = track.get("status") in CARRYING
        if self.grasp_candidate:
            target = self.grasp_candidate["name"]
            if carrying or visible_change(current, target):
                self.grasp_candidate = None
            elif "waypoints" in self.grasp_candidate:
                content.append("GraspGen-X approach reference (recheck before use) " + dump(compact(
                    {k: v for k, v in self.grasp_candidate.items() if k != "proposed_actions"})))
        for _ in range(3):
            tools = self.external.copy()
            if number == 1 and getattr(self, "startup_single_view", False):
                tools.pop("scan_360", None)
            if carrying:
                tools.pop("graspgenx_pick", None)
            if self.job:
                job = self.job
                status = dict(job=job.origin, goal=job.brief["goal"], target=job.brief["target"])
                tools["cancel_plan"] = tool("Stop this task for a major change or override. Explain why.", reason=TEXT)
                if self.wrist_search:
                    ident = dict(type="integer", enum=[job.origin])
                    if job.detail:
                        tools["resume_wrist_path"] = tool("Recheck after new observations. No motion.", job=ident)
                    else:
                        tools["execute_wrist_path"] = tool("Wait for the selected route, remeasure and execute once.",
                                                          job=ident)
                elif not job.needs_measurement():
                    tools["yield_plan"] = tool("Resume after measuring or use sufficient prior evidence once. "
                                               "Wait if needed, recheck and execute the selected path once. Call alone.")
                if job.detail:
                    status["suggested_observation"] = job.detail
                    status["new_measurements"] = len(job.evidence) - job.evidence_start
                    status["state"] = ("Still blocked. Measure a different surface/view now, override or cancel_plan."
                                       if job.needs_measurement() else "Measure missing detail or resume if sufficient.")
                else:
                    status["state"] = "ready" if job.ready else "planning"
                extra = ["Active wrist task " + dump(status)]
            else:
                if self.wrist_search:
                    tools.update(plan_wrist_path=self.consult, control_wrist=self.control)
                else:
                    tools["consult_blender"] = CONSULT
                extra = []
            response, calls = await ask(request(system.content, [*content, *extra]), tools=tools)
            if not calls and getattr(self, "screen_operator", False):
                # A new measurement frame was requested without dispatching motion.
                return response, []
            try:
                parsed = [(c.tool_name, dict(parse(c, tools))) for c in calls]
                if any(n in ("cancel_plan", "yield_plan", "execute_wrist_path", "resume_wrist_path")
                       for n, _ in parsed):
                    if len(parsed) != 1:
                        raise ValueError("Cancel or yield alone.")
                    if parsed[0][0] == "cancel_plan":
                        await self.cancel(parsed[0][1]["reason"])
                        return response, []
                    if self.job.detail:
                        self.job.previous_request = self.job.detail
                        self.job.detail = None
                        self.start(ask, current)
                        if parsed[0][0] == "resume_wrist_path":
                            return response, []
                    self.log(yield_plan=self.job.origin)
                    ready = await self.receive(current, refresh)
                    if self.job and self.job.detail:
                        self.review = dict(job=self.job.origin, waiting_for=self.job.detail["missing"])
                    return ready or (response, [])
                delegate = ("consult_blender", "plan_wrist_path", "control_wrist")
                consults = [a for n, a in parsed if n in delegate]
                work = [(n, a) for n, a in parsed if n not in delegate]
                live = any(n == "control_wrist" for n, _ in parsed)
                if live and len(parsed) != 1:
                    raise ValueError("Use control_wrist alone.")
                motions = [n for n, _ in work if n not in OBSERVATION_TOOLS and n != "look_at"]
                if len(consults) > 1 or (motions and consults):
                    raise ValueError("One wrist task at a time. Combine delegation with independent observations only.")
                if motions and (len(motions) != 1 or work[-1][0] != motions[0]):
                    raise ValueError("Send one motion or grasp request last.")
                for name, args in work:
                    if name == "navigate_to" and carrying:
                        args["carrying"] = True
                    if name == "scan_360" and carrying:
                        raise ValueError("A load may be present. Use navigate_to with carrying=true.")
                    if carrying and name in ("sam3", "delete_object", "repair_object", "refresh_map") and (
                            args.get("name") == track.get("name") and args.get("name")):
                        raise ValueError("Keep the carried surface intact until release.")
                    if name == "move_gripper":
                        if len(work) != 1:
                            raise ValueError("Send a single ordered move_gripper path.")
                        self.validate_motion(current, args)
                    if name in READS and (name, dump(args)) in self.reads:
                        raise ValueError("Measurement already available. Change view, measure another point or use it directly.")
                if consults:
                    if self.ahead:
                        self.ahead.discard()
                    brief = consults[0]
                    target = brief["target"]
                    if brief.get("view_only") and not target:
                        raise ValueError("Select a mapped target for a non-contact inspection.")
                    if target:
                        if any(n in ("sam3", "repair_object", "delete_object", "refresh_map")
                               and a.get("name") == target for n, a in work):
                            raise ValueError("Finish the target update before assigning this wrist task.")
                        snapshot = await asyncio.to_thread(read_snapshot, self.map_file)
                        points = points_for(snapshot, target)
                        if not len(points):
                            raise ValueError("Map the target with sam3 before delegation.")
                        if not brief["evidence"].strip():
                            raise ValueError("Describe the measured surfaces and clearance for this task.")
                        if reason := visible_change(current, target):
                            raise ValueError(reason + ". Update the target before delegation.")
                    reference = self.grasp_candidate
                    self.job = Job(brief, number, target_points=points if target else None,
                                   reference=reference if reference and reference["name"] == target else None)
                    if live:
                        self.job.authorized = True
                        self.log(approved=brief, origin=number)
                        return await self.live_segment(ask, current, refresh) or (response, [])
                    self.start(ask, current)
                    if self.ahead:
                        self.ahead.start(ask, content[0], number, brief, state)
                    await asyncio.sleep(0)
                    if not work:
                        # Give the owner one opportunity to prepare in parallel. Never ask it to poll.
                        if self.wrist_search:
                            content.append(f"Wrist job {number} accepted. Prepare independently or approve it.")
                        else:
                            content.append("Delegation accepted. Prepare independent work or yield_plan.")
                        continue
                if motions and self.job:
                    await self.cancel("Outer override: " + motions[0])
                if self.ahead and motions:
                    self.ahead.discard()
                if self.ahead and work and work[-1][0] == "graspgenx_pick" and "lift_m" in work[-1][1]:
                    pick = work[-1][1]
                    self.ahead.start(ask, content[0], number,
                                     dict(target=pick["name"], goal=f"Pick up and lift {pick['lift_m']} m"), state)
                if work:
                    return response, [ToolCallPart(n, args) for n, args in work]
            except (ValueError, ValidationError, OSError, AssertionError) as exc:
                self.log(rejected=str(exc)[:300])
                content.append("Nothing dispatched. " + str(exc)[:300])
        if self.job and self.job.needs_measurement():
            self.notice = dict(error="No usable measurement. Investigation stopped. Try a different view or approach.")
            await self.cancel(self.notice["error"])
        return response, []
