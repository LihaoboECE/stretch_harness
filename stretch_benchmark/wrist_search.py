"""C12 wrist investigation. The operator retains all robot dispatch authority."""
import asyncio
from subprocess import TimeoutExpired
from time import monotonic

import numpy as np
from jsonschema import ValidationError

from stretch3_harness.compact_context import compact, robot_state
from stretch3_harness.scene_compare import revision
from .dual_agent import (BlenderPlanner, TEXT, XYZ, tool, parse, dump, image, request,
                         major_change, points_for)
from .blender_workspace import (SearchWorkspace, SnapshotRobot, motion_key, read_snapshot,
                                search_summary as preview_summary)
from .pickup import grasp_candidates, grasp_references
from .placement import PlacementHeight, support_hint
from .path_search import PATH_LIMIT, SEARCH, expand
from .wrist_view import check_view


INNER = """Use Blender as a virtual lab for the requested Stretch 3 wrist motion.
Task constraints and human updates are authoritative. The operator's goal limits
what you may execute. Treat approach and inferred extra conditions as hypotheses.
Preserve explicit bounds, prohibitions and stop instructions. Do not infer a maximum
from a minimum or require advance proof of an outcome. If the brief precludes
execution, you can still test alternatives virtually and report what needs changing.
Plan spatial motion only. For intended contact, use a distinct contact waypoint
before withdrawal. The controller settles each waypoint. Leave timing and outcome
checks to the operator and runtime. Never require a timer or duplicate waiting poses.
preview_move and inspect never move the robot. propose submits a route only.
Only run_segment executes an approved segment. Use map metres and XYZ Euler radians at link_grasp_center,
arm toward base right. Blue hand is measured, red is a trial, mint pads, gold target,
pink measured focus. Object points stay at their observed positions. For placement with
unchanged grip and orientation, set release z to destination surface z + placement_reference.offset_m.
This is a height estimate, not evidence of a grasp. Verify with live views.
For placement maximize the whole object's clearance from edges, gaps and other items.
Within the approved area prefer a reachable interior spot with room to open and withdraw.
support_margin estimates observed surface extent from a point, before subtracting object
radius. Check live images. Never shift an explicitly required location without approval.
Every rendered path passed waypoint IK. Use IK failures to diagnose reach.
base_shift_from_start_m gives the signed base travel at each waypoint from the
start along base +X, not map X. Check space for this motion. IK does not guarantee
swept clearance or contact. Pad gaps are unsigned samples. Missing points do not imply clearance.
Compare nearest_map_xyz_m with target and support bounds. Scene points can include the target.

Test plausible and contrasting paths, even if some may fail. Use the measured cloud,
prior trials and optional grasp_candidates. Change the approach direction, orientation,
contact surface, opening or intermediate waypoints when geometry calls for it.
Return a useful segment or the whole brief. In live control use progress when a new
wrist view can change the next action. Use complete for the final segment.
Leave grasp verdicts to the operator. max_lift_reach_m gives FK examples at
fixed base with arm endpoints for each map RPY. Leave joint margin. When folded,
extend while turning if turning in place would require negative extension.
Vary the first failing waypoint, not just the end. Choose search axes yourself:
[{"waypoints":[1,2],"field":"x","mode":"offset","values":[-0.01,0,0.01]},
 {"waypoints":[2],"field":"pitch","values":[0.7,1.0]}].
Omit search for exact paths. Compare alternatives in one batch. All feasible paths are rendered
up to four. For larger batches the four renders show contrasting hand trajectories,
orientations and openings. IDs follow input order, not quality. Use inspect(candidate=...)
to render any other feasible ID or change view. Reframing cannot reveal missing surfaces.

Compare motion with allowed contacts. focus_m is a measured point, independent of
the target cloud. Each gap_by_segment_m array gives sampled pad distance
minima through successive waypoints, including both endpoints. Compare these
with endpoint gaps. Zero distance alone cannot establish force or actual contact.
nearest_map_to_target_m locates the nearest
scene sample relative to the target. A zero gap may be intended contact.
possible_self_inside_start_pads_m lists isolated depth points inside the measured
fingers, excluded from scene gaps. Check other obstacles. For pinches compare
observed_patches within 5 mm at the last closure, shared samples and relative
locations. pad_closures shows finger retraction ignoring forces.
Choose a supported rendered ID. Put the next visual check in verify.
Request data only for a specific missing target surface essential to this motion
or after exhausting routes if a new measurement would unblock one. Never request
routine confirmation, force, retention, or information already in the map.
For missing_shape give missing_xyz_m on the expected object surface with no
nearby samples. A lack of certainty about contact alone is insufficient.
Before report_limit, test alternatives if geometry is uncertain. Report a concrete
blocker or scope conflict and a useful alternative. Map matching tolerance is not motion error.
Never certify physical success."""


GOAL = dict(TEXT, description="Spatial motion, allowed contacts and stop boundary. Omit timing and scoring checks.")
EVIDENCE = dict(TEXT, description="Observed facts and measurements. Keep suggested methods separate.")
APPROACH = dict(TEXT, description="Optional strategy or assumption the investigator may revise.")
CONSULT = tool("Explore wrist paths and contacts virtually. No motion until approved. "
               "Target is a mapped name or empty for free space. Returns a job ID.",
               goal=GOAL, evidence=EVIDENCE, target={"type": "string"})
CONSULT["schema"]["properties"]["approach"] = APPROACH
CONSULT["schema"]["properties"]["focus_m"] = dict(XYZ, description="Measured map XYZ of mark or contact site in m.")
CONSULT["schema"]["properties"]["view_only"] = dict(type="boolean", description=(
    "Search for a new non-contact D405 wrist viewpoint of the mapped target or focus_m. "
    "Preserves finger opening. No manipulation."))
CONTROL = tool("Delegate spatial wrist motion now when live path refinement is useful. "
               "Authorizes motion within goal. Use alone at the current station.",
               goal=GOAL, evidence=EVIDENCE, target={"type":"string", "description":"Mapped name or empty for free space."})
CONTROL["schema"]["properties"]["approach"] = APPROACH
CONTROL["schema"]["properties"]["focus_m"] = XYZ
INSPECT = tool("Render a tested candidate by ID, or reframe a preview. Map metres, degrees.")
INSPECT["schema"]["properties"].update(
    candidate=TEXT, center=XYZ, span=dict(type="number", minimum=.06, maximum=5),
    azimuth=dict(type="number", minimum=-360, maximum=360),
    elevation=dict(type="number", minimum=-90, maximum=90))
MEASURE = ("look_at", "back_project", "sam3")
BLENDER_BATCH_LIMIT = 8
REFERENCE_WAIT = 3.


def preview_candidates(calls, tools, history, state):
    """Expand the requested experiments, keeping search metadata out of robot commands."""
    actions, parameters = [], []
    for index, call in enumerate(calls, 1):
        try:
            args = dict(parse(call, tools))
            axes = args.pop("search", [])
            paths = expand(args, axes, state, PATH_LIMIT - len(actions))
        except (ValueError, ValidationError, AssertionError, OverflowError) as exc:
            history.append(dict(preview_call=index, rejected=str(exc)[:180]))
            continue
        for path, params in paths:
            parameters.append(params)
            actions.append(dict(tool="move_gripper", arguments=path))
    return actions, parameters


def trial_history(reports):
    """Keep every feasible experiment addressable, even in a large grid."""
    if len(reports) <= 4:
        return reports
    rows, failures = [], {}
    for report in reports:
        if "rejected" in report:
            failures.setdefault(report["rejected"][:64], report)
        elif "preview_id" not in report:
            patches = report.get("observed_patches", {}).get("pads", {})
            row = [report["candidate"], report.get("parameters") or report["action"]["arguments"]["waypoints"],
                   report["min_gap_m"], report.get("min_target_gap_m"), report.get("min_focus_gap_m"),
                   report["travel_m"], [p["samples"] for p in patches.values()]]
            if "wrist_view" in report:
                view = report["wrist_view"]
                row.append([view["in_frame"], view.get("sightline_gap_m")])
            rows.append(row)
    history = list(failures.values())[:2]
    if rows:
        history.append(dict(other_trials="ID, parameters or path, min map/target/focus gaps m, "
                                         "travel m, pad counts, optional [in frame, sightline gap m]", rows=rows))
    history.extend(r for r in reports if "preview_id" in r)
    return history


class WristPlanner(BlenderPlanner):
    """Recover the C12 search while reusing the local operator and navigation runtime."""
    wrist_search = True
    inner_prompt = INNER
    consult = CONSULT
    control = CONTROL

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.height = PlacementHeight(self.map_file)
        self.human_task = ()

    def configure_tools(self):
        move = self.external["move_gripper"]
        props = dict(move["schema"]["properties"], search=SEARCH)
        self.virtual = {
            "grasp_candidates": tool("Find up to four GraspGen-X poses at link_grasp_center on this target. "
                                     "Contact IK only. Use preview_move to test a full path. Call alone."),
            "preview_move": dict(description=(
                "Virtual only. Test waypoint IK and sampled geometry from the same measured start. "
                "Use absolute map poses. Omitted fields inherit from the previous target or start. "
                "Opening changes with the move or alone. Batch up to 8 calls and 64 paths including search."),
                schema=dict(move["schema"], properties=props)),
            "inspect": INSPECT,
            "propose": tool("Submit a rendered route for operator review. No motion.", preview_id=TEXT,
                            reason=TEXT, verify=TEXT, scope=dict(type="string", enum=["progress", "complete"])),
            "need_observation": tool("Once per job. Identify the absent object surface or explain why all "
                                     "tested paths are blocked and which new measurement would unblock one.",
                                     reason=dict(type="string", enum=["missing_shape", "no_viable_path"]),
                                     missing=TEXT, tool=dict(type="string", enum=list(MEASURE)), path_change=TEXT),
            "report_limit": tool("Return a specific geometric or authorization limit and an alternative.",
                                 geometry=TEXT, alternative=TEXT),
        }
        self.virtual["need_observation"]["schema"]["properties"]["name"] = dict(
            TEXT, description="Optional suggested surface name. Omit if unknown.")
        self.virtual["need_observation"]["schema"]["properties"]["preview_id"] = dict(
            TEXT, description="Rendered route to prioritize for rechecking on resume.")
        self.virtual["need_observation"]["schema"]["properties"]["missing_xyz_m"] = dict(
            XYZ, description="Required for missing_shape. Expected unsampled surface location in map metres.")

    def workspace(self, folder, snapshot, state, brief, robot):
        return SearchWorkspace(self.blender, folder, snapshot, state, robot, self.geometry,
                               brief["target"], brief.get("focus_m"), view_only=brief.get("view_only", False))

    async def investigate(self, job, ask, state, folder, serial):
        result = await self._search(job, ask, state, folder, serial)
        if "proposal" in result:
            proposal = result["proposal"]
            self.log(submitted=proposal["preview_id"], scope=proposal["scope"], investigation=serial,
                     planning_s=round(monotonic() - self.started, 3), origin=job.origin)
        elif "need_observation" in result:
            self.log(request=result["need_observation"], investigation=serial)
        return result

    async def generate_grasps(self, state, snapshot, target, serial):
        points = points_for(snapshot, target)
        if not len(points):
            raise ValueError("Grasp search requires a mapped target.")
        self.log(checking="grasp_candidates", target=target, points=len(points), investigation=serial)
        # A timed-out worker can still be finishing IK. Never share its solver.
        robot = await asyncio.to_thread(SnapshotRobot, state, getattr(self.robot.model, "arm_mounts", None))
        result = await asyncio.to_thread(grasp_candidates, robot, points)
        count = 1 + len(result.get("alternatives", [])) if "waypoints_map" in result else 0
        self.log(grasp_status=result["status"], count=count, target=target, investigation=serial)
        return result

    async def _search(self, job, ask, state, folder, serial):
        """Select a rendered path. Only the operator runtime may dispatch it."""
        brief = job.brief
        robot = await asyncio.to_thread(SnapshotRobot, state, getattr(self.robot.model, "arm_mounts", None))
        snapshot = await asyncio.to_thread(read_snapshot, self.map_file)
        target = brief["target"]
        if target and job.target_points is not None:
            if reason := major_change(job.target_points, points_for(snapshot, target)):
                return dict(error=reason)
        if target and job.target_points is None:
            job.target_points = points_for(snapshot, target)
        workspace = await asyncio.to_thread(self.workspace, folder, snapshot, state, brief, robot)
        latest, previews, history, tested = [], {}, [], {}
        partial_ids = set()
        if job.routes:
            reports, rendered = await asyncio.to_thread(workspace.batch, f"j{serial:03d}_00", job.routes)
            history.extend(trial_history(reports))
            tested.update((r["candidate"], a) for a, r in zip(job.routes, reports)
                          if "candidate" in r and "rejected" not in r)
            self.log(rechecked=len(job.routes), previews=list(rendered), investigation=serial)
            for ident, (trial, view) in rendered.items():
                previews[ident] = trial, snapshot
                latest.extend([ident, image(view)])
        if previews:
            info = await asyncio.to_thread(workspace.measured_geometry)
        else:
            info, png = await asyncio.to_thread(workspace.current, f"j{serial:03d}_current")
            latest = [image(png)]
        fields = ("base_pose", "gripper_pose_map", "joint_angles", "measured_open_fraction", "placement_reference")
        context = ["Task constraints and human updates " + dump(self.human_task),
                   "Operator brief " + dump(brief),
                   "Start " + dump(robot_state({k: state[k] for k in fields if k in state})),
                   "Geometry " + dump(compact({k: info[k] for k in (
                       "target_points", "target_bounds_m", "target_p05_p50_p95_m", "max_lift_reach_m",
                       "pads", "pad_midpoint_local_m", "possible_self_inside_start_pads_m", "wrist_view") if k in info}))]
        if brief.get("view_only"):
            context.append("D405 observation only. "
                           "Omit open_fraction. Seek a different view. "
                           "wrist_view reports camera XYZ (right, down, forward) and in_frame. "
                           "View checks require focus in frame, sightline gap >= .012 m, sampled pad "
                           "gaps >= .018 m and absolute base shifts <= .08 m.")
        if state.get("placement_reference") and brief.get("focus_m") is not None:
            hint = support_hint(brief["focus_m"], snapshot["geometry_points"])
            if hint:
                context.append("support_margin at focus_m " + dump(hint))
        if self.last_motion and (job.evidence or not self.last_motion.get("reached", True)):
            context.append("Last measured motion " + dump(compact(self.last_motion)))
        if job.authorized:
            context.extend(["APPROVED wrist control. Current wrist image (only inside cyan is live). "
                            "Select run_segment with progress to observe again, or complete to hand back. "
                            "Stay within the approved goal.", image(job.wrist_image)])
        if job.previous_request:
            context.append("Previous request (not a measurement) " + dump(job.previous_request))
        seen = set()
        allow_grasps = bool(target and not job.references and not brief.get("view_only"))
        if job.references:
            context.append("Prior GraspGen-X references, recheck IK before use " + dump(compact(job.references)))
        if job.limits:
            context.append("Earlier failed trials, not current limits " + dump(job.limits))
        if previews:
            context.append("Previous routes rechecked on this snapshot. Use the new IDs if suitable.")
        for step in range(1, 7):
            tools = self.virtual.copy()
            if not allow_grasps or step >= 5:
                tools.pop("grasp_candidates")
            if not previews:
                tools.pop("propose")
            reasons = []
            if target:
                reasons.append("missing_shape")
            if len(seen) >= 2 and not previews:
                reasons.append("no_viable_path")
            if job.requested or not reasons:
                tools.pop("need_observation")
            else:
                spec = tools["need_observation"]
                schema = spec["schema"]
                props = dict(schema["properties"], reason=dict(type="string", enum=reasons))
                required = schema["required"] + (["missing_xyz_m"] if reasons == ["missing_shape"] else [])
                tools["need_observation"] = dict(spec, schema=dict(schema, properties=props, required=required))
            finish = step == 6
            if finish:
                tools = {k: v for k, v in tools.items() if k in ("propose", "need_observation", "report_limit")}
            if job.authorized and "propose" in tools:
                tools["run_segment"] = dict(tools.pop("propose"), description=(
                    "Execute a rendered ID now after camera, map and IK checks. progress returns a fresh "
                    "wrist view and remeasures the target. complete returns control to the operator."))
            if job.authorized and not job.refreshed and not finish:
                tools["refresh_wrist"] = tool("Recapture live wrist RGB-D and update the approved target "
                                              "in Blender without moving. Discards old previews. Once per segment.",
                                              reason=TEXT)
            content = [*context, *latest]
            if history:
                content.append("Trials " + dump(compact(history[-8:])))
            if job.evidence:
                content.append("Recent measured results " + dump(compact(job.evidence[-5:])))
            content.append("Final decision now." if finish else
                           f"Decision {step}/6. Select when supported or test a useful alternative.")
            self.log(planning=step, investigation=serial)
            _, calls = await ask(request(INNER, content), model=self.inner, tools=tools)
            key = f"j{serial:03d}_{step:02d}"
            try:
                if not calls:
                    raise ValueError("Choose a wrist tool.")
                if calls[0].tool_name == "grasp_candidates":
                    if len(calls) != 1:
                        raise ValueError("Call grasp_candidates alone.")
                    parse(calls[0], tools)
                    allow_grasps = False
                    fresh = await asyncio.to_thread(read_snapshot, self.map_file)
                    if reason := major_change(points_for(snapshot, target), points_for(fresh, target)):
                        return dict(error=reason)
                    try:
                        report = await asyncio.wait_for(self.generate_grasps(state, fresh, target, serial),
                                                        REFERENCE_WAIT)
                        hints = grasp_references(report)
                    except (asyncio.TimeoutError, ValueError, RuntimeError, OSError, TimeoutExpired) as exc:
                        hints = dict(error=str(exc)[:180] or "Reference wait expired", next="Preview from the cloud now.")
                        self.log(grasp_status="unavailable", error=hints["error"], investigation=serial)
                    latest_map = await asyncio.to_thread(read_snapshot, self.map_file)
                    if reason := major_change(points_for(fresh, target), points_for(latest_map, target)):
                        return dict(error=reason)
                    if isinstance(hints, list):
                        job.references = hints
                    context.append("GraspGen-X contact references (untested paths) " + dump(compact(hints)))
                    continue
                if calls[0].tool_name in ("inspect", "preview_move"):
                    self.log(checking=calls[0].tool_name, count=len(calls), investigation=serial)
                    refreshed = await asyncio.to_thread(read_snapshot, self.map_file)
                    if target and (reason := major_change(points_for(snapshot, target), points_for(refreshed, target))):
                        return dict(error=reason)
                    snapshot = refreshed
                    workspace = await asyncio.to_thread(self.workspace, folder, snapshot, state, brief, robot)
                if all(c.tool_name == "preview_move" for c in calls):
                    if len(calls) > BLENDER_BATCH_LIMIT:
                        raise ValueError("Use up to eight preview_move calls. Use search for more paths.")
                    candidates, parameters = preview_candidates(calls, tools, history, state)
                    if not candidates:
                        continue
                    signature = (frozenset(map(motion_key, candidates)), revision(snapshot["semantic_points"]),
                                 revision(snapshot["geometry_points"]))
                    if signature in seen:
                        history.append(dict(error="Already checked. Select a rendered ID or change the route."))
                        continue
                    seen.add(signature)
                    reports, rendered = await asyncio.to_thread(workspace.batch, key, candidates, parameters=parameters)
                    tested.update((r["candidate"], a) for a, r in zip(candidates, reports)
                                  if "candidate" in r and "rejected" not in r)
                    if any(parameters):
                        self.log(checking="path_search", investigation=serial, checked=len(reports),
                                 feasible=sum("rejected" not in r for r in reports))
                    history.extend(trial_history(reports))
                    if not rendered:
                        partial = [dict(action, arguments=dict(action["arguments"],
                                   waypoints=action["arguments"]["waypoints"][:r["failed_waypoint"]-1]))
                                   for action, r in zip(candidates, reports) if r.get("failed_waypoint", 0) > 1]
                        if partial:
                            partial = list({motion_key(a): a for a in partial}.values())
                            partial = partial[:BLENDER_BATCH_LIMIT]
                            reports, rendered = await asyncio.to_thread(workspace.batch, key + "_partial", partial)
                            partial_ids.update(rendered)
                            partial_ids.update(r["candidate"] for r in reports if "rejected" not in r)
                            history.extend(trial_history(reports))
                            tested.update((r["candidate"], a) for a, r in zip(partial, reports)
                                          if "candidate" in r and "rejected" not in r)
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
                if call.tool_name == "refresh_wrist":
                    return dict(refresh_wrist=args["reason"])
                if call.tool_name == "inspect":
                    ident = args.pop("candidate", next(reversed(previews), None))
                    if ident is not None and ident not in tested and ident not in previews:
                        raise ValueError("Use a feasible candidate ID from this investigation.")
                    action = previews[ident][0]["action"] if ident in previews else tested.get(ident)
                    result, png = await asyncio.to_thread(workspace.preview, key, action, args)
                    if action:
                        previews[key] = result, snapshot
                        if ident in partial_ids:
                            partial_ids.add(key)
                        history.append(dict(preview_id=key, source=ident, **preview_summary(result)))
                    latest = ["Reframed " + str(ident or "measured") + " as " + key, image(png)]
                elif call.tool_name in ("propose", "run_segment"):
                    ident = args["preview_id"]
                    if ident not in previews:
                        raise ValueError("Select a rendered ID from this investigation.")
                    trial, source = previews[ident]
                    if brief.get("view_only"):
                        check_view(trial)
                    if ident in partial_ids and args["scope"] == "complete":
                        raise ValueError("Truncated path. Fix the failed waypoint or submit progress.")
                    return dict(proposal=args, trial=trial, source=source, start=state)
                else:
                    if call.tool_name == "need_observation":
                        if args["reason"] == "missing_shape":
                            if args.get("name", target) != target or "missing_xyz_m" not in args:
                                raise ValueError("Identify the missing surface on the delegated object itself.")
                            fresh = await asyncio.to_thread(read_snapshot, self.map_file)
                            cloud = points_for(fresh, target)
                            if reason := major_change(job.target_points, cloud):
                                return dict(error=reason)
                            gap = np.linalg.norm(cloud - args["missing_xyz_m"], axis=1).min()
                            if gap <= max(.008, 1.5 * (info.get("voxel_m") or 0.)):
                                raise ValueError(f"Target sampled within {gap:.4f} m there. Use the map.")
                            bounds = np.percentile(cloud, [5, 95], axis=0)
                            if gap > max(.05, np.linalg.norm(bounds[1] - bounds[0])):
                                raise ValueError("Missing point is too far from the target. Check map XYZ.")
                            args = dict(args, nearest_sample_m=round(float(gap), 5))
                        # Save actions, never render IDs, images or cached feasibility.
                        preferred = args.get("preview_id")
                        if preferred and preferred not in previews:
                            raise ValueError("Choose a rendered preview_id or omit it.")
                        routes = {}
                        if preferred:
                            action = previews[preferred][0]["action"]
                            routes[motion_key(action)] = action
                        for trial, _ in reversed(previews.values()):
                            action = trial["action"]
                            routes.setdefault(motion_key(action), action)
                        job.routes = list(routes.values())[:4]
                        job.limits = (job.limits + [r for r in history if "rejected" in r])[-3:]
                        job.requested = True
                    return {call.tool_name: args}
            except (ValueError, ValidationError, AssertionError) as exc:
                self.log(invalid_trial=str(exc)[:280], investigation=serial)
                history.append(dict(error=str(exc)[:280]))
        return dict(error="No path selected in six decisions.")

    async def live_segment(self, ask, current, refresh):
        """Only run a selected segment while the operator's authorization is active."""
        job = self.job
        try:
            if not job.authorized or job.segments >= 4:
                raise ValueError("Return to the operator for a new brief.")
            while True:
                await self.measure(current, refresh, job)
                job.wrist_image = current["images"].get("wrist_rgb")
                if not job.wrist_image:
                    raise ValueError("Live wrist image unavailable.")
                job.evidence.append(dict(camera_update=current["remeasurement"]))
                self.start(ask, current)
                result = await job.task
                if "refresh_wrist" not in result:
                    break
                job.task = None
                job.refreshed = True
                job.routes.clear()
                job.references.clear()
                self.log(refresh_wrist=result["refresh_wrist"])
            await self.collect()
            if job.detail:
                job.authorized = False
                job.wrist_image = None
            if job.ready:
                return await self.receive(current, refresh)
        except Exception as exc:
            self.notice = dict(error=str(exc)[:320] or type(exc).__name__)
            await self.cancel(self.notice["error"])

    async def measure(self, current, refresh, job, *, dispatch=False):
        if not refresh:
            raise ValueError("Fresh camera measurement required before wrist motion.")
        target = job.brief["target"]
        await refresh(target)
        self.height.annotate(current["text"])
        report = current["remeasurement"]
        if dispatch:
            self.log(remeasurement=report)
        else:
            self.log(wrist_update=report, segment=job.segments + 1)
        if report["target"] != target or (target and not report.get("verified") and not job.brief.get("view_only")):
            raise ValueError("Live cameras cannot verify the approved target.")

    def record_round(self, entry):
        for call in entry["calls"]:
            if call["status"] == "executed" and call["tool"] in ("move_gripper", "back_project"):
                self.height.update(call.get("outcome", {}))
        super().record_round(entry)
        if self.job and self.job.dispatched:
            # A skipped command has no measured endpoint from which to continue.
            self.log(cancelled="Wrist motion was not executed", origin=self.job.origin)
            self.job = None
