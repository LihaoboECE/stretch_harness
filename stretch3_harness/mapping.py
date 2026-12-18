"""GPU geometry and named semantic point clouds."""

import json
from copy import copy
from pathlib import Path
from time import sleep

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion, label, median_filter
from scipy.spatial import cKDTree

from stretch.mapping.voxel.voxel_dynamem import SparseVoxelMap
from stretch.mapping.voxel.voxel_map_dynamem import SparseVoxelMapNavigationSpace
from stretch.utils.image import Camera, camera_xyz_to_global_xyz
from text_dynamem.labels import TextPointCloud, merge_masks
from text_dynamem.naming import assign_instances, mask_box

from .rendering import birdseye, camera_panorama, navigation_birdseye, png, segmentation_overlay, waypoint_labels
from .surface_observation import surface_continuity, wrist_view_novelty_deg


class WorldMap:
    carry = None
    unverified = frozenset()

    def __init__(self, checkpoint_dir, output_dir, device="cuda", threshold=0.5, start_padding_cells=0):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device_type = torch.device(device).type
        model = build_sam3_image_model(
            checkpoint_path=str(Path(checkpoint_dir) / "sam3.pt"),
            load_from_HF=False,
            device=device,
            enable_inst_interactivity=True,
        )
        self.processor = Sam3Processor(
            model, device=device, confidence_threshold=threshold
        )
        self.geometry = SparseVoxelMap(
            encoder=None,
            device="cpu",
            resolution=0.04,
            grid_resolution=0.05,
            min_depth=0.1,
            max_depth=2.5,
            obs_min_height=0.1,
            obs_max_height=1.8,
            obs_min_density=10,
            pad_obstacles=1,
            add_local_radius_points=False,
            local_radius=0.35,
            use_median_filter=True,
            median_filter_size=5,
        )
        self.semantic = TextPointCloud(voxel_size=0.04)
        self.wrist_origins = {}
        self.object_prompts = {}
        # DynaMem rasterizes obstacles at grid_resolution, independently of the 3D voxel size.
        self.geometry.grid.resolution = self.geometry.grid_resolution
        self.space = SparseVoxelMapNavigationSpace(
            self.geometry,
            step_size=self.geometry.grid_resolution / 2,
            rotation_step_size=0.15,
            use_orientation=True,
        )
        self.geometry_count = 0
        self.semantic_count = 0
        self.start_padding_cells = start_padding_cells

    def update_geometry(self, obs):
        """Fuse a complete RGB-D observation, without semantic inference."""
        depth = torch.as_tensor(obs.depth, dtype=torch.float32)
        intrinsics = torch.as_tensor(obs.camera_K, dtype=torch.float32)
        pose = torch.as_tensor(obs.camera_pose, dtype=torch.float32)
        self.geometry.voxel_pcd.clear_points(depth, intrinsics, pose)
        exclude = getattr(obs, "geometry_exclude", None)
        if exclude is not None:
            depth = depth.masked_fill(torch.as_tensor(exclude, dtype=torch.bool), 0)
        self.geometry.add(
            camera_pose=pose,
            camera_K=intrinsics,
            depth=depth,
            rgb=torch.as_tensor(obs.rgb, dtype=torch.float32),
            base_pose=torch.as_tensor(np.r_[obs.gps, obs.compass], dtype=torch.float32),
        )
        # Keep the fused point cloud only.
        self.geometry.observations.clear()
        self.geometry_count += 1

    def camera_objects(self, depth, intrinsics, pose, panorama=None, *, depth_report=None):
        """Report depth-supported names and fully exposed former locations in this view."""
        cloud = self.semantic
        indices, pixels, z = cloud._project(depth.shape, intrinsics, pose, self.geometry.max_depth)
        observed = depth[pixels[:, 1], pixels[:, 0]]
        valid = np.isfinite(observed) & (observed > 0.01)
        labels = cloud.labels[indices]
        if depth_report is not None and len(z):
            # Only the nearest mapped sample on each camera ray can be visible.
            order = np.argsort(z)
            ray = pixels[:, 1] * depth.shape[1] + pixels[:, 0]
            front = order[np.unique(ray[order], return_index=True)[1]]
            usable = valid & (observed >= self.geometry.min_depth) & (observed < self.geometry.max_depth)
            for name in np.unique(labels):
                projected = front[labels[front] == name]
                ids = projected[usable[projected]]
                report = dict(projected_pixels=len(projected), valid_pixels=len(ids))
                if len(ids):
                    residuals = observed[ids] - z[ids]
                    report["live_minus_map_m_p10_50_90"] = np.percentile(residuals, [10, 50, 90]).round(4).tolist()
                depth_report[str(name)] = report
        visible = [
            {"name": key, "center": cloud.centers[key].tolist()}
            for key in np.unique(labels[valid & (np.abs(observed - z) <= 0.1)])
        ]
        behind = valid & (observed < self.geometry.max_depth) & (observed > z + 0.1)
        missing = []
        height, width = depth.shape
        for key in np.unique(labels[behind]):
            selected = (labels == key) & behind
            if selected.sum() == np.count_nonzero(cloud.labels == key):
                xy = pixels[selected]
                if panorama is None:
                    box = (np.r_[xy.min(axis=0), xy.max(axis=0) + 1] / [width, height, width, height]).tolist()
                else:
                    xy = panorama.displayed_pixels(xy)
                    if not len(xy):
                        continue
                    box = panorama.pixel_box(xy)
                missing.append({"name": key, "center": cloud.centers[key].tolist(), "bbox": box})
        for obj in visible + missing:
            if source := self.center_source(obj["name"]):
                obj["center_source"] = source
        return visible, missing

    @staticmethod
    def _camera_view(obs, camera):
        if camera == "head":
            return obs.rgb, obs.depth, obs.camera_K, obs.camera_pose
        if camera == "wrist":
            return obs.ee_rgb, obs.ee_depth, obs.ee_camera_K, obs.ee_camera_pose
        raise ValueError("camera must be head or wrist")

    @staticmethod
    def _visual_candidate(processor, state, shape, points, box):
        h, w = shape
        xy = labels = None
        if points is not None:
            if not points or not all(p["label"] in (0, 1) for p in points):
                raise ValueError("points must contain foreground (1) or background (0) clicks")
            xy = np.array([[p["x"], p["y"]] for p in points], dtype=np.float32)
            if not ((xy >= 0) & (xy <= 1)).all():
                raise ValueError("Point coordinates must be normalized to [0,1]")
            xy = np.minimum(xy * [w, h], [w-1, h-1]).astype(np.float32)
            labels = np.array([p["label"] for p in points], dtype=np.int32)
            if box is None and not labels.any():
                raise ValueError("Mark at least one foreground point or provide a box")
        pixel_box = None
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Expected normalized bbox [xmin,ymin,xmax,ymax]")
            pixel_box = np.array(box, dtype=np.float32) * [w, h, w, h]
        masks, scores, _ = processor.model.predict_inst(
            state, point_coords=xy, point_labels=labels, box=pixel_box,
            multimask_output=True)
        for i in np.argsort(-scores):
            mask = masks[i].astype(bool)
            if scores[i] <= processor.confidence_threshold or not mask.any():
                continue
            if xy is not None and not np.array_equal(mask[xy[:, 1].astype(int), xy[:, 0].astype(int)], labels):
                continue
            return [(mask, float(scores[i]))]
        return []

    def _sam_candidates(self, rgb, prompt, threshold=None, *, points=None, box=None):
        processor = self.processor
        if threshold is not None:
            if isinstance(threshold, bool) or not 0 <= threshold <= 1:
                raise ValueError("threshold must be a confidence score between 0 and 1")
            # Share the model weights, but keep this call's filtering local.
            processor = copy(processor)
            processor.confidence_threshold = threshold
        with (
            torch.inference_mode(),
            torch.autocast(self.device_type, dtype=torch.bfloat16),
        ):
            state = processor.set_image(Image.fromarray(rgb))
            if points is not None or box is not None:
                return self._visual_candidate(processor, state, rgb.shape[:2], points, box)
            result = processor.set_text_prompt(prompt=prompt, state=state)
            masks = result["masks"][:, 0].cpu().numpy().astype(bool)
            scores = result["scores"].cpu().tolist()
        return [(mask, score) for mask, score in zip(masks, scores) if mask.any()]

    def _surface_xyz(self, depth, intrinsics, pose):
        height, width = depth.shape
        xyz = camera_xyz_to_global_xyz(
            Camera.from_K(intrinsics, width=width, height=height).depth_to_xyz(depth, np.float32),
            pose,
        )
        valid = np.isfinite(depth) & (depth > self.geometry.min_depth)
        valid &= (depth < self.geometry.max_depth) & (
            np.abs(depth - median_filter(depth, size=5)) < 0.01
        )
        return xyz, valid

    def segment(self, obs, name, prompt=None, bbox=None, camera="wrist", voxel_size_m=None, threshold=None, *, points=None, panorama=None):
        """Fuse the named surfaces segmented in the requested camera frame."""
        name = name.strip()
        if not name or "->" in name:
            raise ValueError("Use a nonempty object name; existing names are preserved")
        if voxel_size_m is not None and (not np.isfinite(voxel_size_m) or voxel_size_m <= 0):
            raise ValueError("voxel_size_m must be a positive, finite length in metres")
        rgb, depth, intrinsics, pose = self._camera_view(obs, camera)
        if panorama is None:
            panorama = self.camera_panoramas({camera: obs})[camera]
        known = []
        for obj in self.semantic.visible_objects(depth, intrinsics, pose, self.geometry.max_depth):
            pixels = panorama.displayed_pixels(obj["pixels"])
            if len(pixels):
                known.append(dict(obj, pixels=pixels, bbox=panorama.pixel_box(pixels)))
        if not (prompt or points or bbox):
            raise ValueError("Provide a text prompt, foreground points, or a bbox")
        # Existing text + bbox calls select a text detection. Without text, the
        # box itself prompts the instance decoder. Clicks always use that decoder.
        visual = points is not None or not prompt
        prompt = prompt or self.object_prompts.get(name, name)
        if visual:
            candidates = self._sam_candidates(panorama.rgb, prompt, threshold, points=points, box=bbox)
        else:
            candidates = self._sam_candidates(panorama.rgb, prompt, threshold)
        candidate_count = len(candidates)
        xyz, valid = self._surface_xyz(depth, intrinsics, pose)
        valid &= panorama.reliable
        context_masks = []
        if bbox is None:
            # Keep context-only detections on the overlay without assigning them map names.
            measured = []
            for mask, score in candidates:
                if (mask.ravel()[panorama.native_index] & valid).any():
                    measured.append((mask, score))
                else:
                    context_masks.append(mask)
            candidates = measured
        boxes = (
            [bbox] if bbox is not None else [mask_box(mask) for mask, _ in candidates]
        )
        descriptions = [{"name": name, "prompt": prompt, "bbox": box} for box in boxes]
        frame = assign_instances(
            panorama.rgb.shape[:2],
            descriptions,
            {prompt: candidates},
            known,
            self.semantic.used_names,
        )
        display_labels = frame.labels
        frame.labels = display_labels.ravel()[panorama.native_index]
        frame.labels[~valid] = None
        frame.scores = frame.scores.ravel()[panorama.native_index]
        frame.names = [key for key in frame.names if np.any(valid & (frame.labels == key))]
        # A close-up mask may cover only a fraction of the mapped object's
        # projection. Match its measured surface back to the same map voxels.
        new_names = [key for key in frame.names if key not in self.semantic.centers]
        if new_names and len(self.semantic.points):
            tree = cKDTree(self.semantic.points)
            claimed = set(frame.names) & self.semantic.centers.keys()
            for key in new_names:
                points = xyz[valid & (frame.labels == key)]
                distance, index = tree.query(points)
                matched_labels, ids = np.unique(self.semantic.labels[index], return_inverse=True)
                # Keep the existing association tolerance for noisy RGB-D. A coarse
                # map may have only one representative across a larger surface.
                radii = [max(self.semantic.voxel_size, self.semantic.voxel_size_for(label))
                         for label in matched_labels]
                near = distance <= np.asarray(radii)[ids]
                labels, counts = np.unique(self.semantic.labels[index[near]], return_counts=True)
                for old_name in labels[counts > len(points) / 2]:
                    if old_name not in claimed:
                        frame.labels[frame.labels == key] = old_name
                        display_labels[display_labels == key] = old_name
                        frame.names[frame.names.index(key)] = old_name
                        claimed.add(old_name)

        # Only measured instances may refresh the map. Names assigned by the
        # matcher are provisional until the entire request passes this check.
        existing = next((key for key in self.semantic.centers if key.casefold() == name.casefold()), None)
        if existing is not None:
            # A dropped item may be far from its old projection. Rebind only an
            # explicitly selected, unclaimed instance, never a generic text match.
            if (existing in self.unverified and (visual or bbox is not None)
                    and len(frame.names) == 1 and frame.names[0] not in self.semantic.centers):
                key = frame.names[0]
                frame.labels[frame.labels == key] = existing
                display_labels[display_labels == key] = existing
                frame.names[0] = existing
            conflicts = []
            center = self.semantic.centers[existing]
            for key in frame.names:
                if key == existing:
                    continue
                mask = frame.labels == key
                measured = xyz[valid & mask].mean(axis=0)
                candidate = {"bbox": mask_box(display_labels == key), "observed_center": measured.tolist(),
                             "distance_m": float(np.linalg.norm(measured - center))}
                if key in self.semantic.centers:
                    candidate["matched_name"] = key
                conflicts.append(candidate)
            if conflicts:
                return {
                    "status": "name_conflict", "updated": False, "name": existing,
                    "camera": camera, "frame": "map", "mapped_center": center.tolist(),
                    "matched_in_frame": existing in frame.names, "candidates": conflicts,
                }

        for mask in context_masks:
            display_labels[mask & np.equal(display_labels, None)] = prompt
        if not frame.names:
            return {"objects": [], "updated": False, "camera": camera, "candidate_count": candidate_count,
                    "image": segmentation_overlay(panorama.rgb, display_labels)}

        if self.carry and self.carry.name in frame.names:
            raise ValueError("Tracked grasp surface is protected. Inspect live RGB-D until release.")
        replaced = self._refreshed_indices(depth, intrinsics, pose, frame.labels, frame.names, valid)
        valid &= np.not_equal(frame.labels, None)
        sizes = dict.fromkeys(frame.names, voxel_size_m) if voxel_size_m is not None else {}
        self._fuse_surfaces([replaced], [(xyz[valid], rgb[valid], frame.labels[valid], frame.scores[valid])], sizes)
        for key in frame.names:
            self.object_prompts[key] = prompt
            if camera == "wrist":
                self.wrist_origins.setdefault(key, []).append(np.asarray(pose[:3, 3]).copy())
        objects = [
            {"name": key, "center": self.semantic.centers[key].tolist(),
             "voxel_size_m": self.semantic.voxel_size_for(key),
             "point_count": int(np.count_nonzero(self.semantic.labels == key)),
             "wrist_view_novelty_deg": wrist_view_novelty_deg(
                 self.semantic.centers[key], self.wrist_origins.get(key, []))}
            for key in frame.names
        ]
        return {"objects": objects, "camera": camera, "image": segmentation_overlay(panorama.rgb, display_labels)}

    def _refreshed_indices(self, depth, intrinsics, pose, labels, names, valid):
        indices, pixels, z = self.semantic._project(
            depth.shape, intrinsics, pose, self.geometry.max_depth
        )
        observed = depth[pixels[:, 1], pixels[:, 0]]
        visible = valid[pixels[:, 1], pixels[:, 0]] & (observed >= z - 0.1)
        refreshed = labels[pixels[:, 1], pixels[:, 0]] == self.semantic.labels[indices]
        selected = visible & np.isin(self.semantic.labels[indices], names) & (
            refreshed | (observed > z + 0.1)
        )
        return indices[selected]

    def _fuse_surfaces(self, replaced, surfaces, sizes=None):
        # Both projections refer to the same old cloud. Neither view clears newly added points.
        cloud = copy(self.semantic)
        cloud.used_names = cloud.used_names.copy()
        if sizes:
            cloud.object_voxel_sizes = {**cloud.object_voxel_sizes, **sizes}
        keep = np.ones(len(self.semantic.points), dtype=bool)
        keep[np.concatenate(replaced)] = False
        points, colors, labels, scores = (np.concatenate(items) for items in zip(*surfaces))
        refreshed = self.unverified.intersection(labels)
        if refreshed:
            # A released load may have settled or fallen far from the last prediction.
            keep &= ~np.isin(cloud.labels, list(refreshed))
        if self.carry:
            # add() reorders and voxelizes the whole map. Preserve the exact correspondence
            # between the tracked rows, colors and gripper-local coordinates.
            load = self.semantic.labels == self.carry.name
            keep &= ~load
        cloud.keep_points(keep)
        cloud.add(points, colors, labels, scores, self.semantic_count + 1)
        if self.carry:
            for key in ("points", "rgb", "labels", "scores", "obs_ids"):
                setattr(cloud, key, np.concatenate((getattr(cloud, key), getattr(self.semantic, key)[load])))
            cloud.update_centers()
        self.save(semantic=cloud)
        self.unverified -= refreshed
        self.semantic = cloud
        self.semantic_count += 1

    def update_held_object(self, name, frames, panoramas):
        views = {cam: self._camera_view(frames[cam], cam) for cam in ("head", "wrist")}
        masks, surfaces_xyz = {}, {}
        for cam, (_, depth, K, pose) in views.items():
            panorama = panoramas[cam]
            xyz, valid = self._surface_xyz(depth, K, pose)
            valid &= panorama.reliable
            surfaces_xyz[cam] = xyz, valid
            masks[cam] = []
            for mask, score in self._sam_candidates(panorama.rgb, self.object_prompts[name]):
                native_mask = mask.ravel()[panorama.native_index]
                if (native_mask & valid).any():
                    masks[cam].append((native_mask, score))
        counts = {cam: len(items) for cam, items in masks.items()}
        report = {"name": name, "hold": True, "candidate_counts": counts, "updated_cameras": []}
        if any(n > 1 for n in counts.values()):
            return {**report, "hold": False, "status": "multiple_candidates",
                    "message": "Multiple SAM3 candidates in one camera. Neither view was fused; hold released."}

        replaced, surfaces = [], []
        for cam, (rgb, depth, intrinsics, pose) in views.items():
            if not masks[cam]:
                continue
            (mask, score), = masks[cam]
            xyz, valid = surfaces_xyz[cam]
            labels, scores = merge_masks(depth.shape, [(name, mask, score)])
            replaced.append(self._refreshed_indices(depth, intrinsics, pose, labels, [name], valid))
            valid = valid & mask
            surfaces.append((xyz[valid], rgb[valid], labels[valid], scores[valid]))
            report["updated_cameras"].append(cam)
        if surfaces:
            self._fuse_surfaces(replaced, surfaces)
            if "wrist" in report["updated_cameras"]:
                self.wrist_origins.setdefault(name, []).append(views["wrist"][3][:3, 3].copy())
        return report

    def geometry_points(self):
        points, _, _, colors = self.geometry.voxel_pcd.get_pointcloud()
        if points is None:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
        return points.cpu().numpy(), colors.cpu().numpy().astype(np.uint8)

    def camera_panoramas(self, frames):
        geometry, geometry_rgb = self.geometry_points()
        cloud = self.semantic
        points = np.concatenate((geometry, cloud.points))
        colors = np.concatenate((geometry_rgb, cloud.rgb))
        names, ids = np.unique(cloud.labels, return_inverse=True)
        semantic_sizes = np.array([cloud.voxel_size_for(name) for name in names])
        sizes = np.concatenate((np.full(len(geometry), self.geometry.voxel_resolution), semantic_sizes[ids]))
        views = {}
        for camera, obs in frames.items():
            rgb, _, K, pose = self._camera_view(obs, camera)
            views[camera] = camera_panorama(rgb, K, pose, points, colors, sizes)
        return views

    def observe3d(self, name):
        obj = self.query_object(name)
        points = self.semantic.points[self.semantic.labels == name]
        return {**obj, "unit": "m", "point_count": len(points),
                "surface_continuity": surface_continuity(points, obj["voxel_size_m"]),
                "wrist_view_novelty_deg": wrist_view_novelty_deg(
                    self.semantic.centers[name], self.wrist_origins.get(name, [])),
                "points_xyz": points.tolist()}

    def move_load(self, predicted):
        self.semantic.points[self.semantic.labels == self.carry.name] = predicted
        self.semantic.update_centers()
        self.wrist_origins.pop(self.carry.name, None)

    def center_source(self, name):
        if self.carry and self.carry.name == name:
            return "gripper_prediction" if self.carry.attached else "stored_before_grasp"
        if name in self.unverified:
            return "last_grasp_estimate_reobserve"

    def query_object(self, name=None):
        centers = self.semantic.centers
        if name is None:
            return {"names": sorted(centers)}
        if name not in centers:
            raise ValueError(f"Unknown map object {name!r}. Call query_object without a name to list mapped objects.")
        result = {"name": name, "center": centers[name].tolist(), "frame": "map",
                  "voxel_size_m": self.semantic.voxel_size_for(name)}
        if source := self.center_source(name):
            result["center_source"] = source
        if self.carry and self.carry.name == name:
            result["grasp_tracking"] = self.carry.report
        return result

    def delete_object(self, name):
        if self.carry and self.carry.name == name:
            raise ValueError("Keep the tracked grasp surface until release. Use the live views to check retention.")
        obj = self.query_object(name)
        # Publish the deletion once the replacement map is safely on disk.
        remaining = copy(self.semantic)
        remaining.keep_points(remaining.labels != name)
        remaining.update_centers()
        remaining.used_names = remaining.used_names - {name}
        remaining.object_voxel_sizes = remaining.object_voxel_sizes.copy()
        remaining.object_voxel_sizes.pop(name, None)
        self.save(semantic=remaining)
        self.semantic = remaining
        self.unverified -= {name}
        self.wrist_origins.pop(name, None)
        self.object_prompts.pop(name, None)
        self.semantic_count += 1
        return {**obj, "deleted": True}

    def _footprint_cells(self, pose, shape):
        grid = self.space.grid
        cell = grid.xy_to_grid_coords(pose[:2])
        if cell is None:
            return "outside map", None
        mask = self.space.get_oriented_mask(pose[2]).cpu().numpy()
        origin = cell.int().numpy() - np.array(mask.shape) // 2
        if np.any(origin < 0) or np.any(origin + mask.shape > shape):
            return "footprint outside map", None
        return "", np.argwhere(mask) + origin

    def _departure_obstacles(self, start, obstacles):
        """Allow departure through padding cells already covered at this heading."""
        if self.start_padding_cells:
            return obstacles
        unpadded = getattr(self.geometry, "unpadded_obstacles", None)
        if unpadded is None:
            # Older DynaMem maps expose only the padded grid. Keep all occupied cells.
            return obstacles
        issue, cells = self._footprint_cells(start, obstacles.shape)
        if issue:
            return obstacles
        indices = tuple(cells.T)
        departure = obstacles.clone()
        departure[indices] = unpadded[indices]
        return departure

    def _footprint_issue(self, pose, occupied, known):
        """Describe the planner's oriented footprint on this exact map snapshot."""
        issue, cells = self._footprint_cells(pose, occupied.shape)
        if issue:
            return issue, {}
        grid = self.space.grid
        indices = tuple(cells.T)
        obstacles = cells[occupied[indices]]
        unknown = cells[~known[indices]]
        if not len(obstacles) and not len(unknown):
            return "", {}

        def centers(cells):
            xy = grid.grid_coords_to_xy(torch.from_numpy(cells).float() + 0.5)
            return xy.numpy().astype(float).round(4).tolist()

        return f"{len(obstacles)} obstacle cells, {len(unknown)} unknown cells in footprint", {
            "cell_size_m": grid.resolution,
            "obstacle_cells_map_xy": centers(obstacles),
            "unknown_cells_map_xy": centers(unknown),
        }

    def _straight_exit(self, start, obstacles, explored):
        """Leave a trailing overlap at a measured start without turning or adding occupied cells."""
        if self.start_padding_cells or getattr(self.geometry, "unpadded_obstacles", None) is None:
            return []
        occupied, known = obstacles.numpy(), explored.numpy()
        issue, cells = self._footprint_cells(start, occupied.shape)
        if issue or not known[tuple(cells.T)].all():
            return []
        initial = cells[occupied[tuple(cells.T)]]
        raw = self.geometry.unpadded_obstacles.numpy()
        hits = cells[raw[tuple(cells.T)]]
        if not len(hits) or raw[self.space.to_pt(start[:2])]:
            return []
        grid = self.space.grid
        relative = grid.grid_coords_to_xy(torch.from_numpy(hits).float() + .5).numpy() - start[:2]
        nearest = relative - np.clip(relative, -grid.resolution / 2, grid.resolution / 2)
        forward = np.array([np.cos(start[2]), np.sin(start[2])])
        for direction in (forward, -forward):
            # Move away from each raw hit. The distance to its closest point
            # must also be nondecreasing, including when starting beside a cell.
            if np.any(relative @ direction >= 0) or np.any(nearest @ direction > 0):
                continue
            previous = set(map(tuple, initial))
            path = []
            clear_distance = None
            for distance in np.arange(.5 * grid.resolution, .45, .5 * grid.resolution):
                pose = np.r_[start[:2] + distance * direction, start[2]]
                issue, cells = self._footprint_cells(pose, occupied.shape)
                if issue or not known[tuple(cells.T)].all():
                    break
                overlap = set(map(tuple, cells[occupied[tuple(cells.T)]]))
                if not overlap.issubset(previous):
                    break
                path.append(pose.tolist())
                # Give the base controller a full cell of stopping clearance.
                if not overlap:
                    if clear_distance is None:
                        clear_distance = distance
                    elif distance - clear_distance >= grid.resolution - 1e-8:
                        return path
                previous = overlap
        return []

    def _reachable_area(self, start, obstacles, explored):
        """Conservative base-centre cells connected to the measured pose."""
        grid = self.space.grid
        mask = self.space.get_oriented_mask(start[2]).cpu().numpy()
        occupied = obstacles.cpu().numpy()
        known = explored.cpu().numpy()
        # Centres in this mask can rotate through every planner heading. Adjacent
        # free cells therefore connect by a turn, a translation and a final turn.
        footprint = np.logical_or.reduce([m.cpu().numpy() for m in self.space._oriented_masks])
        free = binary_erosion(known & ~occupied, structure=footprint)

        departure = self._departure_obstacles(start, obstacles)
        issue, _ = self._footprint_issue(start, departure.cpu().numpy(), known)
        if issue:
            exit_path = self._straight_exit(start, obstacles, explored)
            if exit_path:
                reachable, status = self._reachable_area(np.asarray(exit_path[-1]), obstacles, explored)
                return reachable, f"straight departure available; {status}"
            return np.zeros_like(free), f"invalid start: {issue}"
        ix, iy = grid.xy_to_grid_coords(start[:2]).int().tolist()
        half = mask.shape[0] // 2

        def inside(x, y):
            return (
                min(x, y) >= half
                and x - half + mask.shape[0] <= free.shape[0]
                and y - half + mask.shape[1] <= free.shape[1]
            )

        components, _ = label(free)  # Four-connected: no diagonal corner cutting.
        component = components[ix, iy]
        if not component:
            # The start can be valid at its measured heading in a tight space.
            # Test straight exits at the measured footprint clearance.
            for angle in start[2] + np.arange(8) * np.pi / 4:
                direction = np.array([np.cos(angle), np.sin(angle)])
                goal = np.r_[start[:2] + direction, angle]
                for pose in self.space.extend(start, goal):
                    cell = grid.xy_to_grid_coords(pose[:2])
                    if cell is None:
                        break
                    x, y = cell.int().tolist()
                    if not inside(x, y):
                        break
                    if not self.space.is_valid(pose, obstacles=departure, explored=explored):
                        break
                    if components[x, y]:
                        component = components[x, y]
                        break
                if component:
                    break
        if component:
            return components == component, "valid start"
        return np.zeros_like(free), "valid start; no connected sampling area found"

    def birdseye(self, robot_state):
        points, colors = self.geometry_points()
        obstacles, explored = self.geometry.get_2d_map()
        occupied, known = obstacles.cpu().numpy(), explored.cpu().numpy()
        reachable, status = self._reachable_area(np.asarray(robot_state["base_pose"]), obstacles, explored)
        grid = self.space.grid
        stride = max(1, round(0.20 / grid.resolution))
        cells = np.argwhere(reachable[::stride, ::stride]) * stride
        if not len(cells) and reachable.any():
            cells = np.argwhere(reachable)[:1]
        samples = grid.grid_coords_to_xy(torch.from_numpy(cells).float() + 0.5).numpy()

        # DynaMem marks the outer 30 cells occupied even on an empty map.
        # Frame observations; paint obstacle costs only inside that viewport.
        xs, ys = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
        if len(xs):
            extent = torch.tensor([[xs[0], ys[0]], [xs[-1]+1, ys[-1]+1]]).float()
            bounds_xy = grid.grid_coords_to_xy(extent).numpy()
        else:
            bounds_xy = np.tile(robot_state["base_pose"][:2], (2, 1))
        rgb, pixels = birdseye(points, colors, self.semantic, robot_state,
                               np.column_stack((bounds_xy, [0, 0])))
        sample_xy = samples.astype(float).round(3).tolist()
        labels = waypoint_labels(sample_xy, self.semantic.centers, pixels)
        grid_lower_xy = grid.grid_coords_to_xy(torch.zeros(2)).numpy()
        nav = navigation_birdseye(occupied, known, reachable, grid_lower_xy, grid.resolution,
                                  rgb.size, pixels, self.semantic, robot_state, sample_xy, labels)
        origin, unit_x = pixels([[0, 0, 0], [1, 0, 0]])
        m_per_pixel = 1 / (unit_x[0] - origin[0])
        return {
            "start_status": status,
            "reachable_sample_count": len(samples),
            "sample_spacing_m": round(stride * grid.resolution, 3),
            "sample_map_xy": sample_xy,
            "waypoint_map_xy": labels,
            "top_left_map_xy": (origin * [-1, 1] * m_per_pixel).round(4).tolist(),
            "m_per_pixel": round(float(m_per_pixel), 7),
            "image_size_px": list(rgb.size),
            "image": png(rgb), "navigation_image": png(nav),
        }

    def save(self, *, semantic=None):
        """Persist point clouds and their labels; centers are derived from the points."""
        points, colors = self.geometry_points()
        cloud = self.semantic if semantic is None else semantic
        pending = self.output_dir / "pointclouds.tmp.npz"
        names = sorted(cloud.used_names)
        np.savez_compressed(
            pending,
            geometry_points=points,
            geometry_rgb=colors,
            semantic_points=cloud.points,
            semantic_rgb=cloud.rgb,
            semantic_labels=cloud.labels.astype(str),
            semantic_scores=cloud.scores,
            semantic_obs_ids=cloud.obs_ids,
            used_names=np.asarray(names, dtype=str),
            semantic_voxel_sizes_m=np.asarray([cloud.voxel_size_for(name) for name in names]),
            carried_name=np.asarray(self.carry.name if self.carry and self.carry.attached else ""),
            carried_local=self.carry.local if self.carry and self.carry.attached else np.empty((0, 3)),
        )
        # A sharing violation on a Windows-backed mount would otherwise pause
        # scheduled fusion. Retry publication of the same complete snapshot.
        destination = self.output_dir / "pointclouds.npz"
        for delay in (.02, .04, .08, .16, .2, None):
            try:
                pending.replace(destination)
                break
            except (FileNotFoundError, PermissionError):
                if delay is None or not pending.is_file():
                    raise
                sleep(delay)
