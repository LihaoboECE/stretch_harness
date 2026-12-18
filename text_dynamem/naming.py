"""Instance selection and persistent naming, independent of model runtimes."""

import json
from dataclasses import dataclass

import numpy as np

from .labels import merge_masks


@dataclass
class SegmentedFrame:
    names: list
    labels: np.ndarray
    scores: np.ndarray
    renames: dict


def naming_context(known_objects, reserved_names):
    visible = [{"name": obj["name"], "bbox": obj["bbox"]} for obj in known_objects]
    return (
        "Previously named objects projected into this image (normalized xyxy boxes; "
        "boxes cover previously mapped visible surfaces and may be partial):\n"
        + json.dumps(visible, ensure_ascii=False)
        + "\nAll reserved names (including historical names; do not assign to a new object):\n"
        + json.dumps(sorted(reserved_names), ensure_ascii=False)
    )


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def mask_box(mask):
    y, x = np.nonzero(mask)
    height, width = mask.shape
    return [x.min() / width, y.min() / height, (x.max() + 1) / width, (y.max() + 1) / height]


def assign_instances(shape, objects, candidates, known_objects=(), reserved_names=()):
    """Select one SAM instance per described object, then resolve its unique name.

    candidates maps segmentation prompts to (mask, score) pairs. Generic prompts
    may return several instances; spatial boxes associate them with descriptions.
    """
    used = {name.casefold() for name in reserved_names}
    used.update(obj["name"].casefold() for obj in known_objects)
    claimed = set()
    predictions, selected_masks, changes = [], [], {}

    def unique_name(base):
        candidate, suffix = base, 2
        while candidate.casefold() in used:
            candidate = f"{base}{suffix}"
            suffix += 1
        used.add(candidate.casefold())
        return candidate

    # Solve the strongest spatial matches first, independent of LLM list order.
    matches = []
    for index, obj in enumerate(objects):
        box = obj["bbox"]
        if not (len(box) == 4 and all(0 <= value <= 1 for value in box)
                and box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"Invalid normalized object bbox: {box}")
        for mask, score in candidates[obj["prompt"]]:
            if not mask.any():
                continue
            overlap = box_iou(box, mask_box(mask))
            if overlap > 0:
                matches.append((overlap, score, index, mask))
    assigned = set()
    for _, score, index, mask in sorted(matches, key=lambda item: item[:2], reverse=True):
        if index in assigned:
            continue
        if any(np.count_nonzero(mask & other) / np.count_nonzero(mask | other) > 0.8
               for other in selected_masks):
            continue
        assigned.add(index)
        selected_masks.append(mask)
        obj = objects[index]
        proposed = obj["name"].strip()
        old, separator, new = proposed.partition("->")
        old, new = old.strip(), new.strip()
        requested = new if separator else old
        if not requested or (separator and not old):
            raise ValueError("Object names and rename endpoints must be nonempty")

        # Geometry keeps names stable even when the model suggests a fresh description.
        supported = []
        for known in known_objects:
            if known["name"] in claimed:
                continue
            pixels = known["pixels"]
            fraction = mask[pixels[:, 1], pixels[:, 0]].mean()
            if fraction >= 0.5:
                supported.append((known["name"], fraction * box_iou(mask_box(mask), known["bbox"])))
        match = next((name for name, _ in supported if name == old), None)
        if match is None and supported:
            match = max(supported, key=lambda item: item[1])[0]
        if separator and match != old:
            raise ValueError(f"Rename source is not supported by this instance: {old}")
        if match is not None:
            claimed.add(match)
            name = match
            if separator and requested != match:
                name = unique_name(requested)
                changes[match] = name
        else:
            name = unique_name(requested)
        predictions.append((name, mask, score))
    labels, scores = merge_masks(shape, predictions)
    names = list(dict.fromkeys(name for name, _, _ in predictions if np.any(labels == name)))
    # A completely overwritten mask is not evidence for changing a map object's name.
    changes = {old: new for old, new in changes.items() if new in names}
    return SegmentedFrame(names, labels, scores, changes)
