"""Metric floor plan with the predicted transport sweep."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .navigation_space import BASE, sweep


def hand_path(hand, poses):
    """Rigid transport projection, including both pure turns and translation."""
    xy = sweep(poses, hand[:, :2])
    return np.dstack((xy, np.broadcast_to(hand[:, 2], xy.shape[:2])))


def draw_hand(draw, path, current, font, label, height):
    """Draw both fingertip traces and the measured hand."""
    colors = ("#ff9825", "#f9cd36")
    if path is not None:
        for i, color in enumerate(colors, 1):
            trace = list(map(tuple, path[:, i]))
            draw.line(trace, "#69341c", width=5)
            draw.line(trace, color, width=3)
            p = path[-1, i]
            draw.ellipse(tuple(np.r_[p-4, p+4]), fill="#172e3c", outline=color, width=2)
    center, left, right, palm = current
    for tip, color in zip((left, right), colors):
        line = [tuple(palm), tuple(tip)]
        draw.line(line, "#172e3c", width=7)
        draw.line(line, color, width=3)
        draw.ellipse(tuple(np.r_[tip-5, tip+5]), fill=color, outline="#172e3c", width=2)
    draw.ellipse(tuple(np.r_[center-4, center+4]), fill="white", outline="#172e3c", width=2)
    y = height - 26
    draw.rounded_rectangle((12, y-15, 340, y+15), radius=7, fill="#142b38")
    draw.text((23, y), "L", font=font, anchor="lm", fill=colors[0])
    draw.text((39, y), "R", font=font, anchor="lm", fill=colors[1])
    draw.text((60, y), label, font=font, anchor="lm", fill="white")


def views(scene, goal, route=None, hit=None, *, route_kind="Route", base=None):
    def encode(im):
        stream = BytesIO()
        im.save(stream, "PNG")
        return stream.getvalue()

    if base is None:
        base = scene.base
    indices = np.argwhere(scene.known)
    if not len(indices):
        raise ValueError("No observed floor. Look at the intended route.")
    bounds = np.vstack((scene.origin + indices * scene.step, base[:2], goal[:2]))
    trace = current = None
    if scene.hand is not None:
        current = hand_path(scene.hand, base[None])[0]
        bounds = np.vstack((bounds, current[:, :2]))
        if route is not None and len(route) > 1:
            trace = hand_path(scene.hand, route)
            bounds = np.vstack((bounds, trace[:, :, :2].reshape(-1, 2)))
    mid = (bounds.min(0) + bounds.max(0)) / 2
    size = 768
    scale = (size - 80) / max(2., np.ptp(bounds, axis=0).max() + .4)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)

    def pixels(xy):
        return (np.asarray(xy) - mid) * [scale, -scale] + size/2

    x, y = np.meshgrid(np.arange(size), np.arange(size))
    grid = ((np.stack((x,y), axis=-1)-size/2)/[scale,-scale]+mid-scene.origin)/scene.step
    i, j = np.floor(grid).astype(int).transpose(2, 0, 1)
    valid = (i>=0) & (i<scene.known.shape[0]) & (j>=0) & (j<scene.known.shape[1])
    array = np.full((size, size, 3), [86, 99, 111], dtype=np.uint8)
    array[valid] = np.where(scene.known[i[valid], j[valid], None], [236, 242, 239], [86, 99, 111])
    array[valid & scene.blocked[i.clip(0,scene.known.shape[0]-1), j.clip(0,scene.known.shape[1]-1)]] = [29, 43, 54]
    plan = Image.fromarray(array)
    draw = ImageDraw.Draw(plan)
    for k in np.arange(-10, 10.5, .5):
        u, v = pixels([k,k])
        for line in ((u,0,u,size),(0,v,size,v)):
            draw.line(line, "#80969d")
        for pos in ((u,14),(22,v)):
            draw.text(pos, f"{k:g}", fill="white", stroke_width=2, stroke_fill="#25384a", font=font, anchor="mm")
    if route is not None and len(route) > 1:
        draw.line([tuple(p) for p in pixels(route[:, :2])], "#008e76", width=5)
    if scene.head_pose is not None:
        eye, ray = scene.head_pose[:2, 3], scene.head_pose[:2, 2]
        draw.line([tuple(pixels(eye)), tuple(pixels(eye+ray))], "#8038b7", width=3)
    body = sweep(base[None], BASE)[0]
    for p in pixels(body):
        radius = max(1, scale * .015)
        draw.ellipse(tuple(np.r_[p-radius,p+radius]), "#589adc")
    if current is not None:
        label = f"{route_kind}  |  pads z {current[1, 2]:.2f} / {current[2, 2]:.2f} m"
        draw_hand(draw, pixels(trace[:, :, :2]) if trace is not None else None,
                  pixels(current[:, :2]), font, label, plan.height)
    for pose, name, color in ((base,"S","#064888"), (goal,"G","#b82a55")):
        pos = pixels(pose[:2])
        end = pos + 34 * np.array([np.cos(pose[2]), -np.sin(pose[2])])
        draw.line([tuple(pos),tuple(end)], color, width=5)
        draw.ellipse(tuple(np.r_[pos-11,pos+11]),color)
        draw.text(tuple(pos),name,fill="white",anchor="mm",font=font)
    if hit and "obstacle" in hit:
        p = pixels(hit["obstacle"][:2])
        draw.ellipse(tuple(np.r_[p-12,p+12]),outline="#ff3928",width=5)
    return encode(plan)
