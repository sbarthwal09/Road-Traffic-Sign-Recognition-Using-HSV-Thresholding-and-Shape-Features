"""Road traffic sign recognition using HSV thresholding and shape features.

Pure OpenCV + NumPy implementation used both by the GUI and the report figures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    max_width: int = 1000
    # OpenCV hue is 0..179
    red_lo: tuple = (0, 80, 45)
    red_hi: tuple = (10, 255, 255)
    red_lo2: tuple = (158, 80, 45)
    red_hi2: tuple = (179, 255, 255)
    blue_lo: tuple = (94, 105, 45)
    blue_hi: tuple = (132, 255, 255)
    yellow_lo: tuple = (20, 110, 90)
    yellow_hi: tuple = (35, 255, 255)
    min_area_frac: float = 0.0030
    max_area_frac: float = 0.55
    min_circularity: float = 0.25
    min_solidity: float = 0.70
    min_color_purity: float = 0.25
    min_confidence: float = 0.55
    approx_eps: float = 0.035


@dataclass
class Detection:
    label: str
    color: str
    shape: str
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    area: float
    circularity: float
    extent: float
    aspect: float
    vertices: int
    solidity: float
    confidence: float
    inner_white: float = 0.0
    inner_color: float = 0.0
    bar_frac: float = 0.0
    bar_thick: float = 0.0
    shape_dist: float = 0.0
    color_purity: float = 0.0
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Shape templates
# --------------------------------------------------------------------------- #
def _shape_templates(size: int = 300) -> dict[str, np.ndarray]:
    t: dict[str, np.ndarray] = {}
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.40), 255, -1)
    t["circle"] = img.copy()

    img[:] = 0
    pts = np.array([[size // 2, int(size * 0.08)],
                    [int(size * 0.08), int(size * 0.88)],
                    [int(size * 0.92), int(size * 0.88)]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    t["triangle"] = img.copy()

    img[:] = 0
    cv2.rectangle(img, (int(size * 0.12), int(size * 0.12)),
                  (int(size * 0.88), int(size * 0.88)), 255, -1)
    t["square"] = img.copy()

    img[:] = 0
    pts = np.array([[size // 2, int(size * 0.10)], [int(size * 0.90), size // 2],
                    [size // 2, int(size * 0.90)], [int(size * 0.10), size // 2]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    t["diamond"] = img.copy()

    img[:] = 0
    cx, cy, r = size // 2, size // 2, int(size * 0.42)
    pts = np.array([[int(cx + r * math.cos(2 * math.pi * k / 8 + math.pi / 8)),
                     int(cy + r * math.sin(2 * math.pi * k / 8 + math.pi / 8))] for k in range(8)], np.int32)
    cv2.fillPoly(img, [pts], 255)
    t["octagon"] = img.copy()

    img[:] = 0
    cv2.rectangle(img, (int(size * 0.06), int(size * 0.28)),
                  (int(size * 0.94), int(size * 0.72)), 255, -1)
    t["rectangle"] = img.copy()

    out = {}
    for name, m in t.items():
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out[name] = max(cnts, key=cv2.contourArea)
    return out


TEMPLATES = _shape_templates()


def _classify_shape(contour: np.ndarray, cfg: Config) -> tuple[str, int, float, dict[str, float]]:
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, cfg.approx_eps * peri, True)
    vertices = len(approx)
    dists = {name: cv2.matchShapes(contour, tpl, cv2.CONTOURS_MATCH_I1, 0.0)
             for name, tpl in TEMPLATES.items()}
    shape = min(dists, key=dists.get)
    area = cv2.contourArea(contour)
    circ = 4 * math.pi * area / (peri * peri) if peri else 0.0
    x, y, w, h = cv2.boundingRect(approx)
    ar = w / float(h)

    if vertices == 3:
        shape = "triangle"
    elif vertices == 4:
        if 0.75 <= ar <= 1.33:
            shape = "square"
        else:
            shape = "rectangle"
    elif vertices >= 7:
        shape = "octagon" if (vertices <= 9 and circ < 0.86) else "circle"
    elif vertices in (5, 6) and circ >= 0.72:
        shape = "circle"
    return shape, vertices, dists.get(shape, min(dists.values())), dists


def _inner_stats(hsv: np.ndarray, color_mask: np.ndarray,
                 contour: np.ndarray) -> tuple[float, float, float, float, float]:
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    r = int(radius * 0.70)
    if r < 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    h, w = hsv.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r)
    n = int(disk.sum())
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    white = ((hsv[..., 2] > 100) & (hsv[..., 1] < 105))
    white_frac = float((white & disk).sum()) / n
    colored = float((color_mask.astype(bool) & disk).sum()) / n

    # A "no entry" bar is a full-width, low-saturation horizontal band.  STOP
    # letters never fill a complete row, and a speed-limit face fills most rows.
    low = ((hsv[..., 1] < 130) & (hsv[..., 2] > 55))
    fracs = []
    for row in range(max(0, int(cy - r)), min(h, int(cy + r))):
        band = disk[row]
        if band.sum() < 5:
            continue
        fracs.append(float((low[row] & band).sum()) / float(band.sum()))
    bar_frac = max(fracs) if fracs else 0.0
    bar_thick = (sum(1 for f in fracs if f > 0.55) / len(fracs)) if fracs else 0.0
    return float(white_frac), float(colored), float(radius), float(bar_frac), float(bar_thick)


def _label(shape: str, color: str, vertices: int, inner_white: float,
           inner_color: float, bar_frac: float, bar_thick: float,
           circularity: float, extent: float) -> tuple[str, str]:
    if color == "red":
        if shape == "triangle":
            return "Warning sign (triangle)", "warning"
        # A full-width, thin white bar is the "no entry" bar.
        if bar_frac >= 0.88 and 0.08 <= bar_thick <= 0.45:
            return "No entry sign", "noentry"
        # A speed-limit face is white almost everywhere, so the band is thick.
        if inner_white >= 0.45 and bar_thick >= 0.45:
            return "Speed limit sign", "speed"
        if vertices >= 7 and circularity >= 0.80 and extent >= 0.66:
            return "Stop sign", "stop"
        if shape in ("circle", "octagon"):
            return "Prohibitory sign", "prohibitory"
        return "Prohibitory sign", "prohibitory"
    if color == "blue":
        if shape == "circle":
            return "Mandatory sign", "mandatory"
        return "Information sign", "information"
    if color == "yellow":
        if shape == "triangle":
            return "Warning sign (triangle)", "warning"
        return "Warning sign (diamond)", "warning"
    return "Unknown sign", "unknown"


def _confidence(shape_dist: float, color: str, area_frac: float) -> float:
    shape_score = max(0.0, 1.0 - shape_dist / 0.35)
    base = 0.62 * shape_score + 0.23 + 0.15 * min(1.0, area_frac / 0.010)
    if color == "yellow":
        base -= 0.02
    return float(np.clip(round(base, 3), 0.05, 0.98))


# --------------------------------------------------------------------------- #
#  Main detection routine
# --------------------------------------------------------------------------- #
def build_masks(bgr: np.ndarray, cfg: Config) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = {
        "red": cv2.inRange(hsv, np.array(cfg.red_lo), np.array(cfg.red_hi)) |
               cv2.inRange(hsv, np.array(cfg.red_lo2), np.array(cfg.red_hi2)),
        "blue": cv2.inRange(hsv, np.array(cfg.blue_lo), np.array(cfg.blue_hi)),
        "yellow": cv2.inRange(hsv, np.array(cfg.yellow_lo), np.array(cfg.yellow_hi)),
    }
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for key in masks:
        m = cv2.morphologyEx(masks[key], cv2.MORPH_OPEN, k3, iterations=1)
        masks[key] = m
    return hsv, masks, cv2.bitwise_or(cv2.bitwise_or(masks["red"], masks["blue"]), masks["yellow"])


def detect(bgr: np.ndarray, cfg: Config | None = None, debug: bool = False):
    cfg = cfg or Config()
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, cfg.max_width / float(w0))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    img_area = h * w
    hsv, masks, combined = build_masks(bgr, cfg)

    detections: list[Detection] = []
    debug_rows = []
    for color in ("red", "blue", "yellow"):
        mask = masks[color]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_frac = area / float(img_area)
            if area < cfg.min_area_frac * img_area or area > cfg.max_area_frac * img_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 12 or bh < 12:
                continue
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                continue
            aspect = bw / float(bh)
            if aspect < 0.42 or aspect > 2.4:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 1:
                continue
            circ = 4 * math.pi * area / (peri * peri)
            extent = area / float(bw * bh)
            hull = cv2.convexHull(cnt)
            solidity = area / float(cv2.contourArea(hull) + 1e-6)
            if circ < cfg.min_circularity or solidity < cfg.min_solidity:
                continue
            cmask = np.zeros((h, w), np.uint8)
            cv2.drawContours(cmask, [cnt], -1, 255, -1)
            purity = float((mask.astype(bool) & cmask.astype(bool)).sum()) / max(1.0, area)
            if purity < cfg.min_color_purity:
                continue

            shape, vertices, sdist, all_d = _classify_shape(cnt, cfg)
            inner_white, inner_color, _, bar_frac, bar_thick = _inner_stats(hsv, mask, cnt)

            # Reject solid rectangular red objects (text plates, vehicles, bricks)
            if color == "red" and shape in ("rectangle", "square") and extent > 0.82:
                continue
            # Reject blue frames whose centre is entirely white (not a sign face)
            if color == "blue" and inner_white > 0.95:
                continue

            label, category = _label(shape, color, vertices, inner_white, inner_color,
                                     bar_frac, bar_thick, circ, extent)
            conf = _confidence(sdist, color, area_frac)
            if conf < cfg.min_confidence:
                continue
            det = Detection(label=label, color=color, shape=shape,
                            bbox=(int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)),
                            center=(int((x + bw / 2) / scale), int((y + bh / 2) / scale)),
                            area=round(area / (scale * scale), 1), circularity=round(circ, 3),
                            extent=round(extent, 3), aspect=round(aspect, 3), vertices=vertices,
                            solidity=round(solidity, 3), confidence=conf,
                            inner_white=round(inner_white, 3), inner_color=round(inner_color, 3),
                            bar_frac=round(bar_frac, 3), bar_thick=round(bar_thick, 3),
                            shape_dist=round(sdist, 4), color_purity=round(min(purity, 1.0), 3),
                            notes=category)
            detections.append(det)
            if debug:
                debug_rows.append({
                    "color": color, "shape": shape, "v": vertices, "area": int(area),
                    "circ": round(circ, 2), "ext": round(extent, 2), "sol": round(solidity, 2),
                    "white": round(inner_white, 2), "col": round(inner_color, 2),
                    "bar": (round(bar_frac, 2), round(bar_thick, 2)),
                    "purity": round(purity, 2), "dist": round(sdist, 3), "label": label,
                    "conf": conf, "bbox": (x, y, bw, bh),
                })
    # suppress duplicates: keep the highest confidence when boxes overlap strongly
    detections.sort(key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for d in detections:
        x1, y1, w1, h1 = d.bbox
        duplicate = False
        for k in kept:
            x2, y2, w2, h2 = k.bbox
            ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            inter = ix * iy
            if inter / float(min(w1 * h1, w2 * h2) + 1e-6) > 0.55:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    kept.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    return kept, {"hsv": hsv, "masks": masks, "combined": combined,
                  "image": bgr, "debug": debug_rows, "scale": scale}


# --------------------------------------------------------------------------- #
#  Drawing helpers
# --------------------------------------------------------------------------- #
COLORS = {"red": (40, 40, 230), "blue": (230, 120, 20), "yellow": (20, 190, 230)}


def annotate(bgr: np.ndarray, dets: list[Detection], thickness: int = 2) -> np.ndarray:
    out = bgr.copy()
    for d in dets:
        x, y, w, h = d.bbox
        col = COLORS.get(d.color, (0, 200, 0))
        cv2.rectangle(out, (x, y), (x + w, y + h), col, thickness)
        text = f"{d.label} {d.confidence:.0%}"
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = y - 6
        if ty - th - 6 < 0:            # keep the label inside the frame
            ty = y + th + 10
        cv2.rectangle(out, (x, ty - th - 6), (x + tw + 8, ty + 4), col, -1)
        cv2.putText(out, text, (x + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    import glob
    for p in sorted(glob.glob("assets/raw/*.jpg"))[:3]:
        im = cv2.imread(p)
        dets, _ = detect(im, debug=True)
        print(p, len(dets))
