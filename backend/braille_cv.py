"""
Deterministic CV pipeline for Grade 1 Braille recognition.

Approach:
  1. Pre-process image (grayscale + adaptive threshold + invert if needed)
  2. Detect circular blobs (the raised dots)
  3. Estimate dot pitch (median nearest-neighbour distance) -> cell geometry
  4. Cluster dots into rows (by y coordinate) and cells (by x within a row)
  5. For each candidate cell, build a 2x3 bitmask (cols x rows) and map to letter
  6. Insert spaces between cells separated by > ~1.7 * cell_width
  7. Return text + per-cell confidence

The pipeline is intentionally conservative: when geometry is ambiguous it
returns lower confidence so the AI verifier can take over.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image


# ---- Grade 1 Braille mapping (dots numbered 1..6, top-left=1, bottom-left=3, top-right=4, bottom-right=6)
# Standard convention:
#   1 4
#   2 5
#   3 6
# We encode as a frozenset of active dot numbers -> character.
BRAILLE_MAP = {
    frozenset(): " ",
    frozenset({1}): "a",
    frozenset({1, 2}): "b",
    frozenset({1, 4}): "c",
    frozenset({1, 4, 5}): "d",
    frozenset({1, 5}): "e",
    frozenset({1, 2, 4}): "f",
    frozenset({1, 2, 4, 5}): "g",
    frozenset({1, 2, 5}): "h",
    frozenset({2, 4}): "i",
    frozenset({2, 4, 5}): "j",
    frozenset({1, 3}): "k",
    frozenset({1, 2, 3}): "l",
    frozenset({1, 3, 4}): "m",
    frozenset({1, 3, 4, 5}): "n",
    frozenset({1, 3, 5}): "o",
    frozenset({1, 2, 3, 4}): "p",
    frozenset({1, 2, 3, 4, 5}): "q",
    frozenset({1, 2, 3, 5}): "r",
    frozenset({2, 3, 4}): "s",
    frozenset({2, 3, 4, 5}): "t",
    frozenset({1, 3, 6}): "u",
    frozenset({1, 2, 3, 6}): "v",
    frozenset({2, 4, 5, 6}): "w",
    frozenset({1, 3, 4, 6}): "x",
    frozenset({1, 3, 4, 5, 6}): "y",
    frozenset({1, 3, 5, 6}): "z",
}

# Digits (after number indicator) reuse a-j patterns.
DIGIT_MAP = {
    "a": "1", "b": "2", "c": "3", "d": "4", "e": "5",
    "f": "6", "g": "7", "h": "8", "i": "9", "j": "0",
}

NUMBER_INDICATOR = frozenset({3, 4, 5, 6})  # ⠼
CAPITAL_INDICATOR = frozenset({6})  # ⠠


@dataclass
class CVResult:
    text: str
    confidence: float  # 0..1
    dot_count: int
    cell_count: int
    notes: str


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode any image bytes to a BGR numpy array; handles transparency."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    arr = np.array(img)
    # Resize huge images so blob detector parameters stay sane.
    h, w = arr.shape[:2]
    max_side = 1600
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _detect_dots(bgr: np.ndarray) -> Tuple[List[Tuple[float, float, float]], np.ndarray]:
    """Return list of (x, y, radius) for detected braille dots and a binary mask."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Try both polarities: dots can appear dark on light (printed) or light on dark.
    candidates = []
    for invert in (False, True):
        g = 255 - gray if invert else gray
        # Otsu picks foreground.
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Morph open to remove specks then close to consolidate.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        local = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 8 or area > 20000:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if r <= 0:
                continue
            circ_area = np.pi * r * r
            # circularity: actual area vs enclosing circle area
            circ = area / circ_area if circ_area > 0 else 0
            if circ < 0.55:  # too non-circular
                continue
            local.append((float(x), float(y), float(r)))
        candidates.append((local, th))

    # pick polarity that yields more dots (typical braille has many)
    candidates.sort(key=lambda kv: len(kv[0]), reverse=True)
    dots, mask = candidates[0]
    return dots, mask


def _median_pitch(dots: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """Estimate intra-cell horizontal dot pitch (dx), intra-cell vertical pitch (dy),
    and cell-to-cell horizontal pitch (cell_pitch).

    Strategy: cluster x-positions, look at gaps between consecutive sorted x-positions.
    The distribution is bimodal: small mode = intra-cell dx, large mode = inter-cell gap.
    cell_pitch ≈ dx + inter-cell gap.
    """
    if len(dots) < 4:
        return 0.0, 0.0, 0.0
    pts = np.array([(x, y) for x, y, _ in dots])

    def _modes(gaps: List[float]) -> Tuple[float, float]:
        """Return (lower_mode, upper_mode) of a roughly bimodal positive distribution."""
        arr = np.array([g for g in gaps if g > 1])
        if len(arr) == 0:
            return 0.0, 0.0
        v_min, v_max = float(arr.min()), float(arr.max())
        if v_max - v_min < 2:
            m = float(np.median(arr))
            return m, m
        bins = max(10, min(60, int(v_max - v_min) + 1))
        hist, edges = np.histogram(arr, bins=bins)
        threshold = max(1, int(hist.max() * 0.35))
        peaks: List[Tuple[float, int]] = []
        i = 0
        while i < len(hist):
            if hist[i] >= threshold:
                j = i
                while j + 1 < len(hist) and hist[j + 1] >= threshold:
                    j += 1
                center = (edges[i] + edges[j + 1]) / 2.0
                peaks.append((float(center), int(np.sum(hist[i:j + 1]))))
                i = j + 1
            else:
                i += 1
        if not peaks:
            m = float(np.median(arr))
            return m, m
        peaks.sort(key=lambda p: p[0])
        lower = peaks[0][0]
        upper = peaks[-1][0]
        return lower, upper

    radii = np.array([r for _, _, r in dots])
    median_r = float(np.median(radii)) if len(radii) else 4.0
    tol = max(median_r * 0.7, 2.0)

    def _cluster_1d(values: np.ndarray) -> List[float]:
        vs = sorted(values.tolist())
        out: List[float] = []
        for v in vs:
            if not out or v - out[-1] > tol:
                out.append(v)
            else:
                out[-1] = (out[-1] + v) / 2.0
        return out

    xc = _cluster_1d(pts[:, 0])
    yc = _cluster_1d(pts[:, 1])
    x_gaps = [xc[i + 1] - xc[i] for i in range(len(xc) - 1)]
    y_gaps = [yc[i + 1] - yc[i] for i in range(len(yc) - 1)]

    dx, inter_x = _modes(x_gaps)
    dy, _ = _modes(y_gaps)

    # cell_pitch is the distance from start of one cell to start of next.
    # When inter_x equals dx (cells back-to-back), cell_pitch ~ 2*dx. Otherwise dx + inter_x.
    cell_pitch = dx + inter_x if inter_x > dx * 0.5 else dx * 2.0
    return dx, dy, cell_pitch


def _cluster_rows(dots: List[Tuple[float, float, float]], dy: float) -> List[List[Tuple[float, float, float]]]:
    """Group dots into row-lines using vertical proximity (~1/3 cell height)."""
    if not dots:
        return []
    dots = sorted(dots, key=lambda d: d[1])
    rows: List[List[Tuple[float, float, float]]] = []
    threshold = max(dy * 0.6, 6)
    for d in dots:
        if not rows or abs(d[1] - np.mean([p[1] for p in rows[-1]])) > threshold:
            rows.append([d])
        else:
            rows[-1].append(d)
    return rows


def _group_cell_rows(row_lines: List[List[Tuple[float, float, float]]], dy: float) -> List[List[List[Tuple[float, float, float]]]]:
    """A braille text line is 3 dot-rows. Group consecutive dot-rows whose
    y-centroids are within ~3*dy into a single text-line."""
    if not row_lines:
        return []
    centroids = [np.mean([p[1] for p in r]) for r in row_lines]
    lines: List[List[List[Tuple[float, float, float]]]] = []
    current: List[List[Tuple[float, float, float]]] = [row_lines[0]]
    for i in range(1, len(row_lines)):
        gap = centroids[i] - centroids[i - 1]
        # Start a new text line if vertical gap > ~2 * dy (cell separation)
        if gap > dy * 2.0 and len(current) >= 1:
            lines.append(current)
            current = [row_lines[i]]
        else:
            current.append(row_lines[i])
    if current:
        lines.append(current)
    # Each line should ideally have 3 dot-rows; if more, split sequentially.
    norm: List[List[List[Tuple[float, float, float]]]] = []
    for line in lines:
        # Reduce extra rows by merging close ones first
        merged = line
        while len(merged) > 3:
            # find smallest gap and merge
            ys = [np.mean([p[1] for p in r]) for r in merged]
            gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
            k = int(np.argmin(gaps))
            merged[k] = merged[k] + merged[k + 1]
            del merged[k + 1]
        norm.append(merged)
    return norm


def _decode_text_line(line_rows: List[List[Tuple[float, float, float]]], dx: float, dy: float, cell_pitch: float) -> Tuple[str, float]:
    """Decode a single horizontal text line (1..3 dot-rows) into characters."""
    if not line_rows:
        return "", 0.0
    # Flatten all dots in this line and find x positions sorted.
    all_dots: List[Tuple[float, float]] = []
    row_y_centroids: List[float] = [np.mean([p[1] for p in r]) for r in line_rows]
    for r in line_rows:
        for x, y, _ in r:
            all_dots.append((x, y))
    if not all_dots:
        return "", 0.0

    xs = sorted({round(p[0]) for p in all_dots})
    if dx <= 0:
        dx = max(1.0, (xs[-1] - xs[0]) / max(1, len(xs)))

    # Determine cell x-grid: each braille cell has two columns separated by dx,
    # and adjacent cells are separated by ~2.0..2.5 * dx (depending on font).
    # We bucket dots into columns by clustering x positions.
    col_centers: List[float] = []
    for x in xs:
        if not col_centers or abs(x - col_centers[-1]) > dx * 0.55:
            col_centers.append(float(x))
        else:
            col_centers[-1] = (col_centers[-1] + x) / 2.0

    if len(col_centers) < 2:
        return "", 0.0

    # Group pairs of columns into cells: pair[i], pair[i+1] form a cell if their gap
    # is close to dx. Otherwise insert space and treat next two cols as new cell.
    cells_cols: List[Tuple[Optional[float], Optional[float]]] = []
    spaces_before: List[bool] = []
    i = 0
    while i < len(col_centers):
        left = col_centers[i]
        right: Optional[float] = None
        if i + 1 < len(col_centers):
            gap = col_centers[i + 1] - left
            if gap < dx * 1.6:  # close enough to be the same cell
                right = col_centers[i + 1]
                step = 2
            else:
                step = 1
        else:
            step = 1
        # space?
        is_space = False
        if cells_cols:
            prev_left = cells_cols[-1][0]
            if prev_left is not None and cell_pitch > 0:
                # A "natural" cell-to-cell start gap is ~cell_pitch. A space inserts
                # an empty cell, so gap becomes ~2 * cell_pitch.
                if (left - prev_left) > cell_pitch * 1.65:
                    is_space = True
        spaces_before.append(is_space)
        cells_cols.append((left, right))
        i += step

    # For each cell, check which of the 6 dot positions are filled.
    # Row y-centroids for 3 rows of the cell. If less than 3 dot-rows detected,
    # synthesise using dy.
    if len(row_y_centroids) == 3:
        yr = sorted(row_y_centroids)
    else:
        # use min y + dy increments
        if line_rows:
            ys_all = [p[1] for r in line_rows for p in r]
            y_min = min(ys_all)
            yr = [y_min, y_min + dy, y_min + 2 * dy]
        else:
            return "", 0.0

    tol_x = dx * 0.45
    tol_y = dy * 0.55
    dot_lookup = np.array(all_dots)

    out_chars: List[str] = []
    confidences: List[float] = []
    number_mode = False

    for (left, right), space in zip(cells_cols, spaces_before):
        if space:
            out_chars.append(" ")
            number_mode = False
        active = set()
        # dot ids: col0 -> {1,2,3}, col1 -> {4,5,6}
        col_positions = [(left, [1, 2, 3])]
        if right is not None:
            col_positions.append((right, [4, 5, 6]))
        for col_x, ids in col_positions:
            for row_idx, y_c in enumerate(yr):
                # is there a dot near (col_x, y_c)?
                near = (np.abs(dot_lookup[:, 0] - col_x) < tol_x) & (np.abs(dot_lookup[:, 1] - y_c) < tol_y)
                if np.any(near):
                    active.add(ids[row_idx])

        key = frozenset(active)
        ch = BRAILLE_MAP.get(key)
        if ch is None:
            out_chars.append("?")
            confidences.append(0.2)
            number_mode = False
            continue

        # Handle indicators
        if key == NUMBER_INDICATOR:
            number_mode = True
            confidences.append(0.9)
            continue
        if key == CAPITAL_INDICATOR:
            # Next letter capital - emit a marker we'll resolve below
            out_chars.append("\x01")  # placeholder
            confidences.append(0.9)
            continue

        if number_mode and ch in DIGIT_MAP:
            ch = DIGIT_MAP[ch]
        elif ch != " ":
            number_mode = False

        out_chars.append(ch)
        confidences.append(0.85 if ch != "?" else 0.2)

    # Resolve capital markers
    resolved: List[str] = []
    cap_next = False
    for c in out_chars:
        if c == "\x01":
            cap_next = True
            continue
        if cap_next and c.isalpha():
            resolved.append(c.upper())
        else:
            resolved.append(c)
        cap_next = False
    text = "".join(resolved).strip()
    conf = float(np.mean(confidences)) if confidences else 0.0
    return text, conf


def recognize_braille(image_bytes: bytes) -> CVResult:
    bgr = _decode_image(image_bytes)
    dots, _mask = _detect_dots(bgr)
    if len(dots) < 3:
        return CVResult(text="", confidence=0.0, dot_count=len(dots), cell_count=0,
                         notes="Too few dots detected.")
    dx, dy, cell_pitch = _median_pitch(dots)
    if dx <= 0 or dy <= 0:
        return CVResult(text="", confidence=0.0, dot_count=len(dots), cell_count=0,
                         notes="Could not estimate cell geometry.")
    row_lines = _cluster_rows(dots, dy)
    text_lines = _group_cell_rows(row_lines, dy)

    out_texts: List[str] = []
    confs: List[float] = []
    cells_total = 0
    for line in text_lines:
        text, conf = _decode_text_line(line, dx, dy, cell_pitch)
        if text:
            out_texts.append(text)
            confs.append(conf)
            cells_total += len(text)

    text = "\n".join(out_texts).strip()
    overall_conf = float(np.mean(confs)) if confs else 0.0
    unknown_ratio = text.count("?") / max(1, len(text.replace(" ", "")))
    if unknown_ratio > 0.0:
        overall_conf *= max(0.0, 1.0 - unknown_ratio * 1.5)

    return CVResult(
        text=text,
        confidence=round(overall_conf, 3),
        dot_count=len(dots),
        cell_count=cells_total,
        notes=f"dx={dx:.1f}, dy={dy:.1f}, cell_pitch={cell_pitch:.1f}, lines={len(text_lines)}",
    )
