"""Deterministic layout analysis for production-line screenshots.

The analyser looks for machine blocks and arrows in a GTNH production-line
diagram and reports layout problems that make the picture hard to read:
overlapping/stacked blocks, arrows crossing blocks, crossing arrows and
dangling arrows.

Everything here is classical CV (OpenCV) plus geometry.  No model, no GPU and
no network are involved, so results are reproducible and testable offline.
When the detector cannot find enough structure it returns ``status="unknown"``
instead of guessing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from src.perception._cv import require_cv2

__all__ = [
    "ArrowSegment",
    "Block",
    "LayoutConfig",
    "LayoutIssue",
    "LineLayoutReport",
    "analyze_line_layout",
]


@dataclass(frozen=True)
class LayoutConfig:
    """Thresholds, all documented so tuning is explicit."""

    max_width: int = 1600
    min_block_area_ratio: float = 0.004
    max_block_area_ratio: float = 0.55
    min_rectangularity: float = 0.55
    min_arrow_length: int = 24
    duplicate_iou: float = 0.55
    overlap_ratio: float = 0.15
    touching_gap: int = 3
    arrow_inside_ratio: float = 0.3
    arrow_endpoint_tolerance: int = 14
    head_search_radius: int = 26


@dataclass(frozen=True)
class Block:
    id: str
    bbox: tuple[int, int, int, int]
    area: int
    rectangularity: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArrowSegment:
    id: str
    tail: tuple[int, int]
    head: tuple[int, int]
    head_found: bool
    length: float
    angle_deg: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LayoutIssue:
    kind: str
    severity: str
    message: str
    blocks: tuple[str, ...] = ()
    arrows: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LineLayoutReport:
    status: str
    width: int
    height: int
    blocks: tuple[Block, ...]
    arrows: tuple[ArrowSegment, ...]
    issues: tuple[LayoutIssue, ...]
    summary: tuple[str, ...]

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "width": self.width,
            "height": self.height,
            "blocks": [block.as_dict() for block in self.blocks],
            "arrows": [arrow.as_dict() for arrow in self.arrows],
            "issues": [issue.as_dict() for issue in self.issues],
            "summary": list(self.summary),
        }

    def to_prompt_block(self) -> str:
        """Compact Chinese digest for the advisor prompt."""

        lines = [
            "【产线截图识别】",
            f"识别到机器方块 {len(self.blocks)} 个、箭头 {len(self.arrows)} 条。",
        ]
        if self.status == "unknown":
            lines.append("未能可靠识别产线结构，不要据此推断产线内容。")
            return "\n".join(lines)
        if not self.issues:
            lines.append("未发现明显的重叠、堆叠或箭头交叉问题。")
        else:
            lines.append("检测到的排版问题：")
            for issue in self.issues:
                lines.append(f"- [{issue.severity}] {issue.message}")
        lines.append("以上结论仅来自图像几何分析，不代表产线可以正常运行。")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------


def _load_rgb(source: str | Path | Image.Image, cfg: LayoutConfig) -> np.ndarray:
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    if image.width > cfg.max_width:
        ratio = cfg.max_width / image.width
        image = image.resize(
            (cfg.max_width, max(1, round(image.height * ratio))),
            Image.Resampling.BILINEAR,
        )
    return np.asarray(image, dtype=np.uint8)


def _box_area(box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    width = max(0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0, min(ay2, by2) - max(ay1, by1))
    return width * height


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter = _intersection(a, b)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union else 0.0


def _box_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(bx1 - ax2, ax1 - bx2, 0)
    dy = max(by1 - ay2, ay1 - by2, 0)
    return max(dx, dy)


def _point_in_box(
    point: tuple[float, float],
    box: tuple[int, int, int, int],
    margin: int = 0,
) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 + margin <= x <= x2 - margin and y1 + margin <= y <= y2 - margin


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _point_box_distance(
    point: tuple[float, float], box: tuple[int, int, int, int]
) -> float:
    x, y = point
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return float(np.hypot(dx, dy))


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


def _detect_blocks(
    rgb: np.ndarray, cfg: LayoutConfig
) -> list[tuple[int, int, int, int, float]]:
    cv2 = require_cv2()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    total = rgb.shape[0] * rgb.shape[1]
    found: list[tuple[int, int, int, int, float]] = []
    for index, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue
        ratio = area / total
        if ratio < cfg.min_block_area_ratio or ratio > cfg.max_block_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 24 or h < 24:
            continue
        rectangularity = area / float(w * h)
        if rectangularity < cfg.min_rectangularity:
            continue
        found.append((x, y, x + w, y + h, rectangularity))

    # Nested contours (outer border + inner fill) collapse to the larger box.
    found.sort(key=lambda item: -_box_area(item[:4]))
    kept: list[tuple[int, int, int, int, float]] = []
    for candidate in found:
        if any(_iou(candidate[:4], other[:4]) >= 0.7 for other in kept):
            continue
        kept.append(candidate)

    # Two overlapping boxes produce a merged "union" outline around them.
    # Drop containers that enclose at least two other candidates.
    filtered: list[tuple[int, int, int, int, float]] = []
    for candidate in kept:
        box = candidate[:4]
        contained = [
            other
            for other in kept
            if other is not candidate
            and _intersection(box, other[:4]) / max(1, _box_area(other[:4])) >= 0.9
            and _box_area(other[:4]) < _box_area(box) * 0.9
        ]
        if len(contained) >= 2:
            continue
        filtered.append(candidate)
    kept = filtered

    # An arrow drawn across a block splits its interior into two contours.
    # Re-join aligned halves separated by only a few pixels.
    merged_parts: list[tuple[int, int, int, int, float]] = []
    for candidate in kept:
        combined = False
        for index, other in enumerate(merged_parts):
            if _should_merge_split(candidate[:4], other[:4]):
                x1 = min(candidate[0], other[0])
                y1 = min(candidate[1], other[1])
                x2 = max(candidate[2], other[2])
                y2 = max(candidate[3], other[3])
                merged_parts[index] = (
                    x1,
                    y1,
                    x2,
                    y2,
                    max(candidate[4], other[4]),
                )
                combined = True
                break
        if not combined:
            merged_parts.append(candidate)
    kept = merged_parts
    kept.sort(key=lambda item: (item[1], item[0]))
    return kept


def _should_merge_split(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    max_gap: int = 6,
    min_alignment: float = 0.85,
) -> bool:
    if _intersection(first, second) > 0:
        return False
    if _box_gap(first, second) > max_gap:
        return False
    first_w = first[2] - first[0]
    second_w = second[2] - second[0]
    first_h = first[3] - first[1]
    second_h = second[3] - second[1]
    x_overlap = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    y_overlap = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    vertical_split = (
        x_overlap / max(1, min(first_w, second_w)) >= min_alignment
        and first_w and second_w
    )
    horizontal_split = (
        y_overlap / max(1, min(first_h, second_h)) >= min_alignment
        and first_h and second_h
    )
    return bool(vertical_split or horizontal_split)


def _segment_angle(seg: Sequence[float]) -> float:
    return float(np.degrees(np.arctan2(seg[3] - seg[1], seg[2] - seg[0])) % 180.0)


def _angle_diff(first: float, second: float) -> float:
    diff = abs(first - second) % 180.0
    return min(diff, 180.0 - diff)


def _cluster_axis(
    cluster: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (centroid, unit direction) for a group of near-collinear segments."""

    points = [
        (float(seg[0]), float(seg[1])) for seg in cluster
    ] + [(float(seg[2]), float(seg[3])) for seg in cluster]
    cx = sum(point[0] for point in points) / len(points)
    cy = sum(point[1] for point in points) / len(points)
    ux = sum(np.cos(np.radians(_segment_angle(seg))) for seg in cluster)
    uy = sum(np.sin(np.radians(_segment_angle(seg))) for seg in cluster)
    norm = float(np.hypot(ux, uy)) or 1.0
    return (cx, cy), (ux / norm, uy / norm)


def _point_axis_distance(
    point: Sequence[float], centroid: tuple[float, float], direction: tuple[float, float]
) -> float:
    return abs(
        (point[0] - centroid[0]) * direction[1]
        - (point[1] - centroid[1]) * direction[0]
    )


def _projection_gap(
    seg: Sequence[float],
    cluster: Sequence[Sequence[float]],
    centroid: tuple[float, float],
    direction: tuple[float, float],
) -> float:
    def project(point: Sequence[float]) -> float:
        return (point[0] - centroid[0]) * direction[0] + (
            point[1] - centroid[1]
        ) * direction[1]

    cluster_values = [
        project(point)
        for seg2 in cluster
        for point in ((seg2[0], seg2[1]), (seg2[2], seg2[3]))
    ]
    cluster_lo = min(cluster_values)
    cluster_hi = max(cluster_values)
    segment_lo, segment_hi = sorted(
        (project((seg[0], seg[1])), project((seg[2], seg[3])))
    )
    if segment_hi < cluster_lo:
        return cluster_lo - segment_hi
    if cluster_hi < segment_lo:
        return segment_lo - cluster_hi
    return 0.0


def _extreme_segment(cluster: Sequence[Sequence[float]]) -> tuple[tuple[float, float], tuple[float, float]]:
    centroid, direction = _cluster_axis(cluster)
    points = [
        (float(seg[0]), float(seg[1])) for seg in cluster
    ] + [(float(seg[2]), float(seg[3])) for seg in cluster]
    projected = [
        (
            (point[0] - centroid[0]) * direction[0]
            + (point[1] - centroid[1]) * direction[1],
            point,
        )
        for point in points
    ]
    low = min(projected, key=lambda item: item[0])[1]
    high = max(projected, key=lambda item: item[0])[1]
    return low, high


def _point_line_distance(
    point: Sequence[float],
    start: Sequence[float],
    end: Sequence[float],
) -> float:
    vx, vy = end[0] - start[0], end[1] - start[1]
    norm = float(np.hypot(vx, vy))
    if norm == 0:
        return _distance((point[0], point[1]), (start[0], start[1]))
    return abs(
        vy * point[0]
        - vx * point[1]
        + end[0] * start[1]
        - end[1] * start[0]
    ) / norm


def _segments_same_line(
    first: tuple[tuple[float, float], tuple[float, float]],
    second: tuple[tuple[float, float], tuple[float, float]],
) -> bool:
    angle_first = _segment_angle((first[0][0], first[0][1], first[1][0], first[1][1]))
    angle_second = _segment_angle((second[0][0], second[0][1], second[1][0], second[1][1]))
    if _angle_diff(angle_first, angle_second) > 6.0:
        return False
    if max(
        _point_line_distance(point, second[0], second[1]) for point in first
    ) > 10.0:
        return False
    # Projections must overlap (touching counts as overlap).
    ux, uy = second[1][0] - second[0][0], second[1][1] - second[0][1]
    norm = float(np.hypot(ux, uy)) or 1.0
    ux, uy = ux / norm, uy / norm

    def project(point: Sequence[float]) -> float:
        return (point[0] - second[0][0]) * ux + (point[1] - second[0][1]) * uy

    first_values = sorted(project(point) for point in first)
    second_values = sorted(project(point) for point in second)
    return first_values[0] <= second_values[1] and second_values[0] <= first_values[1]


def _consolidate_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Join leftover fragments that the greedy clustering split apart."""

    changed = True
    while changed:
        changed = False
        result: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for segment in segments:
            for index, other in enumerate(result):
                if _segments_same_line(segment, other):
                    result[index] = _extreme_segment(
                        [
                            (segment[0][0], segment[0][1], segment[1][0], segment[1][1]),
                            (other[0][0], other[0][1], other[1][0], other[1][1]),
                        ]
                    )
                    changed = True
                    break
            else:
                result.append(segment)
        segments = result
    return segments


def _merge_collinear(
    segments: list[tuple[int, int, int, int]]
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Cluster parallel segments that belong to the same physical line."""

    clusters: list[list[tuple[int, int, int, int]]] = []
    for seg in segments:
        placed = False
        for cluster in clusters:
            angle = _segment_angle(cluster[0])
            if _angle_diff(_segment_angle(seg), angle) > 6.0:
                continue
            centroid, direction = _cluster_axis(cluster)
            distance = max(
                _point_axis_distance((seg[0], seg[1]), centroid, direction),
                _point_axis_distance((seg[2], seg[3]), centroid, direction),
            )
            if distance > 10.0:
                continue
            if _projection_gap(seg, cluster, centroid, direction) > 60.0:
                continue
            cluster.append(seg)
            placed = True
            break
        if not placed:
            clusters.append([seg])
    return [_extreme_segment(cluster) for cluster in clusters]


def _find_arrow_heads(
    rgb: np.ndarray,
) -> list[tuple[float, float]]:
    cv2 = require_cv2()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    # Opening removes thin shafts but keeps the wider triangular head.
    opened = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    count, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
    heads: list[tuple[float, float]] = []
    for index in range(1, count):
        _, _, width, height, area = (int(v) for v in stats[index])
        if not 80 <= area <= 5000:
            continue
        if width > 80 or height > 80:
            continue
        heads.append((float(centroids[index][0]), float(centroids[index][1])))
    return heads


def _detect_arrows(
    rgb: np.ndarray,
    blocks: Sequence[tuple[int, int, int, int, float]],
    cfg: LayoutConfig,
) -> list[ArrowSegment]:
    cv2 = require_cv2()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)
    edges = cv2.Canny(gray, 50, 150)

    # Erase the border ring of every block so box outlines do not become
    # "arrows".  Interiors stay intact: an arrow drawn across a block should
    # still be visible there.
    band = 5
    height, width = edges.shape[:2]
    for bx1, by1, bx2, by2, _ in blocks:
        x1, x2 = max(0, bx1 - band), min(width, bx2 + band)
        y1, y2 = max(0, by1 - band), min(height, by2 + band)
        edges[max(0, by1 - band) : by1 + band + 1, x1:x2] = 0
        edges[by2 - band : by2 + band + 1, x1:x2] = 0
        edges[y1:y2, max(0, bx1 - band) : bx1 + band + 1] = 0
        edges[y1:y2, bx2 - band : bx2 + band + 1] = 0

    raw = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=25,
        minLineLength=cfg.min_arrow_length,
        maxLineGap=10,
    )
    if raw is None:
        return []
    segments: list[tuple[int, int, int, int]] = []
    for line in np.asarray(raw).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in line)
        if _distance((x1, y1), (x2, y2)) < cfg.min_arrow_length:
            continue
        segments.append((x1, y1, x2, y2))

    heads = _find_arrow_heads(rgb)
    merged = _consolidate_segments(_merge_collinear(segments))

    arrows: list[ArrowSegment] = []
    for start, end in merged:
        if _distance(start, end) < cfg.min_arrow_length:
            continue
        head_at_end = any(
            _distance(end, head) <= cfg.head_search_radius for head in heads
        )
        head_at_start = any(
            _distance(start, head) <= cfg.head_search_radius for head in heads
        )
        if head_at_end and not head_at_start:
            tail, head, found = start, end, True
        elif head_at_start and not head_at_end:
            tail, head, found = end, start, True
        else:
            tail, head, found = start, end, False
        length = _distance(tail, head)
        angle = float(
            np.degrees(np.arctan2(head[1] - tail[1], head[0] - tail[0])) % 360.0
        )
        arrows.append(
            ArrowSegment(
                id="",
                tail=(round(tail[0]), round(tail[1])),
                head=(round(head[0]), round(head[1])),
                head_found=found,
                length=round(length, 2),
                angle_deg=round(angle, 2),
            )
        )
    arrows.sort(key=lambda arrow: (arrow.tail[1], arrow.tail[0]))
    return [
        ArrowSegment(
            id=f"a{index}",
            tail=arrow.tail,
            head=arrow.head,
            head_found=arrow.head_found,
            length=arrow.length,
            angle_deg=arrow.angle_deg,
        )
        for index, arrow in enumerate(arrows, start=1)
    ]


# ---------------------------------------------------------------------------
# issue detection
# ---------------------------------------------------------------------------


def _segment_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def _near_endpoint(
    point: tuple[float, float],
    arrow: ArrowSegment,
    tolerance: float = 8.0,
) -> bool:
    return (
        _distance(point, arrow.tail) <= tolerance
        or _distance(point, arrow.head) <= tolerance
    )


def _find_issues(
    blocks: Sequence[Block],
    arrows: Sequence[ArrowSegment],
    cfg: LayoutConfig,
) -> list[LayoutIssue]:
    issues: list[LayoutIssue] = []

    for i, first in enumerate(blocks):
        for second in blocks[i + 1 :]:
            iou = _iou(first.bbox, second.bbox)
            inter = _intersection(first.bbox, second.bbox)
            smaller = min(_box_area(first.bbox), _box_area(second.bbox))
            if iou >= cfg.duplicate_iou:
                issues.append(
                    LayoutIssue(
                        "duplicate_block",
                        "error",
                        f"方块 {first.id} 与 {second.id} 几乎完全重合，疑似重复堆叠。",
                        blocks=(first.id, second.id),
                    )
                )
            elif smaller and inter / smaller >= cfg.overlap_ratio:
                issues.append(
                    LayoutIssue(
                        "overlap",
                        "error",
                        f"方块 {first.id} 与 {second.id} 重叠，可能互相遮挡。",
                        blocks=(first.id, second.id),
                    )
                )
            elif _box_gap(first.bbox, second.bbox) <= cfg.touching_gap:
                issues.append(
                    LayoutIssue(
                        "touching",
                        "warning",
                        f"方块 {first.id} 与 {second.id} 紧贴，边界不易区分。",
                        blocks=(first.id, second.id),
                    )
                )

    for arrow in arrows:
        samples = [
            (
                arrow.tail[0] + (arrow.head[0] - arrow.tail[0]) * step / 20,
                arrow.tail[1] + (arrow.head[1] - arrow.tail[1]) * step / 20,
            )
            for step in range(21)
        ]
        for block in blocks:
            if _point_in_box(arrow.tail, block.bbox, 6) or _point_in_box(
                arrow.head, block.bbox, 6
            ):
                continue
            inside = sum(
                1 for point in samples if _point_in_box(point, block.bbox, 3)
            )
            if inside / len(samples) >= cfg.arrow_inside_ratio:
                issues.append(
                    LayoutIssue(
                        "arrow_through_block",
                        "error",
                        f"箭头 {arrow.id} 穿过方块 {block.id}，连线被遮挡。",
                        blocks=(block.id,),
                        arrows=(arrow.id,),
                    )
                )
                break

    for i, first in enumerate(arrows):
        for second in arrows[i + 1 :]:
            crossing = _segment_intersection(
                first.tail, first.head, second.tail, second.head
            )
            if crossing is None or _near_endpoint(crossing, first) or _near_endpoint(
                crossing, second
            ):
                continue
            issues.append(
                LayoutIssue(
                    "arrow_crossing",
                    "warning",
                    f"箭头 {first.id} 与 {second.id} 交叉，走向容易看错。",
                    arrows=(first.id, second.id),
                )
            )

    for arrow in arrows:
        for point, label in ((arrow.tail, "起点"), (arrow.head, "终点")):
            if any(_point_in_box(point, block.bbox, -2) for block in blocks):
                continue
            nearest = min(
                (_point_box_distance(point, block.bbox) for block in blocks),
                default=float("inf"),
            )
            if nearest > cfg.arrow_endpoint_tolerance * 3.5:
                issues.append(
                    LayoutIssue(
                        "dangling_arrow",
                        "warning",
                        f"箭头 {arrow.id} 的{label}没有连接到任何机器方块。",
                        arrows=(arrow.id,),
                    )
                )
                break

    if not arrows and len(blocks) >= 2:
        issues.append(
            LayoutIssue(
                "missing_arrow",
                "warning",
                "识别到多个方块但没有箭头，产线连接关系不明确。",
            )
        )

    return issues


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def analyze_line_layout(
    source: str | Path | Image.Image,
    config: LayoutConfig | None = None,
) -> LineLayoutReport:
    """Analyse one screenshot and return blocks, arrows and layout issues."""

    cfg = config or LayoutConfig()
    rgb = _load_rgb(source, cfg)
    height, width = rgb.shape[:2]

    raw_blocks = _detect_blocks(rgb, cfg)
    blocks = tuple(
        Block(
            id=f"b{index}",
            bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
            area=int((box[2] - box[0]) * (box[3] - box[1])),
            rectangularity=round(float(box[4]), 3),
        )
        for index, box in enumerate(raw_blocks, start=1)
    )
    arrows = tuple(_detect_arrows(rgb, raw_blocks, cfg))
    issues = tuple(_find_issues(blocks, arrows, cfg))

    if not blocks:
        status = "unknown"
        summary = ("未识别到稳定的机器方块，无法判断产线排版。",)
    else:
        status = "issues" if issues else "ok"
        summary_lines = [f"识别到 {len(blocks)} 个机器方块、{len(arrows)} 条箭头。"]
        if not any(issue.severity == "error" for issue in issues) and issues:
            summary_lines.append("只有提示级问题，未发现明显遮挡。")
        elif issues:
            summary_lines.append(
                f"发现 {sum(1 for i in issues if i.severity == 'error')} 个错误、"
                f"{sum(1 for i in issues if i.severity == 'warning')} 个提示。"
            )
        else:
            summary_lines.append("未发现重叠、堆叠或箭头交叉问题。")
        summary = tuple(summary_lines)

    return LineLayoutReport(
        status=status,
        width=width,
        height=height,
        blocks=blocks,
        arrows=arrows,
        issues=issues,
        summary=summary,
    )
