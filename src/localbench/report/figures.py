"""README に載せる図（横棒グラフと散布図）を SVG の文字列で作る。描画の依存を増やさないよう SVG を直接書く。

GitHub の README では SVG が画像として表示され、ホバーなどの操作は効かないので、値は図の中に文字で書く。
入出力を持たない計算だけの処理。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

# 図の配色。系列は1つだけなので青1色にし、文字は系列の色を使わず文字用の色にする
_SURFACE = "#ffffff"
_SERIES = "#257de0"
_TEXT = "#191919"
_TEXT_SUB = "#666666"
_GRID = "#e6e6e6"
_AXIS = "#bdbdbd"
_FONT = "-apple-system, 'Hiragino Sans', 'Noto Sans CJK JP', 'Yu Gothic', 'Segoe UI', sans-serif"

# 図の外側の余白と、題名・副題・描画領域の上端の縦位置（px）
_PAD = 20
_TITLE_Y = 30
_SUBTITLE_Y = 52
_PLOT_TOP = 76


# 横棒グラフの1本。value_text は棒の先に書く値
@dataclass(frozen=True)
class Bar:
    label: str
    value: float
    value_text: str


# 散布図の1点。ラベルは点の横に直接書く
@dataclass(frozen=True)
class Point:
    label: str
    x: float
    y: float


def text_width(text: str, size: float) -> float:
    """文字の幅を見積もる。SVG では描くまで幅が分からないので、和文は1文字 1em、それ以外は 0.66em とみなす。

    実際より狭く見積もるとラベルが点や棒に重なるので、欧文は広めにとる。
    """
    return sum(size if ord(ch) >= 0x2E80 else 0.66 * size for ch in text)


def _nice_step(span: float, n_ticks: int) -> float:
    """目盛りの間隔を、1・2・2.5・5 の10のべき乗倍のきりのよい値にする。"""
    raw_step = span / n_ticks
    magnitude = 10 ** math.floor(math.log10(raw_step))
    return next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw_step)


def nice_max(value: float, n_ticks: int = 4) -> tuple[float, float]:
    """0 から始まる軸の上限と目盛りの間隔を、きりのよい値で返す。棒グラフは長さで値を表すので 0 から始める。"""
    step = _nice_step(value, n_ticks)
    return step * math.ceil(value / step), step


def nice_range(
    low: float, high: float, *, floor: float, ceiling: float, n_ticks: int = 4
) -> tuple[float, float, float]:
    """散布図の軸の範囲（下限、上限、目盛りの間隔）を返す。

    散布図は位置で値を表すので 0 から始めず、点の範囲の前後に少し余白をとって、floor と ceiling の間に収める。
    """
    pad = max(high - low, 1e-9) * 0.12
    step = _nice_step(high - low + 2 * pad, n_ticks)
    lo = max(floor, step * math.floor((low - pad) / step))
    hi = min(ceiling, step * math.ceil((high + pad) / step))
    return lo, hi, step


def _text(
    x: float, y: float, body: str, *, size: int = 13, fill: str = _TEXT, anchor: str = "start", bold: bool = False
) -> str:
    """SVG の文字要素を作る。モデル名などの記号で SVG が壊れないよう、本文はエスケープする。"""
    weight = ' font-weight="600"' if bold else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{weight}>'
        f"{escape(body)}</text>"
    )


def _frame(width: float, height: float, title: str, subtitle: str, body: list[str]) -> str:
    """題名と副題を付けた SVG 全体を組み立てる。棒グラフと散布図で共通の外枠になる。"""
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="{_FONT}">',
            f"<title>{escape(title)}</title>",
            f'<rect width="100%" height="100%" fill="{_SURFACE}"/>',
            _text(_PAD, _TITLE_Y, title, size=17, bold=True),
            _text(_PAD, _SUBTITLE_Y, subtitle, size=12, fill=_TEXT_SUB),
            *body,
            "</svg>",
            "",
        ]
    )


def _bar_path(x0: float, y: float, width: float, height: float, radius: float = 4) -> str:
    """横棒1本の図形を作る。棒の先（右端）だけを丸め、基準線の側は角のままにする。"""
    r = min(radius, width, height / 2)
    return (
        f'<path d="M{x0:.1f},{y:.1f} h{width - r:.1f} a{r},{r} 0 0 1 {r},{r} v{height - 2 * r:.1f} '
        f'a{r},{r} 0 0 1 {-r},{r} h{-(width - r):.1f} z" fill="{_SERIES}"/>'
    )


def bar_chart(
    title: str,
    subtitle: str,
    bars: Sequence[Bar],
    *,
    axis_max: float | None = None,
    unit: str = "",
    width: float = 520,
) -> str:
    """値の大きい順に並べた横棒グラフを作る。左にモデル名、棒の先に値を書き、下に目盛りを置く。

    既定の幅は、README で2枚を横に並べても文字が読める大きさにしてある。
    """
    bars = sorted(bars, key=lambda b: b.value, reverse=True)
    bar_h, pitch = 18, 30
    label_w = max((text_width(b.label, 12) for b in bars), default=0)
    x0 = _PAD + label_w + 14
    value_room = max((text_width(b.value_text, 12) for b in bars), default=0) + 12
    plot_w = width - x0 - _PAD - value_room
    top, step = nice_max(max((b.value for b in bars), default=1)) if axis_max is None else (axis_max, axis_max / 4)
    plot_h = pitch * len(bars)
    body = []
    # 目盛りの縦線は控えめな色にし、0 の基準線だけ少し濃くする
    for i in range(round(top / step) + 1):
        tick = i * step
        x = x0 + plot_w * tick / top
        body.append(
            f'<line x1="{x:.1f}" y1="{_PLOT_TOP - 6}" x2="{x:.1f}" y2="{_PLOT_TOP + plot_h:.1f}" '
            f'stroke="{_AXIS if i == 0 else _GRID}" stroke-width="1"/>'
        )
        body.append(_text(x, _PLOT_TOP + plot_h + 18, f"{tick:g}{unit}", size=11, fill=_TEXT_SUB, anchor="middle"))
    for i, b in enumerate(bars):
        y = _PLOT_TOP + i * pitch + (pitch - bar_h) / 2
        bar_w = max(plot_w * b.value / top, 1)
        body.append(_text(x0 - 10, y + bar_h - 4, b.label, size=12, anchor="end"))
        body.append(_bar_path(x0, y, bar_w, bar_h))
        body.append(_text(x0 + bar_w + 6, y + bar_h - 4, b.value_text, size=12, bold=True))
    return _frame(width, _PLOT_TOP + plot_h + 34, title, subtitle, body)


def _overlaps(box: tuple[float, float, float, float], placed: Sequence[tuple[float, float, float, float]]) -> bool:
    """矩形 (x, y, 幅, 高さ) が、置き済みの矩形のどれかと重なるかを返す。散布図のラベルの配置に使う。"""
    x, y, w, h = box
    return any(x < px + pw and px < x + w and y < py + ph and py < y + h for px, py, pw, ph in placed)


def scatter_chart(
    title: str,
    subtitle: str,
    points: Sequence[Point],
    *,
    x_label: str,
    y_label: str,
    y_bounds: tuple[float, float],
    y_unit: str = "",
    width: float = 760,
) -> str:
    """散布図を作る。ラベルは点の右か左に置き、重なるときは上下へずらして点と細い線で結ぶ。

    y_bounds は縦軸がとりうる値の範囲（合格率なら 0〜100）。軸はその中で点の範囲に合わせて決める。
    """
    left, right, bottom = 64, 24, 56
    height = 440
    plot_w = width - left - right
    plot_h = height - _PLOT_TOP - bottom
    xs = [p.x for p in points] or [0.0, 1.0]
    ys = [p.y for p in points] or list(y_bounds)
    x_lo, x_hi, x_step = nice_range(min(xs), max(xs), floor=0.0, ceiling=math.inf)
    y_lo, y_hi, y_step = nice_range(min(ys), max(ys), floor=y_bounds[0], ceiling=y_bounds[1])

    def px(value: float) -> float:
        """データの x の値を、図の中の横位置へ変換する。"""
        return left + plot_w * (value - x_lo) / (x_hi - x_lo)

    def py(value: float) -> float:
        """データの y の値を、図の中の縦位置へ変換する。SVG は下向きが正なので上下を反転する。"""
        return _PLOT_TOP + plot_h * (1 - (value - y_lo) / (y_hi - y_lo))

    body = []
    for i in range(round((x_hi - x_lo) / x_step) + 1):
        tick = x_lo + i * x_step
        x = px(tick)
        body.append(
            f'<line x1="{x:.1f}" y1="{_PLOT_TOP}" x2="{x:.1f}" y2="{_PLOT_TOP + plot_h}" '
            f'stroke="{_AXIS if i == 0 else _GRID}" stroke-width="1"/>'
        )
        body.append(_text(x, _PLOT_TOP + plot_h + 18, f"{tick:g}", size=11, fill=_TEXT_SUB, anchor="middle"))
    for i in range(round((y_hi - y_lo) / y_step) + 1):
        tick = y_lo + i * y_step
        y = py(tick)
        body.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="{_AXIS if i == 0 else _GRID}" stroke-width="1"/>'
        )
        body.append(_text(left - 8, y + 4, f"{tick:g}{y_unit}", size=11, fill=_TEXT_SUB, anchor="end"))
    body.append(_text(left + plot_w / 2, height - 14, x_label, size=12, fill=_TEXT_SUB, anchor="middle"))
    body.append(
        f'<text transform="translate(18 {_PLOT_TOP + plot_h / 2:.1f}) rotate(-90)" font-size="12" '
        f'fill="{_TEXT_SUB}" text-anchor="middle">{escape(y_label)}</text>'
    )

    # 点の位置もラベルが避ける対象に入れる。点はラベルの線の上に重ねるので最後に描く
    radius = 5
    placed = [(px(p.x) - radius, py(p.y) - radius, 2 * radius, 2 * radius) for p in points]
    labels = []
    for p in sorted(points, key=lambda q: -q.y):
        cx, cy = px(p.x), py(p.y)
        w, h = text_width(p.label, 12), 14
        # 点の右、左の順に、上下へ半行ずつ離れた位置を試す
        candidates = [(x, cy - h / 2 + dy, dy) for dy in (0, 14, -14, 28, -28) for x in (cx + 9, cx - 9 - w)]
        inside = [c for c in candidates if left <= c[0] and c[0] + w <= left + plot_w] or candidates
        bx, by, dy = next((c for c in inside if not _overlaps((c[0], c[1], w, h), placed)), inside[0])
        placed.append((bx, by, w, h))
        if dy:
            # ずらしたラベルは、どの点のものか分かるよう、ラベルの端の中央と点を線で結ぶ
            edge = bx if bx > cx else bx + w
            labels.append(
                f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{edge:.1f}" y2="{by + h / 2:.1f}" '
                f'stroke="{_AXIS}" stroke-width="1"/>'
            )
        labels.append(_text(bx, by + h - 3, p.label, size=12))
    body.extend(labels)
    body.extend(
        f'<circle cx="{px(p.x):.1f}" cy="{py(p.y):.1f}" r="{radius}" fill="{_SERIES}" '
        f'stroke="{_SURFACE}" stroke-width="2"/>'
        for p in points
    )
    return _frame(width, height, title, subtitle, body)
