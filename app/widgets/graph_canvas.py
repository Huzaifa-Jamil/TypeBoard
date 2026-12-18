"""Custom Tkinter Canvas renderer for the TypeBoard knowledge graph.

No NetworkX or Graphviz is used: the real :class:`expert_system.KnowledgeGraph`
and its layered layout are drawn directly as Tk Canvas items.  The widget
supports scrolling, zooming, fit-to-view, node selection, and reasoning-path
highlighting.
"""

from __future__ import annotations

import math
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from typing import Any, Callable, Iterable, Sequence

from app.theme import COLORS, ui_font

__all__ = ["GraphCanvas", "NODE_STYLES", "NODE_SHAPES"]

SelectCallback = Callable[[str | None], None]

# Node type -> (shape, fill, outline, text colour)
NODE_STYLES: dict[str, dict[str, str]] = {
    "input": {"shape": "parallelogram", "fill": "#DBEAFE", "outline": "#2563EB", "text": "#1E3A8A"},
    "normalization": {"shape": "rect", "fill": "#E0F2FE", "outline": "#0284C7", "text": "#0C4A6E"},
    "term": {"shape": "roundrect", "fill": "#F1F5F9", "outline": "#64748B", "text": "#0F172A"},
    "category": {"shape": "hexagon", "fill": "#EDE9FE", "outline": "#7C3AED", "text": "#3B0764"},
    "rule": {"shape": "chamfer", "fill": "#FEF3C7", "outline": "#D97706", "text": "#78350F"},
    "inference": {"shape": "stadium", "fill": "#CCFBF1", "outline": "#0D9488", "text": "#134E4A"},
    "decision": {"shape": "oval", "fill": "#E2E8F0", "outline": "#475569", "text": "#0F172A"},
}

DECISION_COLORS: dict[str, tuple[str, str, str]] = {
    "ALLOW": ("#DCFCE7", "#16A34A", "#14532D"),
    "WARN": ("#FEF9C3", "#CA8A04", "#713F12"),
    "BLOCK": ("#FEE2E2", "#DC2626", "#7F1D1D"),
}

NODE_SHAPES: tuple[str, ...] = ("parallelogram", "rect", "roundrect", "hexagon", "chamfer", "stadium", "oval")

EDGE_COLOR = "#B6C2D4"
EDGE_SELECTED = "#64748B"
HIGHLIGHT_COLOR = "#EA580C"
HIGHLIGHT_FILL = "#FFF7ED"
SELECT_RING = "#2563EB"
STAR_COLOR = "#B45309"

MIN_SCALE = 0.06
MAX_SCALE = 2.6
PADDING = 24.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _shape_points(shape: str, x1: float, y1: float, x2: float, y2: float) -> list[float]:
    """Return polygon points for a node shape inside the given box."""
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    cut_x = min(w * 0.12, h * 0.55)
    if shape == "parallelogram":
        sl = min(w * 0.08, h * 0.55)
        return [x1 + sl, y1, x2, y1, x2 - sl, y2, x1, y2]
    if shape == "hexagon":
        cx = min(w * 0.11, h * 0.6)
        return [x1 + cx, y1, x2 - cx, y1, x2, y1 + h / 2, x2 - cx, y2, x1 + cx, y2, x1, y1 + h / 2]
    if shape == "chamfer":
        c = min(cut_x, w * 0.18, h * 0.45)
        return [x1 + c, y1, x2 - c, y1, x2, y1 + c, x2, y2 - c, x2 - c, y2, x1 + c, y2, x1, y2 - c, x1, y1 + c]
    if shape == "roundrect":
        r = min(h * 0.22, w * 0.12)
        return [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
    if shape == "stadium":
        r = min(h / 2.0, w * 0.16)
        if r >= h / 2.0 - 0.5:
            return [
                x1 + h / 2, y1, x2 - h / 2, y1, x2, y1 + h / 4, x2, y1 + h / 2,
                x2, y2 - h / 4, x2 - h / 2, y2, x1 + h / 2, y2, x1, y2 - h / 4,
                x1, y1 + h / 2, x1, y1 + h / 4,
            ]
        return [x1 + r, y1, x2 - r, y1, x2, y1 + r, x2, y2 - r, x2 - r, y2, x1 + r, y2, x1, y2 - r, x1, y1 + r]
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def _draw_node_shape(
    canvas: tk.Canvas,
    shape: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    fill: str,
    outline: str,
    width: float = 1.4,
    tags: Sequence[str] | str = (),
) -> int:
    if shape == "oval":
        return canvas.create_oval(x1, y1, x2, y2, fill=fill, outline=outline, width=width, tags=tags)
    if shape == "roundrect":
        points = _shape_points("roundrect", x1, y1, x2, y2)
        return canvas.create_polygon(points, fill=fill, outline=outline, width=width, smooth=True, splinesteps=12, tags=tags)
    if shape == "stadium":
        points = _shape_points("stadium", x1, y1, x2, y2)
        return canvas.create_polygon(points, fill=fill, outline=outline, width=width, smooth=True, splinesteps=12, tags=tags)
    if shape == "rect":
        return canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=width, tags=tags)
    points = _shape_points(shape, x1, y1, x2, y2)
    return canvas.create_polygon(points, fill=fill, outline=outline, width=width, tags=tags)


class GraphCanvas(ttk.Frame):
    """Scrollable, zoomable Canvas view of a :class:`KnowledgeGraph`."""

    def __init__(self, parent: tk.Misc, on_select: SelectCallback | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("style", "Card.TFrame")
        super().__init__(parent, **kwargs)
        self.on_select = on_select
        self.graph: Any = None
        self.layout: Any = None
        self.positions: dict[str, tuple[float, float]] = {}
        self.node_width = 190.0
        self.node_height = 40.0

        self._min_x = 0.0
        self._min_y = 0.0
        self._content_w = 1.0
        self._content_h = 1.0
        self.scale = 0.3
        self.pad = PADDING
        self._fit_mode = True
        self._pending_fit = True
        self._empty_message = "No knowledge graph is loaded."

        self.highlight_nodes: set[str] = set()
        self.highlight_edges: set[tuple[str, str]] = set()
        self.star_node_ids: set[str] = set()
        self.selected_node: str | None = None

        self.zoom_var = tk.StringVar(value="Zoom: 100%")
        self._redraw_after_id: str | None = None
        self.node_count = 0
        self.edge_count = 0

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # ---- legend strip (not colour-only: shapes + text labels) ----------
        self.legend_frame = ttk.Frame(self, style="Surface.TFrame", padding=(10, 6, 10, 4))
        self.legend_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        self._build_legend(self.legend_frame)

        # ---- canvas + scrollbars ------------------------------------------
        self.canvas = tk.Canvas(
            self,
            background=COLORS["surface"],
            highlightthickness=0,
            borderwidth=0,
            xscrollincrement=8,
            yscrollincrement=8,
            takefocus=True,
        )
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.vscroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.vscroll.grid(row=1, column=1, sticky="ns")
        self.hscroll = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.hscroll.grid(row=2, column=0, sticky="ew")
        self.canvas.configure(xscrollcommand=self.hscroll.set, yscrollcommand=self.vscroll.set)

        self._font_cache: dict[tuple[int, str], tkfont.Font] = {}
        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Shift-MouseWheel>", self._on_shift_mousewheel)
        self.canvas.bind("<Button-4>", lambda e: self._scroll_wheel(-1, False))
        self.canvas.bind("<Button-5>", lambda e: self._scroll_wheel(1, False))
        self.canvas.bind("<Shift-Button-4>", lambda e: self._scroll_wheel(-1, True))
        self.canvas.bind("<Shift-Button-5>", lambda e: self._scroll_wheel(1, True))
        self.canvas.bind("<Key-plus>", lambda e: self.zoom_in())
        self.canvas.bind("<Key-equal>", lambda e: self.zoom_in())
        self.canvas.bind("<Key-minus>", lambda e: self.zoom_out())

        self._show_empty(self._empty_message)

    # ----------------------------------------------------------------- legend
    def _legend_entries(self, present_types: Sequence[str] | None = None) -> list[tuple[str, str]]:
        labels = {
            "input": "Input",
            "normalization": "Normalization",
            "term": "Term / phrase",
            "category": "Category",
            "rule": "IF–THEN rule",
            "inference": "Inference",
            "decision": "Decision (ALLOW / WARN / BLOCK)",
        }
        order = ["input", "normalization", "term", "category", "rule", "inference", "decision"]
        types = [t for t in order if present_types is None or t in present_types]
        entries = [(t, labels.get(t, t.title())) for t in types]
        entries.append(("__highlight__", "Reasoning path (orange + ★ outcome)"))
        return entries

    def _build_legend(self, parent: ttk.Frame) -> None:
        for child in parent.winfo_children():
            child.destroy()
        entries = self._legend_entries()
        columns = 3
        for index, (kind, text) in enumerate(entries):
            row, col = divmod(index, columns)
            cell = ttk.Frame(parent, style="Surface.TFrame")
            cell.grid(row=row, column=col, sticky="w", padx=(0, 12), pady=1)
            swatch = tk.Canvas(cell, width=34, height=18, bg=COLORS["surface"], highlightthickness=0)
            swatch.pack(side="left")
            self._draw_legend_swatch(swatch, kind)
            ttk.Label(cell, text=text, style="Card.TLabel", font=ui_font(8)).pack(side="left", padx=(4, 0))
        for col in range(columns):
            parent.columnconfigure(col, weight=1)

    def _draw_legend_swatch(self, canvas: tk.Canvas, kind: str) -> None:
        if kind == "__highlight__":
            canvas.create_line(3, 13, 22, 5, fill=HIGHLIGHT_COLOR, width=2.4, arrow=tk.LAST, arrowshape=(5, 6, 3))
            canvas.create_text(27, 8, text="★", fill=STAR_COLOR, font=ui_font(9, "bold"))
            return
        if kind == "decision":
            for i, action in enumerate(("ALLOW", "WARN", "BLOCK")):
                fill, outline, _txt = DECISION_COLORS[action]
                canvas.create_oval(2 + i * 11, 4, 11 + i * 11, 14, fill=fill, outline=outline, width=1.2)
            return
        style = NODE_STYLES.get(kind, NODE_STYLES["term"])
        _draw_node_shape(
            canvas,
            style["shape"],
            2,
            3,
            32,
            15,
            fill=style["fill"],
            outline=style["outline"],
            width=1.2,
        )

    # --------------------------------------------------------------- geometry
    def _compute_bounds(self) -> None:
        if not self.positions:
            self._min_x = self._min_y = 0.0
            self._content_w = self._content_h = 1.0
            return
        half_w = self.node_width / 2.0
        half_h = self.node_height / 2.0
        xs = [pos[0] for pos in self.positions.values()]
        ys = [pos[1] for pos in self.positions.values()]
        self._min_x = min(xs) - half_w
        self._min_y = min(ys) - half_h
        max_x = max(xs) + half_w
        max_y = max(ys) + half_h
        self._content_w = max(max_x - self._min_x, 1.0)
        self._content_h = max(max_y - self._min_y, 1.0)

    def _sx(self, world_x: float) -> float:
        return (world_x - self._min_x) * self.scale + self.pad

    def _sy(self, world_y: float) -> float:
        return (world_y - self._min_y) * self.scale + self.pad

    def _dimensions(self) -> tuple[float, float]:
        return (
            self._content_w * self.scale + 2 * self.pad,
            self._content_h * self.scale + 2 * self.pad,
        )

    # -------------------------------------------------------------- graph API
    def set_graph(self, graph: Any, layout: Any = None) -> None:
        """Install a graph + layout and draw it (fit on first valid resize)."""
        self.graph = graph
        self.highlight_nodes = set()
        self.highlight_edges = set()
        self.star_node_ids = set()
        self.selected_node = None
        self.layout = layout
        self.positions = {}

        if graph is None:
            self.node_count = self.edge_count = 0
            self._rebuild_legend([])
            self._show_empty("Knowledge base graph unavailable. Load or restore a valid knowledge base on the Expert System tab.")
            return

        if layout is None or not getattr(layout, "positions", None):
            try:
                layout = graph.layout() if hasattr(graph, "layout") else None
            except Exception:  # pragma: no cover - defensive
                layout = None
        if layout is None or not getattr(layout, "positions", None):
            self.node_count = self.edge_count = 0
            self._show_empty("The knowledge graph has no layout positions to draw.")
            return

        self.layout = layout
        try:
            self.positions = {str(k): (float(v[0]), float(v[1])) for k, v in dict(layout.positions).items()}
        except (TypeError, ValueError, IndexError):
            self.positions = {}
        if not self.positions:
            self._show_empty("The knowledge graph has no positions to draw.")
            return

        self.node_width = float(getattr(layout, "node_width", 190.0) or 190.0)
        self.node_height = float(getattr(layout, "node_height", 40.0) or 40.0)
        try:
            self.node_count = int(graph.node_count)
            self.edge_count = int(graph.edge_count)
        except Exception:
            try:
                self.node_count = len(graph.all_nodes())
                self.edge_count = len(graph.all_edges())
            except Exception:
                self.node_count = len(self.positions)
                self.edge_count = 0
        self._compute_bounds()
        try:
            types = [node.type for node in graph.all_nodes() if node.id in self.positions]
        except Exception:
            types = []
        self._rebuild_legend(types)

        self._fit_mode = True
        self._pending_fit = True
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width > 20 and height > 20:
            self.fit_to_view()
        else:
            vw, vh = self._fallback_viewport()
            self._apply_fit(vw, vh)
            self._redraw()

    def _rebuild_legend(self, present_types: Sequence[str]) -> None:
        # Rebuild only if signature changed to keep redraws light.
        signature = tuple(dict.fromkeys(t for t in present_types if t in NODE_STYLES))
        if getattr(self, "_legend_signature", None) == signature:
            return
        self._legend_signature = signature
        for child in self.legend_frame.winfo_children():
            child.destroy()
        entries = self._legend_entries(signature or None)
        columns = 3
        for index, (kind, text) in enumerate(entries):
            row, col = divmod(index, columns)
            cell = ttk.Frame(self.legend_frame, style="Surface.TFrame")
            cell.grid(row=row, column=col, sticky="w", padx=(0, 12), pady=1)
            swatch = tk.Canvas(cell, width=34, height=18, bg=COLORS["surface"], highlightthickness=0)
            swatch.pack(side="left")
            self._draw_legend_swatch(swatch, kind)
            ttk.Label(cell, text=text, style="Card.TLabel", font=ui_font(8)).pack(side="left", padx=(4, 0))
        for col in range(columns):
            self.legend_frame.columnconfigure(col, weight=1)

    def _fallback_viewport(self) -> tuple[int, int]:
        return 860, 520

    def _show_empty(self, message: str) -> None:
        self._empty_message = message
        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 20 or height <= 20:
            width, height = self._fallback_viewport()
        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.canvas.create_text(
            width / 2.0,
            height / 2.0,
            text=message,
            fill=COLORS["text_muted"],
            font=ui_font(11),
            width=max(240, width - 80),
            justify="center",
            anchor="center",
        )
        self.zoom_var.set("Zoom: —")

    # ------------------------------------------------------------------- view
    def fit_to_view(self) -> None:
        """Scale and position the graph so every node fits in the viewport."""
        if not self.positions:
            return
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 20 or height <= 20:
            width, height = self._fallback_viewport()
            self._pending_fit = True
        else:
            self._pending_fit = False
        self._apply_fit(width, height)
        self._fit_mode = True
        self._redraw()
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)

    def _apply_fit(self, viewport_w: int, viewport_h: int) -> None:
        avail_w = max(viewport_w - 2 * self.pad - 4, 40)
        avail_h = max(viewport_h - 2 * self.pad - 4, 40)
        scale = min(avail_w / self._content_w, avail_h / self._content_h)
        self.scale = _clamp(scale, MIN_SCALE, 1.15)

    def _zoom(self, factor: float) -> None:
        if not self.positions:
            return
        old_scale = self.scale
        new_scale = _clamp(old_scale * factor, MIN_SCALE, MAX_SCALE)
        if abs(new_scale - old_scale) < 1e-6:
            return
        vw = max(self.canvas.winfo_width(), 1)
        vh = max(self.canvas.winfo_height(), 1)
        # World coordinate under the viewport centre.
        center_canvas_x = self.canvas.canvasx(vw / 2.0)
        center_canvas_y = self.canvas.canvasy(vh / 2.0)
        world_x = (center_canvas_x - self.pad) / old_scale + self._min_x
        world_y = (center_canvas_y - self.pad) / old_scale + self._min_y

        self.scale = new_scale
        self._fit_mode = False
        self._pending_fit = False
        self._redraw()

        total_w, total_h = self._dimensions()
        new_cx = (world_x - self._min_x) * new_scale + self.pad
        new_cy = (world_y - self._min_y) * new_scale + self.pad
        if total_w > vw:
            self.canvas.xview_moveto(_clamp((new_cx - vw / 2.0) / total_w, 0.0, 1.0))
        else:
            self.canvas.xview_moveto(0.0)
        if total_h > vh:
            self.canvas.yview_moveto(_clamp((new_cy - vh / 2.0) / total_h, 0.0, 1.0))
        else:
            self.canvas.yview_moveto(0.0)

    def zoom_in(self) -> None:
        """Zoom in around the viewport centre."""
        self._zoom(1.2)

    def zoom_out(self) -> None:
        """Zoom out around the viewport centre."""
        self._zoom(1.0 / 1.2)

    def set_zoom(self, scale: float) -> None:
        if self.scale <= 0:
            return
        self._zoom(float(scale) / self.scale)

    def on_show(self) -> None:
        """Called when the graph tab becomes visible."""
        if not self.positions:
            return
        if self._pending_fit or self._fit_mode:
            self.fit_to_view()
        else:
            self._redraw()

    # ------------------------------------------------------------ highlight API
    def highlight_path(
        self,
        path: Iterable[str] | None,
        star_node_id: str | None = None,
        *,
        star_node_ids: Iterable[str] | None = None,
    ) -> None:
        """Highlight nodes/edges along an ordered reasoning path."""
        nodes: list[str] = []
        for node_id in path or []:
            if isinstance(node_id, str) and node_id in self.positions:
                nodes.append(node_id)
        self.highlight_nodes = set(nodes)
        self.highlight_edges = {
            (source, target)
            for source, target in zip(nodes, nodes[1:])
            if source in self.positions and target in self.positions
        }
        stars: set[str] = set()
        if star_node_ids is not None:
            stars.update(str(n) for n in star_node_ids if str(n) in self.positions)
        if star_node_id and star_node_id in self.positions:
            stars.add(star_node_id)
        if not stars and nodes:
            stars.add(nodes[-1])
        self.star_node_ids = stars
        if self.positions:
            self._redraw()

    def set_highlight(self, path: Iterable[str] | None, star_node_id: str | None = None) -> None:
        self.highlight_path(path, star_node_id)

    def clear_highlight(self) -> None:
        self.highlight_nodes = set()
        self.highlight_edges = set()
        self.star_node_ids = set()
        if self.positions:
            self._redraw()

    def focus_path(self) -> bool:
        """Fit/centre the highlighted reasoning path; returns False if none."""
        nodes = [n for n in self.highlight_nodes if n in self.positions]
        if not nodes:
            return False
        half_w = self.node_width / 2.0
        half_h = self.node_height / 2.0
        xs = [self.positions[n][0] for n in nodes]
        ys = [self.positions[n][1] for n in nodes]
        min_x = min(xs) - half_w
        max_x = max(xs) + half_w
        min_y = min(ys) - half_h
        max_y = max(ys) + half_h
        span_w = max(max_x - min_x, 1.0)
        span_h = max(max_y - min_y, 1.0)
        vw = max(self.canvas.winfo_width(), 200)
        vh = max(self.canvas.winfo_height(), 160)
        scale = min((vw - 2 * self.pad - 8) / span_w, (vh - 2 * self.pad - 8) / span_h)
        self.scale = _clamp(scale, 0.22, 1.25)
        self._fit_mode = False
        self._pending_fit = False
        self._redraw()
        total_w, total_h = self._dimensions()
        center_world_x = (min_x + max_x) / 2.0
        center_world_y = (min_y + max_y) / 2.0
        screen_x = (center_world_x - self._min_x) * self.scale + self.pad
        screen_y = (center_world_y - self._min_y) * self.scale + self.pad
        self.canvas.xview_moveto(_clamp((screen_x - vw / 2.0) / max(total_w, 1.0), 0.0, 1.0))
        self.canvas.yview_moveto(_clamp((screen_y - vh / 2.0) / max(total_h, 1.0), 0.0, 1.0))
        return True

    # ------------------------------------------------------------- selection
    def select_node(self, node_id: str | None, *, notify: bool = True) -> None:
        """Select a node (or clear selection with ``None``) and redraw."""
        if node_id is not None and node_id not in self.positions:
            node_id = None
        self.selected_node = node_id
        if self.positions:
            self._redraw()
        if notify and self.on_select is not None:
            self.on_select(node_id)

    def _node_at(self, x: float, y: float) -> str | None:
        items = self.canvas.find_overlapping(x - 3, y - 3, x + 3, y + 3)
        for item in reversed(items):
            for tag in self.canvas.gettags(item):
                if tag.startswith("nid:"):
                    return tag[4:]
        return None

    def _on_click(self, event: tk.Event) -> None:
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        node_id = self._node_at(x, y)
        self.select_node(node_id)
        self.canvas.focus_set()

    # --------------------------------------------------------------- scrolling
    def _cached_font(self, size: int, weight: str = "normal") -> tkfont.Font:
        key = (int(size), weight)
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached
        if weight == "bold":
            font = tkfont.Font(family=ui_font()[0], size=int(size), weight="bold")
        else:
            font = tkfont.Font(family=ui_font()[0], size=int(size))
        self._font_cache[key] = font
        return font

    def _scroll_wheel(self, direction: int, horizontal: bool) -> str:
        if horizontal:
            self.canvas.xview_scroll(direction * 3, "units")
        else:
            self.canvas.yview_scroll(direction * 3, "units")
        return "break"

    def _on_mousewheel(self, event: tk.Event) -> str:
        delta = getattr(event, "delta", 0) or 0
        if delta == 0:
            return "break"
        steps = -1 if delta > 0 else 1
        if abs(delta) >= 120:
            steps = int(-delta / 120)
        return self._scroll_wheel(steps if steps != 0 else (-1 if delta > 0 else 1), False)

    def _on_shift_mousewheel(self, event: tk.Event) -> str:
        delta = getattr(event, "delta", 0) or 0
        if delta == 0:
            return "break"
        steps = -1 if delta > 0 else 1
        if abs(delta) >= 120:
            steps = int(-delta / 120)
        return self._scroll_wheel(steps if steps != 0 else (-1 if delta > 0 else 1), True)

    def _on_configure(self, event: tk.Event) -> None:
        if self._redraw_after_id is not None:
            try:
                self.after_cancel(self._redraw_after_id)
            except tk.TclError:
                pass
        self._redraw_after_id = self.after_idle(self._handle_resize)

    def _handle_resize(self) -> None:
        self._redraw_after_id = None
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if not self.positions:
            self._show_empty(self._empty_message)
            return
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 20 or height <= 20:
            return
        if self._pending_fit or self._fit_mode:
            self.fit_to_view()
        else:
            self._redraw()

    # ----------------------------------------------------------------- drawing
    def _redraw(self) -> None:
        self.canvas.delete("all")
        if not self.positions or self.graph is None:
            self._show_empty(self._empty_message)
            return

        scale = self.scale
        nw = self.node_width * scale
        nh = self.node_height * scale
        half_w = nw / 2.0
        half_h = nh / 2.0
        px = {node_id: (self._sx(pos[0]), self._sy(pos[1])) for node_id, pos in self.positions.items()}
        total_w, total_h = self._dimensions()
        self.canvas.configure(scrollregion=(0, 0, total_w, total_h))
        self.zoom_var.set(f"Zoom: {scale * 100:.0f}%")

        try:
            nodes = list(self.graph.all_nodes())
            edges = list(self.graph.all_edges())
        except Exception:
            nodes, edges = [], []

        # Fonts for this zoom level (cached to avoid Tcl font-table churn).
        node_font_size = max(6, min(12, int(round(10 * scale))))
        node_font = self._cached_font(node_font_size, "normal")
        node_font_bold = self._cached_font(node_font_size, "bold")
        edge_label_size = max(7, min(10, int(round(9 * scale))))
        edge_label_font = self._cached_font(edge_label_size, "normal")
        edge_label_font_bold = self._cached_font(edge_label_size, "bold")

        def node_style(node: Any) -> dict[str, str]:
            style = dict(NODE_STYLES.get(getattr(node, "type", ""), NODE_STYLES["term"]))
            if node.type == "decision":
                action = str(node.metadata.get("action") or node.label).upper()
                if action in DECISION_COLORS:
                    fill, outline, text = DECISION_COLORS[action]
                    style.update(fill=fill, outline=outline, text=text)
            return style

        def clip_to_box(cx: float, cy: float, dx: float, dy: float) -> tuple[float, float]:
            if dx == 0 and dy == 0:
                return cx, cy
            tx = half_w / abs(dx) if abs(dx) > 1e-9 else float("inf")
            ty = half_h / abs(dy) if abs(dy) > 1e-9 else float("inf")
            t = min(tx, ty)
            return cx + dx * t, cy + dy * t

        def trim_text(font: tkfont.Font, text: str, max_width: float) -> str:
            if max_width <= 2:
                return ""
            if font.measure(text) <= max_width:
                return text
            ellipsis = "…"
            if font.measure(ellipsis) > max_width:
                return ""
            low, high = 0, len(text)
            while low < high:
                mid = (low + high + 1) // 2
                if font.measure(text[:mid] + ellipsis) <= max_width:
                    low = mid
                else:
                    high = mid - 1
            return (text[:low] + ellipsis) if low > 0 else ellipsis

        def edge_geometry(edge: Any) -> tuple[float, float, float, float] | None:
            start = px.get(edge.source)
            end = px.get(edge.target)
            if start is None or end is None or edge.source == edge.target:
                return None
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                return None
            sx, sy = clip_to_box(start[0], start[1], dx, dy)
            ex, ey = clip_to_box(end[0], end[1], -dx, -dy)
            # Keep arrows outside tiny nodes by shortening slightly.
            gap = min(3.0, math.hypot(ex - sx, ey - sy) * 0.12)
            length = math.hypot(ex - sx, ey - sy)
            if length > 1e-6 and gap > 0:
                ex -= dx / math.hypot(dx, dy) * gap
                ey -= dy / math.hypot(dx, dy) * gap
            return sx, sy, ex, ey

        # ---- 1. normal edges ------------------------------------------------
        highlighted_edges: list[Any] = []
        normal_edges: list[Any] = []
        for edge in edges:
            if edge.source not in px or edge.target not in px or edge.source == edge.target:
                continue
            if (edge.source, edge.target) in self.highlight_edges:
                highlighted_edges.append(edge)
            else:
                normal_edges.append(edge)

        label_candidates: list[tuple[Any, tuple[float, float, float, float], bool]] = []
        for edge in normal_edges:
            selected_incident = self.selected_node in (edge.source, edge.target)
            geom = edge_geometry(edge)
            if geom is None:
                continue
            sx, sy, ex, ey = geom
            color = EDGE_SELECTED if selected_incident else EDGE_COLOR
            width = 1.6 if selected_incident else 1.15
            arrow = max(5.0, min(13.0, 9.0 * max(scale, 0.45)))
            self.canvas.create_line(
                sx, sy, ex, ey,
                fill=color,
                width=width,
                arrow=tk.LAST,
                arrowshape=(arrow, arrow * 1.18, arrow * 0.48),
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
                tags=("edge",),
            )
            if selected_incident or scale >= 1.25:
                label_candidates.append((edge, geom, False))

        # ---- 2. normal nodes -------------------------------------------------
        def draw_node(node: Any) -> None:
            if node.id not in px:
                return
            cx, cy = px[node.id]
            style = node_style(node)
            highlighted = node.id in self.highlight_nodes
            tags = ["node", f"nid:{node.id}"]
            if node.id == self.selected_node:
                self.canvas.create_rectangle(
                    cx - half_w - 3, cy - half_h - 3, cx + half_w + 3, cy + half_h + 3,
                    outline=SELECT_RING, width=2.4, fill="", tags="halo",
                )
            if highlighted:
                self.canvas.create_rectangle(
                    cx - half_w - 4, cy - half_h - 4, cx + half_w + 4, cy + half_h + 4,
                    outline=HIGHLIGHT_COLOR, width=2.8, fill="", tags="halo",
                )
            _draw_node_shape(
                self.canvas,
                style["shape"],
                cx - half_w,
                cy - half_h,
                cx + half_w,
                cy + half_h,
                fill=style["fill"],
                outline=style["outline"],
                width=1.8 if highlighted else 1.3,
                tags=tags,
            )
            label = str(getattr(node, "label", "") or node.id)
            font = node_font_bold if (highlighted or node.type == "decision") else node_font
            shown = trim_text(font, label, max(nw - 8, 4))
            if shown:
                self.canvas.create_text(
                    cx, cy,
                    text=shown,
                    fill=style["text"],
                    font=font,
                    anchor="center",
                    tags=tags + ["node_text"],
                )
            if node.id in self.star_node_ids:
                star_size = max(9, min(14, int(round(10 * max(scale, 0.55)))))
                self.canvas.create_text(
                    cx + half_w - 1,
                    cy - half_h - 1,
                    text="★",
                    fill=STAR_COLOR,
                    font=self._cached_font(star_size, "bold"),
                    anchor="center",
                    tags=("star",),
                )

        for node in nodes:
            if node.id not in self.highlight_nodes:
                draw_node(node)

        # ---- 3. highlighted edges -------------------------------------------
        for edge in highlighted_edges:
            geom = edge_geometry(edge)
            if geom is None:
                continue
            sx, sy, ex, ey = geom
            arrow = max(9.0, min(14.0, 10.5 * max(scale, 0.5)))
            self.canvas.create_line(
                sx, sy, ex, ey,
                fill=HIGHLIGHT_COLOR,
                width=3.0,
                arrow=tk.LAST,
                arrowshape=(arrow, arrow * 1.18, arrow * 0.48),
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
                tags=("edge", "edge_highlight"),
            )
            label_candidates.append((edge, geom, True))

        # ---- 4. highlighted nodes (and remaining selected node) --------------
        for node in nodes:
            if node.id in self.highlight_nodes or node.id == self.selected_node:
                draw_node(node)

        # ---- 5. edge labels on top ------------------------------------------
        for edge, geom, active in label_candidates:
            text = str(getattr(edge, "label", "") or "").strip()
            if not text:
                continue
            sx, sy, ex, ey = geom
            mid_x = (sx + ex) / 2.0
            mid_y = (sy + ey) / 2.0
            font = edge_label_font_bold if active else edge_label_font
            max_chars = 28 if active else 20
            shown = text if len(text) <= max_chars else text[: max_chars - 1] + "…"
            max_px = max(60.0, 220.0 * max(scale, 0.6))
            shown = trim_text(font, shown, max_px)
            if not shown:
                continue
            bbox = font.measure(shown), font.metrics("linespace")
            pill_w = bbox[0] / 2.0 + 4
            pill_h = bbox[1] / 2.0 + 2
            self.canvas.create_rectangle(
                mid_x - pill_w, mid_y - pill_h, mid_x + pill_w, mid_y + pill_h,
                fill=HIGHLIGHT_FILL if active else COLORS["surface"],
                outline="#FDBA74" if active else COLORS["border"],
                width=1.0,
                tags=("edge_label_bg",),
            )
            self.canvas.create_text(
                mid_x, mid_y,
                text=shown,
                fill="#9A3412" if active else COLORS["text_muted"],
                font=font,
                anchor="center",
                tags=("edge_label",),
            )

    # ----------------------------------------------------------------- close
    def destroy(self) -> None:
        if self._redraw_after_id is not None:
            try:
                self.after_cancel(self._redraw_after_id)
            except Exception:
                pass
        try:
            self.canvas.unbind_all("<MouseWheel>")
            self.canvas.unbind_all("<Shift-MouseWheel>")
        except Exception:
            pass
        super().destroy()
