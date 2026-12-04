"""Render the ECEN 447 report figures from the saved comparison results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image


ROOT = Path(__file__).resolve().parent
FRAME = "043"
ROCK = "2"
DPI = 300
INK = "#132638"
MUTED = "#475C6E"
LINE = "#9DAFBD"
TEAL = "#116F68"
AMBER = "#925011"


def read_image(path):
    with Image.open(path) as image:
        return np.array(image)


def make_canvas(width, height):
    figure = Figure(figsize=(width, height), dpi=DPI, facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def card(ax, x, y, width, height, title, detail, accent=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=11",
        facecolor="#E7F3F0" if accent else "#F3F7FA",
        edgecolor="#74AA9D" if accent else "#B8C9D5", linewidth=1,
    ))
    ax.text(x + 13, y + height - 27, title, fontsize=9.4, weight="bold", color=INK,
            va="center")
    ax.text(x + 13, y + height - 47, detail, fontsize=7.8, color=MUTED,
            va="top", linespacing=1.35)


def arrow(ax, start, end, color=MUTED, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=9, linewidth=1.05,
        color=color, shrinkA=0, shrinkB=0,
    ))


def draw_dimension_schematic(ax):
    # Oblique view of the fitted ground plane and its visible rock points.
    basis = np.array([[55, -16], [39, 18], [0, 82]])
    origin = np.array([828, 118])

    def project(*coordinates):
        return np.column_stack(coordinates) @ basis + origin

    plane = project([-1.6, 1.6, 1.6, -1.6], [-1.3, -1.3, 1.3, 1.3], [0] * 4)
    ax.add_patch(Polygon(plane, facecolor="#EFF4F7", edgecolor="#9DADB9", linewidth=1))
    rectangle = project([-1, 1, 1, -1], [-0.60, -0.60, 0.60, 0.60], [0] * 4)
    ax.add_patch(Polygon(rectangle, facecolor="#D8EDE6", edgecolor=TEAL,
                         linewidth=1.1, linestyle="--"))
    ground_x, ground_y = np.meshgrid(np.linspace(-1.40, 1.40, 9), np.linspace(-1.1, 1.1, 7))
    outside = (abs(ground_x) > 1.02) | (abs(ground_y) > 0.66)
    ground = project(ground_x[outside], ground_y[outside], np.zeros(np.count_nonzero(outside)))
    ax.scatter(*ground.T, color="#9BAFBD", s=3, zorder=3, linewidths=0)

    rng = np.random.default_rng(447)
    radius = np.sqrt(rng.uniform(0, 1, 180))
    angle = rng.uniform(0, 2 * np.pi, len(radius))
    x = 0.98 * radius * np.cos(angle)
    y = 0.58 * radius * np.sin(angle)
    z = (0.11 + 0.96 * np.sqrt(1 - radius**2)) * (1 + 0.08 * np.sin(3 * angle))
    points = project(x, y, z)
    ax.scatter(*points.T, color=TEAL, s=4, alpha=0.74, zorder=4, linewidths=0)

    visible_height = np.percentile(z, 98)
    for level in [0, visible_height]:
        witness = project([-1.38, 0], [0.12, 0], [level, level])
        ax.plot(*witness.T, color=LINE, linewidth=0.65, linestyle=":")

    for coordinates, label, offset in [
        (([-1, 1], [-0.89, -0.89], [0, 0]), "L", [0, -15]),
        (([1.22, 1.22], [-0.60, 0.60], [0, 0]), "W", [12, -11]),
        (([-1.38, -1.38], [0.12, 0.12], [0, visible_height]), "H", [-14, 0]),
    ]:
        start, end = project(*coordinates)
        arrow(ax, start, end, AMBER, "<->")
        ax.text(*(np.mean([start, end], axis=0) + offset), label, ha="center", va="center",
                color=AMBER, weight="bold", fontsize=9)

    ax.text(828, 269, "Visible rock dimensions", ha="center", weight="bold", fontsize=10, color=INK)
    ax.text(828, 22, "L  length     W  width     H  height", ha="center", fontsize=8, color=MUTED)


def workflow_figure(output):
    fig = make_canvas(7.25, 2.36)
    ax = fig.add_axes([0.015, 0.055, 0.975, 0.9], xlim=(0, 1000), ylim=(0, 290))
    ax.set_axis_off()
    card(ax, 13, 165, 181, 99, "RGB image", "Mask R-CNN\ninstance mask")
    card(ax, 13, 27, 181, 99, "Aligned depth", "Optical-axis Z\nCamera intrinsics")
    card(ax, 260, 99, 162, 95, "Back-project", "Rock and nearby\nground in 3D")
    card(ax, 460, 99, 190, 95, "Fit local ground", "Keep connected\nabove-ground points", accent=True)

    ax.plot([194, 224, 224, 194], [214, 214, 76, 76], color=MUTED, linewidth=1.05)
    arrow(ax, (224, 146.5), (260, 146.5))
    arrow(ax, (422, 146.5), (460, 146.5))
    arrow(ax, (650, 146.5), (679, 146.5))
    draw_dimension_schematic(ax)
    fig.savefig(output, dpi=DPI)


def add_panel(fig, position, data, title):
    ax = fig.add_axes(position)
    ax.imshow(data, interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=9.4, weight="bold", color=INK, pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LINE)
        spine.set_linewidth(0.55)
    return ax


def segmentation_figure(frame, scene, scores, output, focus):
    width, height = 7.25, 6.03
    panel_width, panel_height, gap = 2.24, 1.40, 0.16
    fig = make_canvas(width, height)
    references = scores["mask_rcnn"]["References"]
    fig.text(0.020, 0.973, f"Blender frame {frame}", color=INK, weight="bold",
             fontsize=11, va="center")
    fig.text(0.980, 0.973, f"Held-out crop · {references} scored rocks", color=MUTED,
             fontsize=8.3, ha="right", va="center")

    rows = [
        [("RGB input", "input_rgb.png", None),
         ("Hand-traced reference", "reference_overlay.png", None)],
        [("Otsu", "otsu/overlay.png", "otsu"),
         ("Morphological gradient", "gradient/overlay.png", "gradient"),
         ("Local variance", "texture/overlay.png", "texture")],
        [("Chromatic Sobel", "chroma_sobel/overlay.png", "chroma_sobel"),
         ("Mask R-CNN", "mask_rcnn/overlay.png", "mask_rcnn")],
    ]
    focus_label, focus_point, label_position = focus
    panel = 0
    for bottom, row in zip([4.16, 2.23, 0.30], rows):
        row_width = len(row) * panel_width + (len(row) - 1) * gap
        for column, (title, source, method) in enumerate(row):
            left = (width - row_width) / 2 + column * (panel_width + gap)
            ax = add_panel(
                fig, [left / width, bottom / height, panel_width / width, panel_height / height],
                read_image(scene / source), f"({chr(ord('a') + panel)}) {title}",
            )
            ax.annotate(
                focus_label, xy=focus_point, xytext=label_position, color="white",
                weight="bold", fontsize=6.7,
                arrowprops=dict(arrowstyle="-", color="white", linewidth=0.75),
                bbox=dict(boxstyle="round,pad=0.23", fc=INK, ec="none"),
            )
            if method:
                score = scores[method]
                f1, iou = float(score["F1"]), float(score["MeanIoU"])
                fig.text(left / width, (bottom - 0.10) / height,
                         f"F1 {f1:.3f}  ·  Mean matched IoU {iou:.3f}",
                         color=INK, fontsize=7.65, va="center")
                fig.text(left / width, (bottom - 0.21) / height,
                         f"{score['Matches']} of {score['References']} rocks matched",
                         color=MUTED, fontsize=7.4, va="center")
            elif source == "reference_overlay.png":
                fig.text(left / width, (bottom - 0.10) / height,
                         "Orange outlines mark ignored regions",
                         color=MUTED, fontsize=7.4, va="center")
            panel += 1
    fig.savefig(output, dpi=DPI)


def depth_figure(dataset, scene, depth_run, measurement, output):
    compare = json.loads((scene.parent / "run.json").read_text(encoding="utf-8"))
    frame = next(frame for frame in compare["settings"]["frames"] if frame["id"] == FRAME)
    x, y, w, h = frame["crop"]
    rgb = read_image(scene / "input_rgb.png")
    labels = read_image(scene / "mask_rcnn" / "labels.png")
    depth = np.load(dataset / "depth_m" / f"frame_{FRAME}.npy", allow_pickle=False)[y:y + h, x:x + w]
    if rgb.shape[:2] != depth.shape or labels.shape != depth.shape:
        raise ValueError("Frame 043 RGB, label map, and cropped depth dimensions must agree.")
    rock = labels == int(ROCK)
    valid = np.isfinite(depth) & (depth > 0)
    if int(rock.sum()) != int(measurement["MaskPixels"]) or not np.all(valid[rock]):
        raise ValueError("Frame 043 must contain the saved mask for the measured rock and its depth.")
    if not np.isclose(np.median(depth[rock]), float(measurement["MedianDepthM"]), atol=1e-6):
        raise ValueError("The registered depth does not agree with the saved measurement.")

    paired_scene = read_image(depth_run / f"frame_{FRAME}.png")
    scene_height = 7.25 * 0.97 * paired_scene.shape[0] / paired_scene.shape[1]
    figure_height = scene_height + 0.58
    fig = make_canvas(7.25, figure_height)
    ax = fig.add_axes([0.015, 0.54 / figure_height, 0.97, scene_height / figure_height])
    ax.imshow(paired_scene, interpolation="antialiased")
    ax.set_axis_off()

    strip_left, strip_width = 0.020, 0.960
    fig.add_artist(FancyBboxPatch(
        (strip_left, 0.052 / figure_height), strip_width, 0.40 / figure_height,
        transform=fig.transFigure,
        boxstyle="round,pad=0.006,rounding_size=0.009",
        linewidth=0.7, edgecolor="#C8DAD7", facecolor="#EAF4F2",
    ))
    fields = [
        ("Measured rock", f"#{ROCK}"),
        ("Length", f"{float(measurement['LengthCm']):.1f} cm"),
        ("Width", f"{float(measurement['WidthCm']):.1f} cm"),
        ("Height", f"{float(measurement['HeightCm']):.1f} cm"),
        ("Median depth", f"{float(measurement['MedianDepthM']):.2f} m"),
    ]
    for index, (label, value) in enumerate(fields):
        x_center = strip_left + strip_width * (index + 0.5) / len(fields)
        fig.text(x_center, 0.336 / figure_height, label, ha="center", va="center",
                 fontsize=7.7, color=MUTED)
        fig.text(x_center, 0.166 / figure_height, value, ha="center", va="center",
                 fontsize=9.1, color=INK, weight="bold")
    fig.savefig(output, dpi=DPI)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted Blender RGB-D dataset directory")
    parser.add_argument("--rgb-run", type=Path, default=ROOT / "outputs/rgb-maskrcnn-selected")
    parser.add_argument("--depth-run", type=Path, default=ROOT / "outputs/rcnn-blender-depth")
    parser.add_argument("--output", type=Path, default=ROOT / "report_figures")
    args = parser.parse_args()

    evaluation = [row for row in read_rows(args.rgb_run / "per_crop.csv")
                  if row["Split"] == "evaluation"]
    measurement = next(row for row in read_rows(args.depth_run / "measurements.csv")
                       if row["Frame"] == FRAME and row["Rock"] == ROCK)
    args.output.mkdir(parents=True, exist_ok=True)
    workflow_figure(args.output / "figure_01_rgbd_workflow.png")
    examples = [
        (FRAME, "figure_02_shadowed_rock.png", ("Target rock", (296, 192), (326, 133))),
        ("033", "figure_02b_frame_033.png", ("Dark rock", (202, 53), (263, 62))),
    ]
    for frame, filename, focus in examples:
        scores = {row["Method"]: row for row in evaluation if row["Frame"] == frame}
        segmentation_figure(frame, args.rgb_run / f"frame_{frame}", scores,
                            args.output / filename, focus)
    depth_figure(args.dataset, args.rgb_run / f"frame_{FRAME}", args.depth_run, measurement,
                 args.output / "figure_03_rock_depth_and_size.png")
    print(f"Saved {len(examples) + 2} {DPI} DPI figure panels in {args.output}")


if __name__ == "__main__":
    main()
