"""Recover a centered pinhole camera from the Blender terrain grid in metric depth."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.optimize import least_squares, minimize


def mesh_edges(depth, scan_rows, focal_scale):
    """Lift subpixel slope breaks in inverse depth into a provisional camera frame."""
    inverse = 1 / depth
    if scan_rows:
        inverse = inverse.T
    curvature = np.diff(inverse, n=2, axis=1)
    prior = curvature[:, :-2]
    peak = curvature[:, 1:-1]
    following = curvature[:, 2:]
    magnitude = abs(peak)
    candidates = (
        np.isfinite(prior + peak + following)
        & (magnitude > 6e-7)
        & (magnitude < 0.01)
        & (magnitude >= abs(prior))
        & (magnitude > abs(following))
    )
    line, sample = np.where(candidates)
    sample += 2
    before = np.where(prior[candidates] * peak[candidates] > 0, prior[candidates], 0)
    after = np.where(following[candidates] * peak[candidates] > 0, following[candidates], 0)
    offset = (after - before) / (before + peak[candidates] + after)
    value = inverse[line, sample]
    slope = np.where(
        offset >= 0, value - inverse[line, sample - 1], inverse[line, sample + 1] - value
    )
    z = 1 / (value + offset * slope)
    x, y = (line, sample + offset) if scan_rows else (sample + offset, line)
    height, width = depth.shape
    near = (y > 0.60 * height) & (x > 20) & (x < width - 20) & (z > 0.5) & (z < 14)
    z = z[near]
    return np.column_stack(
        ((x[near] + 0.5 - width / 2) * z / focal_scale,
         (y[near] + 0.5 - height / 2) * z / focal_scale, z)
    )


def lattice_seeds(edges, rng):
    # Use the roughly planar foreground only to initialize the frequency search.
    fit_points = edges
    origin = np.median(edges, axis=0)
    for _ in range(5):
        centered = fit_points - origin
        normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
        fit_points = edges[abs((edges - origin) @ normal) < 0.23]
        origin = fit_points.mean(axis=0)
    horizontal = np.array([1.0, 0, 0]) - normal[0] * normal
    horizontal /= np.linalg.norm(horizontal)
    basis = np.column_stack((horizontal, np.cross(normal, horizontal), normal))
    points = (fit_points - origin) @ basis
    points = points[rng.permutation(len(points))[:90000]]
    resolution = 0.009
    fft_size = 1024
    bins = np.rint((points[:, :2] - points[:, :2].min(axis=0)) / resolution).astype(int)
    bins = bins[np.all(bins < fft_size, axis=1)]
    histogram = np.zeros((fft_size, fft_size))
    np.add.at(histogram, (bins[:, 0], bins[:, 1]), 1)
    histogram /= np.maximum(0.1, gaussian_filter(histogram, 12))
    spectrum = abs(np.fft.rfft2(histogram))
    u = np.fft.fftfreq(fft_size, d=resolution)
    v = np.fft.rfftfreq(fft_size, d=resolution)
    frequency = np.hypot(u[:, None], v)
    peaks = (frequency >= 2) & (frequency <= 18)
    peaks &= spectrum == maximum_filter(spectrum, size=7)
    row, column = np.where(peaks)
    ranked = np.argsort(-spectrum[peaks])[:12]
    sample = points[rng.permutation(len(points))[:35000]]

    def negative_power(vector):
        phase = (2 * np.pi) * np.einsum("ij,j->i", sample, vector)
        sine, cosine = np.sin(phase), np.cos(phase)
        mean_sin, mean_cos = sine.mean(), cosine.mean()
        direction = -mean_cos * sine + mean_sin * cosine
        gradient = -4 * np.pi * np.einsum("ij,i->j", sample, direction) / len(sample)
        return -(mean_sin**2 + mean_cos**2), gradient

    seeds = []
    for index in ranked:
        x, y = u[row[index]], v[column[index]]
        fits = [
            minimize(
                negative_power, [x, y, z], jac=True, method="L-BFGS-B",
                bounds=[(x - 0.38, x + 0.38), (y - 0.38, y + 0.38), (-2.5, 2.5)],
                options={"gtol": 1e-7},
            )
            for z in [0, -1, 1]
        ]
        vector = basis @ min(fits, key=lambda fit: fit.fun).x
        # The FFT can pick a harmonic of either grid family's fundamental.
        for harmonic in [1, 2, 3]:
            fundamental = vector / harmonic
            if 4.9 < np.linalg.norm(fundamental) < 8.4 and all(
                min(np.linalg.norm(fundamental - seed), np.linalg.norm(fundamental + seed)) > 0.25
                for seed in seeds
            ):
                seeds.append(fundamental)
    return seeds


def fit_periodic_planes(edges, seed):
    """Fit a family of equally spaced parallel planes to the supporting edges."""
    center = edges.mean(axis=0)
    points = edges - center
    vector = seed
    bins = 360
    for window in [0.11, 0.08, 0.06, 0.044, 0.032, 0.022, 0.016, 0.012, 0.009, 0.006]:
        coordinate = np.einsum("ij,j->i", points, vector)
        histogram = np.bincount((bins * (coordinate % 1)).astype(int), minlength=bins)
        peak = np.argmax(gaussian_filter1d(histogram, max(1, window * bins / 4), mode="wrap"))
        shifted = coordinate - (peak + 0.5) / bins
        target = np.rint(shifted)
        inliers = abs(shifted - target) < window
        if inliers.sum() < 100:
            return seed, 0.0
        design = np.column_stack((points[inliers], np.ones(inliers.sum())))
        fit, *_ = np.linalg.lstsq(design, target[inliers], rcond=None)
        vector = fit[:3]
    fitted = np.einsum("ij,j->i", points, vector) + fit[3]
    on_plane = abs(fitted - np.rint(fitted)) < 0.005
    return vector, float(on_plane.mean())


def measure_grid(path, dimensions, focal_scale):
    depth = np.load(path).astype(np.float64)
    if depth.shape != dimensions[::-1]:
        raise ValueError(f"Unexpected depth dimensions in {path}")
    with np.errstate(divide="ignore", invalid="ignore"):
        edges = np.concatenate((mesh_edges(depth, False, focal_scale),
                                mesh_edges(depth, True, focal_scale)))
    if len(edges) < 1000:
        raise ValueError(f"Too few terrain edges in {path}")

    rng = np.random.default_rng(447)
    seeds = lattice_seeds(edges, rng)
    sample = edges[rng.permutation(len(edges))[:65000]]
    planes = [fit_periodic_planes(sample, seed) for seed in seeds]
    axes = []
    for direction in [0, 2]:
        candidates = [(p, support) for p, support in planes
                      if abs(p[direction]) > 0.85 * np.linalg.norm(p)]
        vector, support = max(candidates, key=lambda result: result[1], default=(None, 0))
        if support < 0.04:
            raise ValueError(f"Could not recover both terrain grid directions in {path}")
        axes.append((vector * np.sign(vector[direction]), support))
    return np.array([axis for axis, _ in axes]), [support for _, support in axes]


def calibrated_axes(axes, focal_scale, parameters):
    fx, fy, dx, dy = parameters
    transform = np.array([[fx / focal_scale, 0, dx / focal_scale],
                          [0, fy / focal_scale, dy / focal_scale], [0, 0, 1]])
    physical_axes = axes @ transform
    lengths = np.linalg.norm(physical_axes, axis=-1)
    normals = physical_axes / lengths[..., None]
    cosine = np.sum(normals[..., 0, :] * normals[..., 1, :], axis=-1)
    return normals, 1 / lengths, cosine


def fit_camera(axes, focal_scale):
    def residual(parameters):
        _, spacing, cosine = calibrated_axes(axes, focal_scale, parameters)
        # The two grid spacings can differ. Each spacing is shared across views.
        log_spacing = np.log(spacing)
        centered = log_spacing - log_spacing.mean(axis=0)
        return np.r_[cosine, centered.ravel()]

    centered_fit = least_squares(lambda p: residual([p[0], p[0], 0, 0]), [focal_scale])
    focal = float(centered_fit.x[0])
    # Check the centered square-pixel approximation against a free fit.
    free_fit = least_squares(
        lambda p: residual(p * focal_scale), [focal / focal_scale, focal / focal_scale, 0, 0],
        gtol=1e-12,
    )
    return focal, free_fit.x * focal_scale


def comparison_calibration(dataset, comparison):
    settings = json.loads((comparison / "run.json").read_text(encoding="utf-8"))["settings"]
    width, height = settings["imageSize"]
    dimensions = (width, height)
    focal_scale = width * (1500 / 1920)
    depth_path = dataset / "depth_m"
    target_ids = [frame["id"] for frame in settings["frames"]]
    other_ids = [path.stem[6:] for path in sorted(depth_path.glob("frame_*.npy"))
                 if path.stem[6:] not in target_ids]
    if len(other_ids) < 8:
        raise ValueError("Expected at least eight Blender frames outside the comparison set")
    fit_ids = [other_ids[i] for i in np.linspace(0, len(other_ids) - 1, 8, dtype=int)]
    observations = {}
    for frame_id in fit_ids + target_ids:
        observations[frame_id] = measure_grid(
            depth_path / f"frame_{frame_id}.npy", dimensions, focal_scale
        )
        print(f"Measured terrain grid in frame {frame_id}.", flush=True)

    fit_axes = np.array([observations[frame_id][0] for frame_id in fit_ids])
    focal, free = fit_camera(fit_axes, focal_scale)
    parameters = [focal, focal, 0, 0]
    _, fit_spacing, _ = calibrated_axes(fit_axes, focal_scale, parameters)
    reference_spacing = fit_spacing.mean(axis=0)
    frames = []
    angle_errors = []
    spacing_errors = []
    intrinsics = {"width": width, "height": height, "fx": focal, "fy": focal,
                  "cx": width / 2, "cy": height / 2}
    for frame_id in target_ids:
        axes, support = observations[frame_id]
        normals, spacing, cosine = calibrated_axes(axes, focal_scale, parameters)
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        angle_errors.append(abs(angle - 90))
        spacing_errors.append(float(max(abs(spacing / reference_spacing - 1))))
        up = np.cross(*normals)
        up /= np.linalg.norm(up)
        if up[1] > 0:
            up = -up
        rotation = np.stack([normals[0], np.cross(up, normals[0]), up])
        frames.append({
            "id": frame_id,
            "camera": {"intrinsics": intrinsics, "pixel_center_offset": 0.5,
                       "world_from_optical_rotation": rotation.tolist()},
            "terrain_grid": {"angle_degrees": angle, "spacing_m": spacing.tolist(),
                             "support_fraction": support},
        })
    if max(angle_errors) > 0.1 or max(spacing_errors) > 0.005:
        raise ValueError("Recovered camera failed the terrain grid checks on the comparison set")
    print(f"Focal length {focal:.2f} px. Maximum comparison-frame grid angle deviation "
          f"{max(angle_errors):.4f} degrees and spacing deviation {100*max(spacing_errors):.4f}%.")
    return {
        "source": "Camera calibration recovered from the Blender terrain grid",
        "fit_frames": fit_ids,
        "fit_grid_spacing_m": reference_spacing.tolist(),
        "horizontal_fov_rad": float(2 * np.arctan(width / (2 * focal))),
        "free_fit_intrinsics": dict(zip(("fx", "fy", "cx", "cy"),
                                       (free + [0, 0, width / 2, height / 2]).tolist())),
        "verification": {"max_axis_angle_error_degrees": max(angle_errors),
                         "max_grid_spacing_error_percent": 100 * max(spacing_errors)},
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()
    calibration = comparison_calibration(args.dataset, args.comparison)
    args.calibration.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.calibration}.")


if __name__ == "__main__":
    main()
