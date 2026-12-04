# Rock segmentation and size estimation

This ECEN 447 project compares four classical RGB segmentation methods with a fine-tuned Mask R-CNN on simulated Mars terrain. It uses registered depth and camera calibration to estimate each rock's visible length, width, and height above the local ground.

![Numbered rock masks and registered depth for Blender frame 043, with measured dimensions for rock 2](report_figures/figure_03_rock_depth_and_size.png)

## Run the demo

Use **MATLAB R2025a with Image Processing Toolbox**, the environment used to verify the release. The demo uses the saved Mask R-CNN label maps supplied with the data.

1. Clone the repository.

   ```sh
   git clone https://github.com/ian-benge/rock-size-estimation.git
   cd rock-size-estimation
   ```

2. Download [rock-size-estimation-inputs.zip](https://github.com/ian-benge/rock-size-estimation/releases/download/v1.0.0/rock-size-estimation-inputs.zip) into the repository folder.
3. Set the MATLAB current folder to the repository and run these commands.

   ```matlab
   unzip("rock-size-estimation-inputs.zip", "data");
   run_demo
   ```

The demo writes three HTML reports with scored overlays and CSVs. Open the generated `index.html` files in a browser.

| Output folder | Main result |
|---|---|
| `outputs/demo/rgb` | Five-method comparison with pooled scores in `summary.csv` and frame scores in `per_crop.csv`. |
| `outputs/demo/blender-size` | Aligned RGB and depth views with visible dimensions in `measurements.csv`. |
| `outputs/demo/gazebo-size` | Five sizing-pilot scenes with per-rock estimates and size errors in `validation.csv`. |

Keep the extracted data and use a fresh output directory for each rerun.

```matlab
run_demo("data", "outputs/demo-02")
```

### Reference results

The held-out Blender comparison uses four 640 × 400 crops containing 83 hand-traced rocks. A one-to-one match requires instance IoU ≥ 0.50. Mean matched IoU averages the accepted pairs.

| Method | Matches | F1 | Mean matched IoU |
|---|---:|---:|---:|
| Otsu | 40 | 0.533 | 0.670 |
| Morphological gradient | 35 | 0.511 | 0.644 |
| Local variance | 30 | 0.323 | 0.630 |
| Chromatic Sobel | 33 | 0.449 | 0.695 |
| Mask R-CNN | 68 | 0.756 | 0.738 |

The separate five-frame Gazebo sizing pilot has 35 matched reference rocks. Mean absolute errors against the simulator's visible geometry were **2.27 cm in length, 3.44 cm in width, and 1.08 cm in height**. Measurements describe visible surfaces. Clipped masks, sparse depth, and weak ground fits have quality flags.

## Data and method settings

The [v1.0.0 release](https://github.com/ian-benge/rock-size-estimation/releases/tag/v1.0.0) includes the synthetic reproduction subset and an optional trained checkpoint. The ZIP contains all inputs required by the demo.

| Extracted directory | Contents |
|---|---|
| `data/blender` | Native RGB and depth for the 12 Blender comparison crops, eight additional calibration depth frames, and RGB frame 030 for the original comparison profile. |
| `data/gazebo` | Five native RGB-D frames, instance references, per-camera calibration, and visible-geometry references from the Gazebo Harmonic pilot. |
| `data/blender-masks`, `data/gazebo-masks` | Saved Mask R-CNN instance maps and model selection records. |

The datasets use registered optical-axis depth in meters as float32 NumPy arrays. The main Blender comparison uses six training crops, two model-selection crops, and four held-out crops. See [the comparison profile](rgb_mask_rcnn.json) for all crop coordinates, thresholds, and split assignments. The hand-traced annotations are in [reference_polygons.json](reference_polygons.json) and [confirmation_polygons.json](confirmation_polygons.json).

The depth method projects valid pixels into 3D, fits the surrounding ground, and keeps the largest above-ground surface connected across neighboring depth pixels. A footprint rectangle gives length and width. The 98th percentile of the retained surface height gives height. Blender intrinsics and per-frame orientations recovered from the terrain grid are in [blender_calibration.json](blender_calibration.json). The Gazebo frames include their own camera calibration. [Pinhole depth back-projection](https://www.open3d.org/docs/release/python_api/open3d.geometry.PointCloud.html)

## Regenerate the report figures

After running the MATLAB demo, use Python with NumPy, Pillow, and Matplotlib. The last argument puts the generated figures alongside the demo output.

```sh
python -m pip install numpy pillow matplotlib
python -B make_report_figures.py data/blender --rgb-run outputs/demo/rgb --depth-run outputs/demo/blender-size --output outputs/demo/figures
```

To refit the Blender calibration, install SciPy and use the included calibration depth frames. The command writes a separate calibration file for comparison.

```sh
python -m pip install scipy==1.15.3
python -B calibrate_blender_depth.py data/blender outputs/demo/rgb outputs/demo/calibration-refit.json
```

## Rerun Mask R-CNN

Use Python 3.12. The CPU setup used for the saved run is below. TorchVision downloads the COCO weights when the model is initialized. [TorchVision fine-tuning reference](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html)

```sh
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install scipy==1.15.3
```

Export the fixed RGB crops and training labels in MATLAB.

```matlab
prepare_mask_rcnn_data("data/blender/rgb", "outputs/maskrcnn-work/data")
```

Place the release's [rock_weights.pt](https://github.com/ian-benge/rock-size-estimation/releases/download/v1.0.0/rock_weights.pt) in `outputs/maskrcnn-work/`, then run inference on the Blender crops and native-resolution Gazebo frames.

```sh
python -B mask_rcnn.py outputs/maskrcnn-work/data outputs/maskrcnn-work --predict-only
python -B predict_mask_rcnn_pilot.py data/gazebo outputs/maskrcnn-work/rock_weights.pt outputs/pilot-inference-masks
```

Score and size the new masks in MATLAB.

```matlab
run_rgb_experiment("data/blender/rgb", "outputs/rgb-inference", "rgb_mask_rcnn.json");
run_rcnn_depth_experiment("data/blender", "outputs/rgb-inference", "outputs/blender-inference-size", "blender_calibration.json");
run_rcnn_depth_experiment("data/gazebo", "outputs/pilot-inference-masks", "outputs/gazebo-inference-size");
```

To repeat training, run `python -B mask_rcnn.py outputs/maskrcnn-work/data outputs/maskrcnn-retrain --epochs 12 --threads 3`. The saved run used seed 447 and selected epoch 8 with confidence cutoff 0.30 and mask cutoff 0.50 by the model-selection crops.

## Classical comparison and tests

Run the original classical profile or the later silhouette refinement profile using the same extracted RGB frames.

```matlab
run_rgb_experiment("data/blender/rgb", "outputs/classical", "rgb_experiment.json");
run_rgb_experiment("data/blender/rgb", "outputs/refinement", "rgb_refinement.json");
results = runtests("tests");
assert(all([results.Passed]))
```

Parameters for the classical tuning grid are in [rgb_tuning.json](rgb_tuning.json). The [refinement profile](rgb_refinement.json) compares grayscale Sobel, chromatic Sobel, and two color-region growth settings. The selected five-method report uses the fixed settings in `rgb_mask_rcnn.json`.
