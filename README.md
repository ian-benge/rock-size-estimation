# ECEN 447 RGB rock segmentation

Compare classical image processing methods for outlining individual rocks in Blender Mars terrain images. The experiment uses RGB only and scores instance masks against outlines traced on the same RGB crops.

## Run the experiment

Use MATLAB R2025a with Image Processing Toolbox. From this folder, pass the path to the extracted dataset's `rgb` directory and an empty output directory.

```powershell
matlab -wait -batch "run_rgb_experiment('C:\path\to\ECEN447_Mars_Rocks_RGBD_50\rgb', 'outputs/rgb')"
```

The Blender dataset contains `frame_001.png` through `frame_050.png`, each at 1920 × 1080 pixels. The experiment reads the selected 640 × 400 crops at native resolution. Use a fresh output directory for each run.

## Methods and scoring

The manifest records the crop origins, split, and parameter grid. Otsu thresholding, morphological gradient, Sobel magnitude, and local intensity variance are tuned on the same four crops. The method with the highest tuning F1 supplies the foreground for the watershed comparison. Ties use mean matched IoU. Both the connected-components result and the watershed result use that foreground.

The reference polygons are hand-traced in crop coordinates. The evaluation scores visible, traceable rock outlines inside the crop with area at least 80 pixels. Ignored regions cover traced small, clipped, or ambiguous silhouettes. Reference overlays use orange for these regions. The matcher assigns predictions one-to-one at IoU ≥ 0.50, maximizing the number of matches before their total IoU. Split and merge counts use overlaps of at least 20% of each affected reference.

## Run outputs

| File | Contents |
|---|---|
| `summary.csv` | Pooled scores for the four held-out crops |
| `per_crop.csv` and `matches.csv` | Scores and matched pairs for annotated crops |
| `tuning.csv` and `run.json` | Candidate scores, selected parameters, watershed foreground, and held-out recommendation |
| `frame_*/comparison.png` | RGB crop and method overlays side by side |
| `frame_*/<method>/instances.json` | Instance IDs, pixel areas, closed outlines in full-frame coordinates, and paths to binary masks |
| `frame_*/<method>/labels.png` | Crop-sized label map with instance IDs and background value 0 |
| `frame_*/otsu/raw.png` and `foreground.png` | Otsu foreground before and after cleanup |

The annotated crops also have a `reference_overlay.png`. Frame 030 is a visual comparison.

## Verify the implementation

```powershell
matlab -wait -batch "results = runtests('tests'); assert(all([results.Passed]))"
```
