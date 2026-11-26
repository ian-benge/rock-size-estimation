# ECEN 447 RGB rock segmentation

Compare classical image processing methods for outlining individual rocks in Blender Mars terrain images. The experiment uses RGB only and scores instance masks against outlines traced on the same RGB crops.

## Run the experiment

Use MATLAB R2025a with Image Processing Toolbox. From this folder, pass the path to the extracted dataset's `rgb` directory and an empty output directory.

```powershell
matlab -wait -batch "run_rgb_experiment('C:\path\to\ECEN447_Mars_Rocks_RGBD_50\rgb', 'outputs/rgb')"
```

The dataset contains `frame_001.png` through `frame_050.png`. The experiment manifest records which native-resolution crops are used for tuning, held-out evaluation, and visual comparison. The run saves the selected parameters, reference overlays, per-instance masks and outlines, side-by-side panels, and CSV scores in the output directory.
