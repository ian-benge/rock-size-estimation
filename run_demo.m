function run_demo(dataDir, outputDir)
%RUN_DEMO Reproduce the RGB and depth results with the release's saved masks.

arguments
    dataDir (1, 1) string = "data"
    outputDir (1, 1) string = fullfile("outputs", "demo")
end

project = string(fileparts(mfilename("fullpath")));
blender = fullfile(dataDir, "blender");
gazebo = fullfile(dataDir, "gazebo");
blenderMasks = fullfile(dataDir, "blender-masks");
gazeboMasks = fullfile(dataDir, "gazebo-masks");
if ~all(isfolder([fullfile(blender,"rgb"), fullfile(blender,"depth_m"), ...
        fullfile(gazebo,"samples"), blenderMasks, gazeboMasks])) || ...
        ~isfile(fullfile(gazebo, "manifest.json"))
    error("rockseg:DemoInputs", ...
        "Extract rock-size-estimation-inputs.zip into %s before running the demo.", dataDir);
end

rgbReport = fullfile(outputDir, "rgb");
run_rgb_experiment(fullfile(blender,"rgb"), rgbReport, fullfile(project,"rgb_mask_rcnn.json"), ...
    LabelMapDirectory=blenderMasks);
run_rcnn_depth_experiment(blender, rgbReport, fullfile(outputDir,"blender-size"), ...
    fullfile(project,"blender_calibration.json"));
run_rcnn_depth_experiment(gazebo, gazeboMasks, fullfile(outputDir,"gazebo-size"));
end
