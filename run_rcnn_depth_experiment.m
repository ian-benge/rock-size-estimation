function measurements = run_rcnn_depth_experiment(datasetDir, maskDir, outputDir, calibrationFile)
%RUN_RCNN_DEPTH_EXPERIMENT Show registered depth and size saved Mask R-CNN masks.

arguments
    datasetDir (1, 1) string
    maskDir (1, 1) string
    outputDir (1, 1) string
    calibrationFile (1, 1) string = ""
end

calibration = struct([]);
if calibrationFile ~= ""
    calibration = jsondecode(fileread(calibrationFile));
end
pilot = isfile(fullfile(datasetDir, "manifest.json")) && isfolder(fullfile(datasetDir, "samples"));
if pilot
    manifest = jsondecode(fileread(fullfile(datasetDir, "manifest.json")));
    imageSize = [manifest.width_px, manifest.height_px];
    ids = string({manifest.samples.sample_id});
    frames = struct("id", cellstr(ids), "crop", repmat({[0,0,imageSize]}, size(ids)));
    name = "Calibrated Gazebo pilot";
    calibrationSource = "Camera calibration from each pilot frame.json";
else
    rgbRun = jsondecode(fileread(fullfile(maskDir, "run.json")));
    imageSize = reshape(rgbRun.settings.imageSize,1,[]);
    frames = rgbRun.settings.frames;
    ids = string({frames.id});
    name = "Blender RGB-D export";
    if isempty(calibration)
        calibrationSource = "Camera intrinsics needed for centimeter estimates";
    elseif isfield(calibration, "source")
        calibrationSource = string(calibration.source) + " (" + calibrationFile + ")";
    else
        calibrationSource = "Camera calibration from " + calibrationFile;
    end
end
prepareOutput(outputDir, [datasetDir, maskDir]);

measurementsByFrame = cell(numel(ids),1);
cameras = cell(numel(ids),1);
referenceCount = 0;
for index = 1:numel(ids)
    id = ids(index);
    frame = frames(index);
    crop = reshape(frame.crop, 1, []);
    fprintf("Reading Mask R-CNN and depth for frame %s.\n",id);
    if pilot
        sampleDir = fullfile(datasetDir, "samples", id);
        info = jsondecode(fileread(fullfile(sampleDir, "frame.json")));
        camera = info.camera;
        rgb = imread(fullfile(sampleDir, "rgb.png"));
        depthPath = fullfile(sampleDir, "depth_m.npy");
        masks = fullfile(maskDir, "frame_" + id + ".png");
    else
        camera = getCalibration(calibration, id);
        rgb = rockseg.readCrop(fullfile(datasetDir,"rgb"), frame, imageSize);
        depthPath = fullfile(datasetDir, "depth_m", "frame_" + id + ".npy");
        frameDir = fullfile(maskDir, "frame_" + id);
        masks = fullfile(frameDir, "mask_rcnn", "labels.png");
        savedRgb = fullfile(frameDir, "input_rgb.png");
        if isfile(savedRgb) && ~isequal(imread(savedRgb), rgb)
            error("rockseg:Alignment", "Current RGB crop differs from the saved Mask R-CNN input for frame %s.", id);
        end
    end
    cameras{index} = camera;
    checkCamera(camera, imageSize);
    fullDepth = rockseg.readNpyDepth(depthPath);
    if ~isequal(size(fullDepth), imageSize([2,1])) || ~isequal(size(rgb), [crop(4),crop(3),3])
        error("rockseg:Alignment", "RGB and depth dimensions disagree for frame %s.", id);
    end
    depth = fullDepth(crop(2)+(1:crop(4)),crop(1)+(1:crop(3)));
    labels = rockseg.readLabelMap(masks, size(depth));
    [rows, validDepth] = rockseg.measureRockDepth(depth,labels,crop(1:2),camera);

    if pilot
        reference = rockseg.readLabelMap(fullfile(sampleDir,"instances.png"),size(depth));
        [rows, count] = validateMeasurements(rows,labels,reference,depth,camera,info.objects);
        referenceCount = referenceCount + count;
    end
    rows = addvars(rows, repmat(id,height(rows),1), Before=1, NewVariableNames="Frame");
    measurementsByFrame{index} = rows;
    nameStem = "frame_" + id;
    destination = fullfile(outputDir, nameStem + ".png");
    rockseg.writeDepthComparison(destination, rgb, depth, labels, validDepth, rows, id);
end

measurements = vertcat(measurementsByFrame{:});
writetable(measurements,fullfile(outputDir,"measurements.csv"));
validation = table;
if pilot
    validation = summarizeValidation(measurements);
    writetable(validation,fullfile(outputDir,"validation.csv"));
    fprintf("Matched %d of %d pilot reference rocks.\n", nnz(isfinite(measurements.ReferenceRock)), referenceCount);
    disp(validation);
end
record = struct("source",name,"datasetDirectory",datasetDir,"maskDirectory",maskDir, ...
    "frames",frames,"calibrationSource",calibrationSource,"referenceRockCount",referenceCount);
record.cameras = cameras;
rockseg.writeJson(fullfile(outputDir,"run.json"),record);
rockseg.writeDepthReport(outputDir,name,calibrationSource,ids,measurements,validation,referenceCount);
fprintf("Open %s to view depth and rock measurements.\n",fullfile(outputDir,"index.html"));
end

function camera = getCalibration(calibration, id)
camera = calibration;
if isfield(calibration, "frames")
    entry = calibration.frames(string({calibration.frames.id}) == id);
    if isempty(entry)
        camera = struct([]);
    elseif isscalar(entry)
        camera = entry.camera;
    else
        error("rockseg:CameraCalibration", "Duplicate calibration for frame %s.", id);
    end
elseif isfield(calibration, "camera")
    camera = calibration.camera;
end
end

function checkCamera(camera, imageSize)
if isempty(camera)
    return
end
k = camera.intrinsics;
intrinsics = [k.fx,k.fy,k.cx,k.cy,camera.pixel_center_offset];
if any(~isfinite(intrinsics)) || k.fx <= 0 || k.fy <= 0 || ...
        ~isequal([k.width,k.height],imageSize)
    error("rockseg:CameraCalibration", "Camera intrinsics must match the native RGB and depth resolution.");
end
if isfield(camera,"distortion") && any(camera.distortion ~= 0,"all")
    error("rockseg:CameraCalibration", "Supply rectified depth and RGB with their rectified intrinsics.");
end
if isfield(camera,"world_from_optical_rotation")
    rotation = camera.world_from_optical_rotation;
    if ~isequal(size(rotation),[3,3]) || any(~isfinite(rotation),"all") || ...
            norm(rotation*rotation'-eye(3),"fro") > 1e-3 || det(rotation) < 0
        error("rockseg:CameraCalibration", "The optical-to-world rotation must be a proper 3-by-3 rotation.");
    end
end
end

function [rows, count] = validateMeasurements(rows, labels, referenceLabels, depth, camera, objects)
count = double(max(referenceLabels,[],"all"));
reference = struct("labels",referenceLabels,"ignore",false(size(depth)), ...
    "touchingGroup",zeros(count,1));
[~, matches] = rockseg.score(labels,reference,0.50,0.20);
truth = rockseg.measureRockDepth(depth,referenceLabels,[0,0],camera);
rows.ReferenceRock = nan(height(rows),1);
rows.MaskIoU = nan(height(rows),1);
rows.ReferenceLengthCm = nan(height(rows),1);
rows.ReferenceWidthCm = nan(height(rows),1);
rows.ReferenceHeightCm = nan(height(rows),1);
rows.SimulatorLengthCm = nan(height(rows),1);
rows.SimulatorWidthCm = nan(height(rows),1);
rows.SimulatorHeightCm = nan(height(rows),1);
for index = 1:height(matches)
    prediction = matches.PredictionId(index);
    target = matches.ReferenceId(index);
    rows.ReferenceRock(prediction) = target;
    rows.MaskIoU(prediction) = matches.IoU(index);
    rows.ReferenceLengthCm(prediction) = truth.LengthCm(target);
    rows.ReferenceWidthCm(prediction) = truth.WidthCm(target);
    rows.ReferenceHeightCm(prediction) = truth.HeightCm(target);
    object = objects([objects.instance_id] == target);
    dimensions = object.dimensions;
    footprint = sort(dimensions.visible_depth_footprint_along_model_yaw_xy_m,"descend");
    rows.SimulatorLengthCm(prediction) = 100 * footprint(1);
    rows.SimulatorWidthCm(prediction) = 100 * footprint(2);
    rows.SimulatorHeightCm(prediction) = 100 * dimensions.visible_depth_max_height_above_local_terrain_m;
end
end

function validation = summarizeValidation(rows)
sizes = rows{:,["LengthCm","WidthCm","HeightCm"]};
valid = rows.Status == "Visible estimate" & isfinite(rows.ReferenceRock);
truth = rows{:,["ReferenceLengthCm","ReferenceWidthCm","ReferenceHeightCm"]};
simulator = rows{:,["SimulatorLengthCm","SimulatorWidthCm","SimulatorHeightCm"]};
validation = [errorRow("Reference-mask estimates",sizes,truth,valid); ...
    errorRow("Simulator visible geometry",sizes,simulator,valid)];
end

function row = errorRow(source, sizes, truth, valid)
compare = valid & all(isfinite(sizes) & isfinite(truth),2);
error = mean(abs(sizes(compare,:)-truth(compare,:)),1);
row = table(source, nnz(compare), error(1), error(2), error(3), ...
    VariableNames=["Reference","ComparedRocks","LengthMaeCm","WidthMaeCm","HeightMaeCm"]);
end

function prepareOutput(outputDir, inputDirs)
output = string(java.io.File(char(outputDir)).getCanonicalPath());
for directory = inputDirs
    input = string(java.io.File(char(directory)).getCanonicalPath());
    if startsWith(output+filesep,input+filesep,IgnoreCase=ispc)
        error("rockseg:OutputLocation", "Choose an output directory outside the dataset and saved masks.");
    end
end
if isfolder(outputDir)
    entries = dir(outputDir);
    if any(~ismember(string({entries.name}),[".",".."]))
        error("rockseg:OutputExists", "Choose a fresh output directory: %s",outputDir);
    end
else
    mkdir(outputDir);
end
end
