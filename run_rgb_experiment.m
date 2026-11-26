function summary = run_rgb_experiment(rgbDir, outputDir)
%RUN_RGB_EXPERIMENT Tune and evaluate RGB-only rock instance segmentation.

arguments
    rgbDir (1, 1) string
    outputDir (1, 1) string = ""
end

project = string(fileparts(mfilename("fullpath")));
if outputDir == ""
    outputDir = fullfile(project, "outputs", "rgb");
end
settings = jsondecode(fileread(fullfile(project, "rgb_experiment.json")));
annotations = jsondecode(fileread(fullfile(project, "reference_polygons.json")));
scenes = loadScenes(rgbDir, settings, annotations);
prepareOutput(rgbDir, outputDir);

families = ["otsu", "gradient", "sobel", "texture"];
names = ["Otsu", "Morphological gradient", "Sobel", "Local variance", "Watershed"];
methods = [families, "watershed"];
splits = string({settings.frames.split});
[selected, tuning, watershedBase] = tune(families, scenes(splits == "tuning"), settings);

scores = cell(numel(scenes), numel(methods));
matches = cell(size(scores));
for index = 1:numel(scenes)
    scene = scenes(index);
    frame = string(scene.frame.id);
    destination = fullfile(outputDir, "frame_" + frame);
    mkdir(destination);
    fprintf("Processing frame %s (%s).\n", frame, scene.frame.split);

    if ~isempty(scene.reference)
        overlay = rockseg.outlineOverlay(scene.rgb, scene.reference.labels, scene.reference.ignore);
        imwrite(overlay, fullfile(destination, "reference_overlay.png"));
    end

    panels = cell(1, numel(methods));
    foregrounds = cell(1, numel(families));
    for method = 1:numel(methods)
        if method <= numel(families)
            [labels, raw, foregrounds{method}] = rockseg.segment( ...
                scene.gray, scene.labB, selected(method), settings.minimumArea);
        else
            labels = rockseg.watershedLabels(foregrounds{watershedBase}, ...
                settings.watershedProminence, settings.minimumArea);
        end

        methodDir = fullfile(destination, methods(method));
        mkdir(methodDir);
        if methods(method) == "otsu"
            imwrite(raw, fullfile(methodDir, "raw.png"));
        end
        panels{method} = writeInstances(methodDir, scene, methods(method), labels);

        if ~isempty(scene.reference)
            [stats, pairs] = rockseg.score(labels, scene.reference, ...
                settings.matchIoU, settings.significantCoverage);
            stats.Frame = frame;
            stats.Split = splits(index);
            stats.Method = methods(method);
            scores{index, method} = stats;
            matches{index, method} = addvars(pairs, repmat(frame, height(pairs), 1), ...
                repmat(methods(method), height(pairs), 1), ...
                Before=1, NewVariableNames=["Frame", "Method"]);
        end
    end

    panelNames = ["Input RGB", names(1:end-1), names(end) + " on " + names(watershedBase)];
    rockseg.writeComparison(fullfile(destination, "comparison.png"), ...
        [{scene.rgb}, panels], panelNames, "Frame " + frame + " | " + splits(index));
end

scored = splits ~= "visual";
rows = addMetrics(struct2table(vertcat(scores{scored, :})));
summary = summarize(rows(rows.Split == "evaluation", :), methods);
winner = bestScore(summary.F1, summary.MeanIoU);
writetable(tuning, fullfile(outputDir, "tuning.csv"));
writetable(rows, fullfile(outputDir, "per_crop.csv"));
writetable(vertcat(matches{scored, :}), fullfile(outputDir, "matches.csv"));
writetable(summary, fullfile(outputDir, "summary.csv"));

record = struct("settings", settings, "selected", selected, ...
    "watershedBase", families(watershedBase), "recommendedMethod", methods(winner), ...
    "matlabRelease", version("-release"));
rockseg.writeJson(fullfile(outputDir, "run.json"), record);
fprintf("Held-out recommendation: %s (instance F1 %.3f).\n", names(winner), summary.F1(winner));
disp(summary);
end

function scenes = loadScenes(rgbDir, settings, annotations)
if ~isfolder(rgbDir)
    error("rockseg:RGBDirectory", "RGB directory does not exist: %s", rgbDir);
end

frames = settings.frames;
annotationIds = string({annotations.frames.id});
scenes = repmat(struct("frame", [], "rgb", [], "gray", [], "labB", [], "reference", []), ...
    numel(frames), 1);
for index = 1:numel(frames)
    frame = frames(index);
    rgb = rockseg.readCrop(rgbDir, frame, settings.imageSize);
    lab = rgb2lab(rgb);
    scenes(index).frame = frame;
    scenes(index).rgb = rgb;
    scenes(index).gray = imgaussfilt(im2double(rgb2gray(rgb)), settings.smoothingSigma);
    scenes(index).labB = imgaussfilt(lab(:, :, 3), settings.smoothingSigma);

    if frame.split ~= "visual"
        entry = annotations.frames(annotationIds == string(frame.id));
        if ~isscalar(entry)
            error("rockseg:ReferenceFrame", "Expected one set of reference polygons for frame %s.", frame.id);
        end
        scenes(index).reference = rockseg.rasterizeReference(entry.polygons, ...
            [size(rgb, 1), size(rgb, 2)], settings.minimumArea);
    end
end
end

function prepareOutput(rgbDir, outputDir)
rgbPath = string(java.io.File(char(rgbDir)).getCanonicalPath());
outPath = string(java.io.File(char(outputDir)).getCanonicalPath());
if startsWith(outPath + filesep, rgbPath + filesep, "IgnoreCase", ispc)
    error("rockseg:OutputLocation", "Choose an output directory outside the RGB input directory.");
end
if ~isfolder(outputDir)
    [created, message] = mkdir(outputDir);
    if ~created
        error("rockseg:OutputDirectory", "%s", message);
    end
    return
end

entries = dir(outputDir);
if any(~ismember(string({entries.name}), [".", ".."]))
    error("rockseg:OutputExists", "Choose an empty output directory: %s", outputDir);
end
end

function [selected, tuning, watershedBase] = tune(families, scenes, settings)
log = cell(1, numel(families));
chosenScores = zeros(numel(families), 2);
for method = 1:numel(families)
    options = rockseg.parameterGrid(families(method), settings);
    counts = zeros(numel(options), 4);
    for candidate = 1:numel(options)
        for scene = scenes(:)'
            labels = rockseg.segment(scene.gray, scene.labB, options(candidate), settings.minimumArea);
            score = rockseg.score(labels, scene.reference, settings.matchIoU, settings.significantCoverage);
            counts(candidate, :) = counts(candidate, :) + ...
                [score.References, score.Predictions, score.Matches, score.IoUSum];
        end
    end

    tableCounts = array2table(counts, ...
        VariableNames=["References", "Predictions", "Matches", "IoUSum"]);
    results = addMetrics([struct2table(options), tableCounts]);
    choice = bestScore(results.F1, results.MeanIoU);
    results.Selected = (1:height(results))' == choice;
    log{method} = results;
    selected(method) = options(choice); %#ok<AGROW>
    chosenScores(method, :) = [results.F1(choice), results.MeanIoU(choice)];
end

tuning = vertcat(log{:});
watershedBase = bestScore(chosenScores(:, 1), chosenScores(:, 2));
end

function overlay = writeInstances(destination, scene, method, labels)
overlay = rockseg.outlineOverlay(scene.rgb, labels);
imwrite(overlay, fullfile(destination, "overlay.png"));
imwrite(labels, fullfile(destination, "labels.png"));
imwrite(labels > 0, fullfile(destination, "foreground.png"));

maskDir = fullfile(destination, "masks");
mkdir(maskDir);
crop = reshape(scene.frame.crop, 1, []);
instances = repmat(struct("id", 0, "area", 0, "mask", "", "outline", []), ...
    double(max(labels, [], "all")), 1);
for id = 1:numel(instances)
    mask = labels == id;
    boundaries = bwboundaries(mask, 8, "noholes");
    rc = boundaries{1};
    xy = [rc(:, 2), rc(:, 1)] - 1 + crop(1:2);
    if any(xy(1, :) ~= xy(end, :))
        xy(end+1, :) = xy(1, :);
    end
    filename = sprintf("instance_%04d.png", id);
    imwrite(mask, fullfile(maskDir, filename));
    instances(id) = struct("id", id, "area", nnz(mask), ...
        "mask", "masks/" + filename, "outline", xy);
end

metadata = struct("frame", string(scene.frame.id), "method", method, ...
    "cropXYWH", crop, "instances", instances);
rockseg.writeJson(fullfile(destination, "instances.json"), metadata);
end

function summary = summarize(scores, methods)
columns = ["References", "Predictions", "Matches", "Misses", "FalseDetections", ...
    "Splits", "Merges", "TouchingGroups", "SeparatedGroups", "IsolatedSplits", "IoUSum"];
counts = zeros(numel(methods), numel(columns));
for index = 1:numel(methods)
    rows = scores(scores.Method == methods(index), columns);
    counts(index, :) = sum(table2array(rows), 1);
end

summary = array2table(counts, VariableNames=columns);
summary = addvars(summary, methods(:), Before=1, NewVariableNames="Method");
summary = addMetrics(summary);
end

function rows = addMetrics(rows)
rows.F1 = 2 .* rows.Matches ./ max(rows.References + rows.Predictions, 1);
rows.MeanIoU = rows.IoUSum ./ rows.Matches;
end

function index = bestScore(f1, meanIoU)
tied = find(f1 == max(f1));
quality = meanIoU(tied);
quality(isnan(quality)) = -Inf;
[~, best] = max(quality);
index = tied(best);
end
