function summary = run_rgb_experiment(rgbDir, outputDir, experimentFile, options)
%RUN_RGB_EXPERIMENT Tune and evaluate RGB-only rock instance segmentation.

arguments
    rgbDir (1, 1) string
    outputDir (1, 1) string = ""
    experimentFile (1, 1) string = ""
    options.LabelMapDirectory (1, 1) string = ""
end

project = string(fileparts(mfilename("fullpath")));
if experimentFile == ""
    experimentFile = fullfile(project, "rgb_experiment.json");
elseif ~isfile(experimentFile)
    error("rockseg:ExperimentFile", ...
        "Could not find %s. To make a tuning manifest, copy rgb_experiment.json to that name.", experimentFile);
end
settings = jsondecode(fileread(experimentFile));
fixed = isfield(settings, "fixedMethods");
if options.LabelMapDirectory ~= "" && ~isfolder(options.LabelMapDirectory)
    error("rockseg:LabelMapDirectory", "Saved labels were not found in %s.", options.LabelMapDirectory);
end
if outputDir == ""
    if fixed
        outputDir = fullfile(project, "outputs", "rgb-refinement");
    else
        outputDir = fullfile(project, "outputs", "rgb");
    end
end
experimentFolder = fileparts(experimentFile);
annotations = rockseg.loadAnnotations(settings, experimentFolder);
scenes = loadScenes(rgbDir, settings, annotations);
prepareOutput(rgbDir, outputDir);

splits = string({settings.frames.split});
if fixed
    methods = string({settings.fixedMethods.id});
    names = string({settings.fixedMethods.name});
    selected = {settings.fixedMethods.parameters};
    tuning = table;
    watershedBase = [];
else
    families = ["otsu", "gradient", "sobel", "texture"];
    methods = [families, "watershed"];
    names = ["Otsu", "Morphological gradient", "Sobel", "Local variance", "Watershed"];
    [parameters, tuning, watershedBase] = tune(families, scenes(splits == "tuning"), settings);
    selected = num2cell(parameters);
end

scores = cell(numel(scenes), numel(methods));
matches = cell(size(scores));
for index = 1:numel(scenes)
    scene = scenes(index);
    frame = string(scene.frame.id);
    destination = fullfile(outputDir, "frame_" + frame);
    mkdir(destination);
    fprintf("Processing frame %s (%s).\n", frame, scene.frame.split);

    imwrite(scene.rgb, fullfile(destination, "input_rgb.png"));
    comparisonImages = {scene.rgb};
    panelNames = "Input RGB";
    if ~isempty(scene.reference)
        referenceOverlay = rockseg.outlineOverlay(scene.rgb, scene.reference.labels, scene.reference.ignore);
        imwrite(referenceOverlay, fullfile(destination, "reference_overlay.png"));
        if fixed
            comparisonImages{end+1} = referenceOverlay;
            panelNames(end+1) = "Hand-traced reference";
        end
    end

    panels = cell(1, numel(methods));
    foregrounds = cell(1, numel(selected));
    for method = 1:numel(methods)
        methodDir = fullfile(destination, methods(method));
        mkdir(methodDir);
        if method <= numel(selected)
            parameters = selected{method};
            switch string(parameters.method)
                case "label_map"
                    folder = options.LabelMapDirectory;
                    if folder == ""
                        folder = fullfile(experimentFolder, parameters.folder);
                    end
                    path = fullfile(folder, "frame_" + frame + ".png");
                    labels = rockseg.readLabelMap(path, [size(scene.rgb,1), size(scene.rgb,2)]);
                    foregrounds{method} = labels > 0;
                case "watershed"
                    base = find(methods(1:method-1) == string(parameters.source), 1);
                    if isempty(base)
                        error("rockseg:WatershedSource", "Put the watershed source %s before %s.", ...
                            parameters.source, methods(method));
                    end
                    labels = rockseg.watershedLabels(foregrounds{base}, parameters.prominence, settings.minimumArea);
                    foregrounds{method} = labels > 0;
                otherwise
                    [labels, raw, foregrounds{method}] = rockseg.segment( ...
                        scene.gray, scene.labB, parameters, settings.minimumArea, scene.chromatic);
                    if ismember(string(parameters.method), ["otsu", "soil_regions"])
                        imwrite(raw, fullfile(methodDir, "raw.png"));
                    end
            end
        else
            labels = rockseg.watershedLabels(foregrounds{watershedBase}, ...
                settings.watershedProminence, settings.minimumArea);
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

    methodNames = names;
    if ~fixed
        methodNames(end) = names(end) + " on " + names(watershedBase);
    end
    rockseg.writeComparison(fullfile(destination, "comparison.png"), ...
        [comparisonImages, panels], [panelNames, methodNames], "Frame " + frame + " | " + splits(index));
end

scored = splits ~= "visual";
rows = addMetrics(struct2table(vertcat(scores{scored, :})));
summary = summarize(rows(rows.Split == "evaluation", :), methods);
if ~isempty(tuning)
    writetable(tuning, fullfile(outputDir, "tuning.csv"));
end
writetable(rows, fullfile(outputDir, "per_crop.csv"));
writetable(vertcat(matches{scored, :}), fullfile(outputDir, "matches.csv"));
writetable(summary, fullfile(outputDir, "summary.csv"));

record = struct("settings", settings, "matlabRelease", version("-release"));
if fixed
    record.candidate = settings.candidate;
    record.selected = selected;
    if options.LabelMapDirectory ~= ""
        record.labelMapDirectory = options.LabelMapDirectory;
    end
    test = summary(summary.Method == string(settings.candidate), :);
    fprintf("Locked candidate %s: %d near-complete masks, instance F1 %.3f.\n", ...
        settings.candidate, test.NearComplete, test.F1);
else
    winner = bestScore(summary.F1, summary.MeanIoU);
    record.selected = [selected{:}];
    record.watershedBase = families(watershedBase);
    record.recommendedMethod = methods(winner);
    fprintf("Held-out recommendation: %s (instance F1 %.3f).\n", names(winner), summary.F1(winner));
end
rockseg.writeJson(fullfile(outputDir, "run.json"), record);
report = write_rgb_report(outputDir);
fprintf("Open %s to view the results.\n", report);
disp(summary);
end

function scenes = loadScenes(rgbDir, settings, annotations)
if ~isfolder(rgbDir)
    error("rockseg:RGBDirectory", "RGB directory does not exist: %s", rgbDir);
end

frames = settings.frames;
annotationIds = string({annotations.frames.id});
useChroma = false;
useLab = true;
if isfield(settings, "fixedMethods")
    parameters = {settings.fixedMethods.parameters};
    useChroma = any(cellfun(@(p) any(string(p.method) == ["chroma_sobel", "soil_regions"]), parameters));
    useLab = any(cellfun(@(p) isfield(p, "channel") && string(p.channel) == "lab_b", parameters));
end
scenes = repmat(struct("frame", [], "rgb", [], "gray", [], "labB", [], "chromatic", [], "reference", []), ...
    numel(frames), 1);
for index = 1:numel(frames)
    frame = frames(index);
    rgb = rockseg.readCrop(rgbDir, frame, settings.imageSize);
    scenes(index).frame = frame;
    scenes(index).rgb = rgb;
    scenes(index).gray = imgaussfilt(im2double(rgb2gray(rgb)), settings.smoothingSigma);
    if useChroma
        scenes(index).chromatic = rockseg.chromaticFeatures(rgb, scenes(index).gray, settings.smoothingSigma);
    end
    if useLab
        lab = rgb2lab(rgb);
        scenes(index).labB = imgaussfilt(lab(:, :, 3), settings.smoothingSigma);
    end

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
    counts = zeros(numel(options), 6);
    for candidate = 1:numel(options)
        for scene = scenes(:)'
            labels = rockseg.segment(scene.gray, scene.labB, options(candidate), settings.minimumArea);
            score = rockseg.score(labels, scene.reference, settings.matchIoU, settings.significantCoverage);
            counts(candidate, :) = counts(candidate, :) + ...
                [score.References, score.Predictions, score.Matches, score.IoUSum, ...
                score.NearComplete, score.CoverageSum];
        end
    end

    tableCounts = array2table(counts, ...
        VariableNames=["References", "Predictions", "Matches", "IoUSum", "NearComplete", "CoverageSum"]);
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
    "Splits", "Merges", "TouchingGroups", "SeparatedGroups", "IsolatedSplits", ...
    "IoUSum", "NearComplete", "CoverageSum"];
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
rows.MeanCoverage = rows.CoverageSum ./ rows.References;
end

function index = bestScore(f1, meanIoU)
tied = find(f1 == max(f1));
quality = meanIoU(tied);
quality(isnan(quality)) = -Inf;
[~, best] = max(quality);
index = tied(best);
end
