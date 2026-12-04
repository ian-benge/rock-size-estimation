function tests = testRgbExperiment
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
project = fileparts(fileparts(mfilename("fullpath")));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(project));
end

function testExactMatchAndIgnore(testCase)
reference = pairedSquares;
prediction = reference.labels;
reference.ignore(12:15, 2:5) = true;
prediction(reference.ignore) = 3;
prediction(12:15, 8:11) = 4;

[stats, pairs] = rockseg.score(prediction, reference, 0.50, 0.20);
verifyEqual(testCase, [stats.Matches, stats.Misses, stats.FalseDetections], [2, 0, 1]);
verifyEqual(testCase, [stats.TouchingGroups, stats.SeparatedGroups], [1, 1]);
verifyEqual(testCase, pairs.IoU, [1; 1]);
end

function testSplitAndMergeAtMinimumIoU(testCase)
reference = pairedSquares;
prediction = reference.labels;
prediction(3:8, 6:8) = 3;
[stats, pairs] = rockseg.score(prediction, reference, 0.50, 0.20);
verifyEqual(testCase, [stats.Matches, stats.Splits, stats.Merges, stats.SeparatedGroups], [2, 1, 0, 0]);
verifyEqual(testCase, sort(pairs.IoU), [0.5; 1]);

prediction = uint16(reference.labels > 0);
[stats, pairs] = rockseg.score(prediction, reference, 0.50, 0.20);
verifyEqual(testCase, [stats.Matches, stats.Misses, stats.Splits, stats.Merges], [1, 1, 0, 1]);
verifyEqual(testCase, pairs.IoU, 0.5);
end

function testMatchCountTakesPriority(testCase)
reference = struct("labels", uint16([ones(1, 100); 2*ones(1, 100)]), ...
    "ignore", false(2, 100), "touchingGroup", [0; 0]);
prediction = zeros(2, 100, "uint16");
prediction(1, 1:85) = 1;
prediction(2, 1:12) = 1;
prediction(1, 86:end) = 2;

[stats, pairs] = rockseg.score(prediction, reference, 0.06, 0.20);
verifyEqual(testCase, stats.Matches, 2);
pairs = sortrows(pairs, "ReferenceId");
verifyEqual(testCase, pairs.PredictionId, [2; 1]);
end

function testEmptyPredictionsAndReferences(testCase)
reference = pairedSquares;
empty = zeros(size(reference.labels), "uint16");
stats = rockseg.score(empty, reference, 0.50, 0.20);
verifyEqual(testCase, [stats.Misses, stats.FalseDetections, stats.Matches], [2, 0, 0]);

reference.labels = empty;
reference.touchingGroup = zeros(0, 1);
stats = rockseg.score(empty, reference, 0.50, 0.20);
verifyEqual(testCase, [stats.Misses, stats.FalseDetections, stats.Matches], [0, 0, 0]);
end

function testNearCompleteRequiresCoverageAndPrecision(testCase)
marks = zeros(20, 40, "uint16");
marks(4:13, 3:12) = 1;
marks(4:13, 20:29) = 2;
reference = struct("labels", marks, "ignore", false(size(marks)), "touchingGroup", [0; 0]);
prediction = marks;
prediction(4:6, 3:12) = 0;
prediction(4:13, 30:32) = 2;

[stats, pairs] = rockseg.score(prediction, reference, 0.50, 0.20);
verifyEqual(testCase, stats.Matches, 2);
verifyEqual(testCase, stats.NearComplete, 0);
pairs = sortrows(pairs, "ReferenceId");
verifyEqual(testCase, pairs.ReferenceCoverage, [0.7; 1], AbsTol=1e-12);
verifyEqual(testCase, pairs.MaskPrecision, [1; 100/130], AbsTol=1e-12);
stats = rockseg.score(marks, reference, 0.50, 0.20);
verifyEqual(testCase, stats.NearComplete, 2);
end

function testColorSeedsRecoverWeakerRockPixels(testCase)
signal = zeros(40, 40);
signal(10:27, 8:28) = 7;
signal(13:24, 12:25) = 10;
signal(5:18, 34:39) = 7;
method = struct("method", "soil_regions", "high", 9, "low", 6, ...
    "closing", 1, "opening", 0, "maximumGrowth", 16, "watershedProminence", 0);
[labels, raw] = rockseg.segment([], [], method, 80, struct("soilDistance", signal));
verifyTrue(testCase, all(labels(10:27, 8:28) == 1, "all"));
verifyTrue(testCase, all(raw(5:18, 34:39), "all"));
verifyEqual(testCase, nnz(labels(5:18, 34:39)), 0);
end

function testReferenceSizeAndCropEdges(testCase)
polygons(1) = struct("role", "rock", "group", 0, ...
    "points", [4 4; 16 4; 16 16; 4 16]);
polygons(2) = struct("role", "rock", "group", 0, ...
    "points", [18 4; 22 4; 22 8; 18 8]);
polygons(3) = struct("role", "rock", "group", 0, ...
    "points", [0 20; 16 20; 16 32; 0 32]);

reference = rockseg.rasterizeReference(polygons, [40, 40], 80);
verifyEqual(testCase, nnz(reference.labels), 144);
verifyGreaterThan(testCase, nnz(reference.ignore), 80);
verifyFalse(testCase, any(reference.ignore & reference.labels > 0, "all"));
end

function testGradientFillsClosedInterior(testCase)
[x, y] = meshgrid(1:41);
disk = double((x-21).^2 + (y-21).^2 <= 9^2);
parameters = struct("method", "gradient", "radius", 1, "closing", 1);
[labels, raw] = rockseg.segment(disk, [], parameters, 80);
verifyFalse(testCase, raw(21, 21));
verifyEqual(testCase, labels(21, 21), uint16(1));

openEdge = double(x > 20);
labels = rockseg.segment(openEdge, [], parameters, 80);
verifyEqual(testCase, nnz(labels), 0);
end

function testFlatImageHasNoForeground(testCase)
parameters = struct("method", "otsu", "channel", "gray", "polarity", "dark", ...
    "opening", 0, "closing", 0);
labels = rockseg.segment(ones(32), [], parameters, 80);
verifyEqual(testCase, nnz(labels), 0);
end

function testWatershedSeparatesTouchingForeground(testCase)
[x, y] = meshgrid(1:71, 1:37);
left = (x-14).^2 + (y-19).^2 <= 9^2;
right = (x-30).^2 + (y-19).^2 <= 9^2;
isolated = (x-58).^2 + (y-19).^2 <= 9^2;
foreground = left | right | isolated;

labels = rockseg.watershedLabels(foreground, 2, 80);
verifyEqual(testCase, numel(unique(labels(labels > 0))), 3);
verifyGreaterThan(testCase, labels(19, 14), uint16(0));
verifyGreaterThan(testCase, labels(19, 30), uint16(0));
verifyNotEqual(testCase, labels(19, 14), labels(19, 30));
verifyFalse(testCase, any(labels(~foreground) > 0));
verifyEqual(testCase, nnz(labels == labels(19, 58)), nnz(isolated));
end

function reference = pairedSquares
marks = zeros(16, 18, "uint16");
marks(3:8, 3:8) = 1;
marks(3:8, 9:14) = 2;
reference = struct("labels", marks, "ignore", false(size(marks)), "touchingGroup", [1; 1]);
end
