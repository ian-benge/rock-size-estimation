function [stats, matches] = score(labels, reference, matchIoU, significantCoverage)
%SCORE Match instances and count substantial overlaps independently of matches.

predictionCount = double(max(labels, [], "all"));
referenceCount = numel(reference.touchingGroup);
scored = labels;
scored(reference.ignore) = 0;

counts = accumarray([double(reference.labels(:))+1, double(scored(:))+1], ...
    1, [referenceCount+1, predictionCount+1]);
intersections = counts(2:end, 2:end);
referenceAreas = sum(counts(2:end, :), 2);
predictionAreas = sum(counts(:, 2:end), 1);
unions = referenceAreas + predictionAreas - intersections;
ious = intersections ./ max(unions, 1);
eligible = ious >= matchIoU & intersections > 0;

pairs = zeros(0, 2);
if any(eligible, "all")
    % A single extra eligible match outweighs any gain in total IoU.
    reward = -ones(size(ious));
    reward(eligible) = min(referenceCount, predictionCount) + 1 + ious(eligible);
    pairs = matchpairs(reward, 0, "max");
end

matchedRef = pairs(:, 1);
matchedPrediction = pairs(:, 2);
matchedIoU = zeros(0, 1);
referenceCoverage = zeros(0, 1);
maskPrecision = zeros(0, 1);
if ~isempty(pairs)
    indices = sub2ind(size(ious), matchedRef, matchedPrediction);
    overlap = intersections(indices);
    matchedIoU = ious(indices);
    referenceCoverage = overlap ./ referenceAreas(matchedRef);
    maskPrecision = overlap ./ reshape(predictionAreas(matchedPrediction), [], 1);
end
matches = table(matchedRef, matchedPrediction, matchedIoU, referenceCoverage, maskPrecision, ...
    VariableNames=["ReferenceId", "PredictionId", "IoU", "ReferenceCoverage", "MaskPrecision"]);

significant = intersections ./ max(referenceAreas, 1) >= significantCoverage;
splitReferences = sum(significant, 2) > 1;
mergedPredictions = sum(significant, 1) > 1;
visiblePredictions = nnz(predictionAreas);
matched = height(matches);

groups = unique(reference.touchingGroup(reference.touchingGroup > 0));
predictionForReference = zeros(referenceCount, 1);
predictionForReference(matchedRef) = matchedPrediction;
separated = 0;
for group = groups(:)'
    members = reference.touchingGroup == group;
    assigned = predictionForReference(members);
    if all(assigned > 0) && ~any(splitReferences(members)) && ~any(mergedPredictions(assigned))
        separated = separated + 1;
    end
end

stats = struct( ...
    "References", referenceCount, ...
    "Predictions", visiblePredictions, ...
    "Matches", matched, ...
    "Misses", referenceCount - matched, ...
    "FalseDetections", visiblePredictions - matched, ...
    "Splits", nnz(splitReferences), ...
    "Merges", nnz(mergedPredictions), ...
    "TouchingGroups", numel(groups), ...
    "SeparatedGroups", separated, ...
    "IsolatedSplits", nnz(splitReferences & reference.touchingGroup == 0), ...
    "NearComplete", nnz(referenceCoverage >= 0.85 & maskPrecision >= 0.80), ...
    "CoverageSum", sum(referenceCoverage), ...
    "IoUSum", sum(matchedIoU));
end
