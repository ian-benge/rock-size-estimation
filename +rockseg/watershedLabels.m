function labels = watershedLabels(foreground, prominence, minimumArea)
%WATERSHEDLABELS Split only within the foreground of each connected component.

components = bwconncomp(foreground, 8);
labels = zeros(size(foreground), "uint16");
nextId = 1;
for index = 1:components.NumObjects
    pixels = components.PixelIdxList{index};
    [rows, cols] = ind2sub(size(foreground), pixels);
    rowBase = min(rows) - 2;
    colBase = min(cols) - 2;
    patch = false(max(rows)-rowBase+1, max(cols)-colBase+1);
    patch(sub2ind(size(patch), rows-rowBase, cols-colBase)) = true;
    distance = bwdist(~patch);
    markers = imextendedmax(distance, prominence, 8) & patch;
    markerComponents = bwconncomp(markers, 8);

    pieces = {};
    if markerComponents.NumObjects > 1
        basins = watershed(imimposemin(-distance, markers, 8), 8);
        for basin = unique(basins(patch & basins > 0))'
            region = bwconncomp(patch & basins == basin, 8);
            keep = cellfun(@numel, region.PixelIdxList) >= minimumArea;
            pieces = [pieces, region.PixelIdxList(keep)]; %#ok<AGROW>
        end
    end

    if numel(pieces) < 2
        labels(pixels) = nextId;
        nextId = nextId + 1;
        continue
    end

    for piece = pieces
        [r, c] = ind2sub(size(patch), piece{1});
        labels(sub2ind(size(foreground), r+rowBase, c+colBase)) = nextId;
        nextId = nextId + 1;
    end
end
end
