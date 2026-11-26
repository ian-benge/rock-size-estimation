function reference = rasterizeReference(polygons, imageSize, minimumArea)
%RASTERIZEREFERENCE Convert hand-traced polygons into scored and ignored pixels.

labels = zeros(imageSize, "uint16");
ignore = false(imageSize);
touchingGroup = zeros(0, 1);
for index = 1:numel(polygons)
    polygon = polygons(index);
    x = polygon.points(:, 1);
    y = polygon.points(:, 2);
    if numel(x) < 3 || any(x < 0 | x >= imageSize(2) | y < 0 | y >= imageSize(1))
        error("rockseg:ReferenceBounds", "Invalid coordinates for polygon %d.", index);
    end

    mask = poly2mask(x+1, y+1, imageSize(1), imageSize(2));
    clipped = any(x == 0 | x == imageSize(2)-1 | y == 0 | y == imageSize(1)-1);
    if polygon.role == "ignore" || clipped
        ignore = ignore | mask;
        continue
    end
    if polygon.role ~= "rock"
        error("rockseg:ReferenceRole", "Unknown polygon role: %s", polygon.role);
    end

    % At a shared outline, the earlier polygon owns the overlapping pixels.
    mask = mask & labels == 0;
    if nnz(mask) < minimumArea
        ignore = ignore | mask;
        continue
    end

    touchingGroup(end+1, 1) = polygon.group; %#ok<AGROW>
    labels(mask) = numel(touchingGroup);
end

for group = unique(touchingGroup(touchingGroup > 0))'
    if nnz(touchingGroup == group) < 2
        error("rockseg:TouchingGroup", "Touching group %d needs at least two scored rocks.", group);
    end
end

reference = struct("labels", labels, "ignore", ignore & labels == 0, ...
    "touchingGroup", touchingGroup);
end
