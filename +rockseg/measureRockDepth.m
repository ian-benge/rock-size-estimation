function [results, validDepth] = measureRockDepth(depth, labels, cropOrigin, camera)
%MEASUREROCKDEPTH Estimate visible dimensions from each labeled rock's depth.

validDepth = isfinite(depth) & depth > 0;
if isfield(camera, "depth_near_m")
    validDepth = validDepth & depth >= camera.depth_near_m;
end
if isfield(camera, "depth_far_m")
    validDepth = validDepth & depth <= camera.depth_far_m;
end

up = [];
if isfield(camera, "world_from_optical_rotation")
    up = camera.world_from_optical_rotation(3, :);
end
instances = regionprops(labels, "PixelIdxList");
blank = struct("Rock", 0, "MaskPixels", 0, "ValidDepthFraction", 0, "MedianDepthM", NaN, ...
    "LengthCm", NaN, "WidthCm", NaN, "HeightCm", NaN, "SurfacePixels", 0, ...
    "GroundInlierFraction", NaN, "GroundRmsCm", NaN, "Clipped", false, "Status", "");
measurements = repmat(blank, numel(instances), 1);
stream = RandStream("mt19937ar", "Seed", 447);
imageSize = size(depth);

for id = 1:numel(instances)
    result = blank;
    pixels = instances(id).PixelIdxList;
    [row, column] = ind2sub(imageSize, pixels);
    result.Rock = id;
    result.MaskPixels = numel(pixels);
    result.Clipped = any(row == 1 | row == imageSize(1) | column == 1 | column == imageSize(2));
    good = validDepth(pixels);
    result.ValidDepthFraction = nnz(good) / numel(pixels);
    if any(good)
        result.MedianDepthM = median(double(depth(pixels(good))));
    end

    if result.ValidDepthFraction < 0.55 || nnz(good) < 24
        result.Status = "Insufficient depth";
    elseif isempty(camera)
        result.Status = "Camera intrinsics needed";
    else
        result = measureInstance(result, depth, labels, validDepth, row, column, ...
            cropOrigin, camera, up, stream);
    end
    measurements(id) = result;
end
results = struct2table(measurements);
end

function result = measureInstance(result, depth, labels, validDepth, row, column, ...
        cropOrigin, camera, up, stream)
radius = max(12, min(96, ceil(0.45 * sqrt(result.MaskPixels))));
rows = max(1,min(row)-radius):min(size(depth,1),max(row)+radius);
cols = max(1,min(column)-radius):min(size(depth,2),max(column)+radius);
patch = depth(rows, cols);
patchLabels = labels(rows, cols);
patchValid = validDepth(rows, cols);
mask = patchLabels == result.Rock;
origin = cropOrigin + [cols(1)-1, rows(1)-1];

distance = bwdist(mask);
span = max(max(row)-min(row), max(column)-min(column));
gap = max(2, ceil(0.03 * span));
band = max(0.20, 0.23 * result.MedianDepthM);
ring = distance >= gap & distance <= radius & patchLabels == 0 & patchValid ...
    & abs(patch - result.MedianDepthM) <= band;
ringPixels = find(ring);
if numel(ringPixels) > 1800
    ringPixels = ringPixels(round(linspace(1,numel(ringPixels),1800)));
end
[r,c] = ind2sub(size(patch), ringPixels);
ground = rockseg.backProjectDepth(r, c, patch(ringPixels), origin, camera);
[center, normal, fraction, rms] = fitGround(ground, up, stream);
result.GroundInlierFraction = fraction;
result.GroundRmsCm = 100 * rms;
if isempty(normal)
    result.Status = "Weak local ground fit";
    return
end

pixels = find(mask & patchValid);
[r,c] = ind2sub(size(patch), pixels);
points = rockseg.backProjectDepth(r, c, patch(pixels), origin, camera) - center;
height = points * normal';
aboveGround = height > max(0.005, 2*rms);
keep = false(size(pixels));
keep(aboveGround) = dominantSurface(patch, pixels(aboveGround), camera.intrinsics);
result.SurfacePixels = nnz(keep);
if result.SurfacePixels < 24
    result.Status = "Little surface above ground";
    return
end
[~, axisIndex] = min(abs(normal));
axis = zeros(1, 3);
axis(axisIndex) = 1;
along = cross(normal, axis);
along = along / norm(along);
across = cross(normal, along);
footprint = points(keep, :) * [along', across'];
dimensions = rectangleSize(footprint);
if any(~isfinite(dimensions))
    result.Status = "Thin surface support";
    return
end

result.LengthCm = 100 * dimensions(1);
result.WidthCm = 100 * dimensions(2);
result.HeightCm = 100 * prctile(height(keep), 98);
result.Status = "Visible estimate";
if result.Clipped
    result.Status = "Clipped at image or crop edge";
elseif result.SurfacePixels < 0.65 * nnz(aboveGround)
    result.Status = "Fragmented visible surface";
end
end

function keep = dominantSurface(depth, pixels, intrinsics)
keep = false(size(pixels));
if isempty(pixels)
    return
end

% Adjacent image pixels can straddle a silhouette and land far apart.
% Allow a wider depth step as a pixel covers more ground at longer range.
ids = zeros(size(depth));
ids(pixels) = 1:numel(pixels);
steps = max(0.015, 5 * depth / min(intrinsics.fx,intrinsics.fy));
left = ids(:,1:end-1);
right = ids(:,2:end);
horizontal = left > 0 & right > 0 & abs(diff(depth,1,2)) <= ...
    min(steps(:,1:end-1),steps(:,2:end));
top = ids(1:end-1,:);
bottom = ids(2:end,:);
vertical = top > 0 & bottom > 0 & abs(diff(depth,1,1)) <= ...
    min(steps(1:end-1,:),steps(2:end,:));
adjacency = graph([left(horizontal); top(vertical)], [right(horizontal); bottom(vertical)], ...
    [], numel(pixels));
component = conncomp(adjacency);
[~, largest] = max(accumarray(component(:),1));
keep = component(:) == largest;
end

function [center, normal, fraction, rms] = fitGround(points, up, stream)
center = [];
normal = [];
fraction = NaN;
rms = NaN;
count = size(points, 1);
if count < 36
    return
end

tolerance = 0.012;
best = false(count, 1);
bestCount = 0;
bestError = Inf;
for iteration = 1:120
    triangle = points(randperm(stream, count, 3), :);
    vector = cross(triangle(2,:)-triangle(1,:), triangle(3,:)-triangle(1,:));
    if norm(vector) < 1e-8
        continue
    end
    vector = vector / norm(vector);
    if ~isempty(up) && abs(dot(vector,up)) < cosd(35)
        continue
    end
    residual = abs((points-triangle(1,:)) * vector');
    inliers = residual <= tolerance;
    matches = nnz(inliers);
    if matches < bestCount || matches == 0
        continue
    end
    error = mean(residual(inliers));
    if matches > bestCount || error < bestError
        best = inliers;
        bestCount = matches;
        bestError = error;
    end
end

fraction = bestCount / count;
if bestCount < 36 || fraction < 0.50
    return
end
support = points(best, :);
center = mean(support, 1);
[~, spread, axes] = svd(support-center, "econ");
if spread(2,2) / sqrt(bestCount) < 0.005
    return
end
vector = axes(:,end)';
if isempty(up)
    up = -center / norm(center);
end
if dot(vector,up) < 0
    vector = -vector;
end
normal = vector;
rms = sqrt(mean(((support-center) * normal').^2));
end

function dimensions = rectangleSize(points)
dimensions = [NaN, NaN];
points = unique(points, "rows");
if size(points,1) < 3 || rank(points-mean(points,1)) < 2
    return
end

hull = points(convhull(points), :);
edges = diff(hull);
bestArea = Inf;
for angle = atan2(edges(:,2),edges(:,1))'
    c = cos(angle);
    s = sin(angle);
    rotated = hull * [c, -s; s, c];
    span = max(rotated,[],1) - min(rotated,[],1);
    area = prod(span);
    if area < bestArea
        bestArea = area;
        dimensions = sort(span, "descend");
    end
end
end
