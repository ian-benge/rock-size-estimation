function features = chromaticFeatures(rgb, gray, sigma)
%CHROMATICFEATURES Measure color edges and deviations from the dominant soil.

pixels = im2double(rgb);
red = pixels(:, :, 1) + 0.02;
green = imgaussfilt(log((pixels(:, :, 2) + 0.02) ./ red), sigma);
blue = imgaussfilt(log((pixels(:, :, 3) + 0.02) ./ red), sigma);
grayEdges = imgradient(gray, "sobel");
chromaEdges = hypot(imgradient(green, "sobel"), imgradient(blue, "sobel"));
features = struct( ...
    "grayEdges", grayEdges / max(prctile(grayEdges(:), 95), eps), ...
    "chromaEdges", chromaEdges / max(prctile(chromaEdges(:), 95), eps), ...
    "soilDistance", soilDistance(gray, green, blue));
end

function distance = soilDistance(gray, green, blue)
% Fit the dominant soil color at each brightness, downweighting color outliers.
brightness = log(max(gray(:), 0.035));
brightness = brightness - median(brightness);
indices = (1:9:numel(brightness))';
sample = brightness(indices);
design = [ones(size(sample)), sample, sample.^2];
chroma = [green(indices), blue(indices)];

weights = ones(size(sample));
for pass = 1:6
    weightedDesign = design .* sqrt(weights);
    coefficients = (weightedDesign' * weightedDesign + diag([eps, 0.05, 0.05])) \ ...
        (weightedDesign' * (chroma .* sqrt(weights)));
    residual = chroma - design * coefficients;
    outlier = sqrt(sum((residual ./ robustScale(residual)).^2, 2));
    weights = min(1, 2 ./ max(outlier, eps)).^2;
end

expected = [ones(size(brightness)), brightness, brightness.^2] * coefficients;
residual = [green(:), blue(:)] - expected;
scaled = residual ./ robustScale(residual);
distance = reshape(hypot(scaled(:, 1), scaled(:, 2)), size(gray));
end

function scale = robustScale(values)
scale = max(1.4826 * median(abs(values - median(values, 1)), 1), 0.004);
end
