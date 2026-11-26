function overlay = outlineOverlay(rgb, labels, ignore)
%OUTLINEOVERLAY Draw each instance outline on a separate copy of RGB.

arguments
    rgb (:, :, 3) uint8
    labels (:, :) uint16
    ignore (:, :) logical = false(size(labels))
end

colors = uint8([103 243 196; 104 207 255; 238 252 116; 246 172 247]);
overlay = rgb;
for id = 1:double(max(labels, [], "all"))
    boundary = bwperim(labels == id, 8);
    color = colors(mod(id-1, size(colors, 1))+1, :);
    overlay = paintBoundary(overlay, boundary, color);
end
overlay = paintBoundary(overlay, bwperim(ignore, 8), uint8([243 167 85]));
end

function image = paintBoundary(image, boundary, color)
for channel = 1:3
    layer = image(:, :, channel);
    layer(boundary) = color(channel);
    image(:, :, channel) = layer;
end
end
