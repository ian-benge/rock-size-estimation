function [labels, raw, foreground] = segment(gray, labB, parameters, minimumArea)
%SEGMENT Threshold one RGB-derived feature and label its foreground.

switch string(parameters.method)
    case "otsu"
        channel = gray;
        if parameters.channel == "lab_b"
            channel = labB;
        end
        raw = threshold(channel, parameters.polarity);
        foreground = cleanRegions(raw, parameters.opening, parameters.closing);
    case "texture"
        variance = stdfilt(gray, true(parameters.window)).^2;
        raw = threshold(variance, "bright");
        foreground = cleanRegions(raw, parameters.opening, parameters.closing);
    case {"gradient", "sobel"}
        if parameters.method == "gradient"
            element = strel("disk", parameters.radius, 0);
            response = imdilate(gray, element) - imerode(gray, element);
        else
            response = imgradient(gray, "sobel");
        end
        raw = threshold(response, "bright");
        edge = imclose(raw, strel("disk", parameters.closing, 0));
        filled = imfill(edge, 4, "holes");
        % Keep only components that enclose an interior.
        foreground = imreconstruct(filled & ~edge, filled, 8);
    otherwise
        error("rockseg:UnknownMethod", "Unknown method: %s", parameters.method);
end

foreground = bwareaopen(foreground, minimumArea, 8);
labels = uint16(bwlabel(foreground, 8));
end

function mask = threshold(response, polarity)
low = min(response, [], "all");
high = max(response, [], "all");
if high <= low + eps(high)
    mask = false(size(response));
    return
end

scaled = (response - low) / (high - low);
level = graythresh(scaled);
mask = scaled > level;
if polarity == "dark"
    mask = scaled <= level;
end
end

function foreground = cleanRegions(raw, opening, closing)
foreground = raw;
if opening > 0
    foreground = imopen(foreground, strel("disk", opening, 0));
end
if closing > 0
    foreground = imclose(foreground, strel("disk", closing, 0));
end
foreground = imfill(foreground, 4, "holes");
end
