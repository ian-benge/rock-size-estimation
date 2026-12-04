function [labels, raw, foreground] = segment(gray, labB, parameters, minimumArea, chromatic)
%SEGMENT Threshold one RGB-derived feature and label its foreground.

switch string(parameters.method)
    case "otsu"
        channel = gray;
        if parameters.channel == "lab_b"
            channel = labB;
        end
        raw = threshold(channel, parameters.polarity, 1);
        foreground = cleanRegions(raw, parameters.opening, parameters.closing);
    case "texture"
        variance = stdfilt(gray, true(parameters.window)).^2;
        raw = threshold(variance, "bright", 1);
        foreground = cleanRegions(raw, parameters.opening, parameters.closing);
    case {"gradient", "sobel"}
        if parameters.method == "gradient"
            element = strel("disk", parameters.radius, 0);
            response = imdilate(gray, element) - imerode(gray, element);
        else
            response = imgradient(gray, "sobel");
        end
        raw = threshold(response, "bright", 1);
        foreground = enclosedRegions(raw, parameters.closing);
    case "chroma_sobel"
        response = (1-parameters.grayWeight) * chromatic.chromaEdges + ...
            parameters.grayWeight * chromatic.grayEdges;
        raw = threshold(response, "bright", parameters.thresholdMultiplier);
        foreground = enclosedRegions(raw, parameters.closing);
    case "soil_regions"
        seed = chromatic.soilDistance >= parameters.high;
        raw = chromatic.soilDistance >= parameters.low;
        support = imclose(raw, strel("disk", parameters.closing, 0));
        if parameters.maximumGrowth > 0
            support = support & bwdist(seed) <= parameters.maximumGrowth;
        end
        foreground = imfill(imreconstruct(seed & support, support, 8), 4, "holes");
        if parameters.opening > 0
            foreground = imopen(foreground, strel("disk", parameters.opening, 0));
        end
    otherwise
        error("rockseg:UnknownMethod", "Unknown method: %s", parameters.method);
end

foreground = bwareaopen(foreground, minimumArea, 8);
if parameters.method == "soil_regions" && parameters.watershedProminence > 0
    labels = rockseg.watershedLabels(foreground, parameters.watershedProminence, minimumArea);
    foreground = labels > 0;
else
    labels = uint16(bwlabel(foreground, 8));
end
end

function mask = threshold(response, polarity, multiplier)
low = min(response, [], "all");
high = max(response, [], "all");
if high <= low + eps(high)
    mask = false(size(response));
    return
end

scaled = (response - low) / (high - low);
level = multiplier * graythresh(scaled);
mask = scaled > level;
if polarity == "dark"
    mask = scaled <= level;
end
end

function foreground = enclosedRegions(raw, closing)
edge = imclose(raw, strel("disk", closing, 0));
filled = imfill(edge, 4, "holes");
% Keep only components that enclose an interior.
foreground = imreconstruct(filled & ~edge, filled, 8);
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
