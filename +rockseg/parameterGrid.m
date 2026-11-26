function options = parameterGrid(method, settings)
%PARAMETERGRID Enumerate the settings to tune for one method.

base = struct("method", method, "channel", "gray", "polarity", "bright", ...
    "opening", 0, "closing", 0, "radius", 0, "window", 0);
switch method
    case "otsu"
        channels = string(settings.channels);
        polarities = string(settings.polarities);
        [c, p, o, z] = ndgrid(1:numel(channels), 1:numel(polarities), ...
            settings.openingRadii, settings.closingRadii);
        options = repmat(base, numel(c), 1);
        for index = 1:numel(options)
            options(index).channel = channels(c(index));
            options(index).polarity = polarities(p(index));
            options(index).opening = o(index);
            options(index).closing = z(index);
        end
    case {"gradient", "sobel"}
        radii = settings.gradientRadii;
        if method == "sobel"
            radii = 0;
        end
        [r, z] = ndgrid(radii, settings.edgeClosingRadii);
        options = repmat(base, numel(r), 1);
        for index = 1:numel(options)
            options(index).radius = r(index);
            options(index).closing = z(index);
        end
    case "texture"
        [w, o, z] = ndgrid(settings.varianceWindows, settings.openingRadii, settings.closingRadii);
        options = repmat(base, numel(w), 1);
        for index = 1:numel(options)
            options(index).window = w(index);
            options(index).opening = o(index);
            options(index).closing = z(index);
        end
end
end
