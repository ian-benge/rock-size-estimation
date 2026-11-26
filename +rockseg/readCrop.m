function rgb = readCrop(rgbDir, frame, imageSize)
%READCROP Read and crop a native-resolution RGB frame.

path = fullfile(rgbDir, "frame_" + string(frame.id) + ".png");
if ~isfile(path)
    error("rockseg:MissingFrame", "Missing RGB frame: %s", path);
end

image = imread(path);
if ~isequal(size(image), [imageSize(2), imageSize(1), 3]) || ~isa(image, "uint8")
    error("rockseg:ImageFormat", "Expected a %d-by-%d 8-bit RGB image: %s", ...
        imageSize(1), imageSize(2), path);
end

crop = reshape(frame.crop, 1, []);
imageSize = reshape(imageSize, 1, []);
if any(crop(1:2) < 0) || any(crop(3:4) < 1) || ...
        any(crop ~= fix(crop)) || any(crop(1:2) + crop(3:4) > imageSize)
    error("rockseg:CropBounds", "Crop lies outside frame %s.", frame.id);
end

rgb = image(crop(2) + (1:crop(4)), crop(1) + (1:crop(3)), :);
end
