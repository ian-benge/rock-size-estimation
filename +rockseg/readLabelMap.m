function labels = readLabelMap(path, imageSize)
%READLABELMAP Read a crop-sized map of consecutive, exclusive instance IDs.

labels = imread(path);
if ~ismatrix(labels) || ~isequal(size(labels), imageSize) || ~isinteger(labels)
    error("rockseg:LabelMapFormat", "Expected a %d-by-%d integer label map in %s.", ...
        imageSize(2), imageSize(1), path);
end
ids = unique(labels(labels > 0));
if numel(ids) ~= double(max(labels, [], "all"))
    error("rockseg:LabelMapIDs", "Expected consecutive positive instance IDs in %s.", path);
end
labels = uint16(labels);
end
