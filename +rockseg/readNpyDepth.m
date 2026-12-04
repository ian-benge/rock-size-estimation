function depth = readNpyDepth(path)
%READNPYDEPTH Read a two-dimensional little-endian float32 NumPy depth map.

[file, message] = fopen(path, "r", "ieee-le");
if file < 0
    error("rockseg:DepthFile", "%s", message);
end
cleanup = onCleanup(@() fclose(file));
if ~isequal(fread(file, 6, "uint8")', [147, double('NUMPY')])
    error("rockseg:DepthFormat", "Invalid NumPy signature in %s.", path);
end

version = fread(file, 2, "uint8");
if numel(version) ~= 2 || ~ismember(version(1), [1, 2, 3])
    error("rockseg:DepthFormat", "Unsupported NumPy header in %s.", path);
end
if version(1) == 1
    headerLength = fread(file, 1, "uint16");
else
    headerLength = fread(file, 1, "uint32");
end
if isempty(headerLength) || headerLength > 65536
    error("rockseg:DepthFormat", "Invalid NumPy header length in %s.", path);
end
header = char(fread(file, headerLength, "uint8")');
shape = regexp(header, "'shape'\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)", "tokens", "once");
layout = regexp(header, "'fortran_order'\s*:\s*(False|True)", "tokens", "once");
if isempty(shape) || isempty(layout) || isempty(regexp(header, "'descr'\s*:\s*'<f4'", "once"))
    error("rockseg:DepthFormat", "Expected a two-dimensional little-endian float32 depth array in %s.", path);
end

dimensions = str2double(shape);
values = fread(file, prod(dimensions), "*single");
if numel(values) ~= prod(dimensions)
    error("rockseg:DepthFormat", "Truncated depth array in %s.", path);
end
if strcmp(layout{1}, "True")
    depth = reshape(values, dimensions);
else
    depth = reshape(values, fliplr(dimensions))';
end
end
