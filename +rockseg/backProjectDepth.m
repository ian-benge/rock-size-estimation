function points = backProjectDepth(row, column, depth, cropOrigin, camera)
%BACKPROJECTDEPTH Lift crop pixel centers into right/down/forward optical axes.

depth = double(depth(:));
intrinsics = camera.intrinsics;
u = column(:) - 1 + cropOrigin(1) + camera.pixel_center_offset;
v = row(:) - 1 + cropOrigin(2) + camera.pixel_center_offset;
points = [(u-intrinsics.cx).*depth/intrinsics.fx, ...
    (v-intrinsics.cy).*depth/intrinsics.fy, depth];
end
