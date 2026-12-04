function writeDepthComparison(path, rgb, depth, labels, validDepth, measurements, frameId)
%WRITEDEPTHCOMPARISON Draw directly corresponding RGB and depth views.

fig = figure(Visible="off",Color="white",Position=[20,20,1510,520]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,1,2,TileSpacing="compact",Padding="compact");
ink = [0.12,0.17,0.23];
title(layout,"Frame " + frameId,Color=ink,FontWeight="bold",FontSize=15);
left = nexttile(layout);
imshow(rgb,Parent=left);
title(left,"Mask R-CNN",Color=ink,FontSize=13);
hold(left,"on");

right = nexttile(layout);
imagesc(right,depth,AlphaData=double(validDepth));
right.Color = [0.84,0.87,0.88];
axis(right,"image");
axis(right,"off");
title(right,"Registered depth",Color=ink,FontSize=13);
colormap(right,turbo(256));
pixels = find(validDepth);
if ~isempty(pixels)
    sample = pixels(1:max(1,floor(numel(pixels)/100000)):end);
    limits = prctile(double(depth(sample)),[2,98]);
    if limits(2) > limits(1)
        clim(right,limits);
    end
end
bar = colorbar(right);
bar.Label.String = "Optical-axis depth (m)";
bar.Label.Color = ink;
bar.Color = ink;
hold(right,"on");

instances = regionprops(labels,"Centroid","BoundingBox");
imageSize = size(depth);
for rock = 1:numel(instances)
    boundary = bwboundaries(labels==rock,8,"noholes");
    for index = 1:numel(boundary)
        yx = boundary{index};
        plot(left,yx(:,2),yx(:,1),Color=[0.35,0.96,0.82],LineWidth=1.15);
        plot(right,yx(:,2),yx(:,1),Color="white",LineWidth=0.8);
    end
    number = "#" + rock;
    caption = number;
    values = measurements{rock,["LengthCm","WidthCm","HeightCm"]};
    if numel(instances) <= 12 && all(isfinite(values))
        caption = [number; string(sprintf("%.1f x %.1f x %.1f cm",values))];
    end
    labelNear(left,instances(rock),caption,imageSize);
    labelNear(right,instances(rock),number,imageSize);
end

exportgraphics(layout,path,Resolution=145,BackgroundColor="white");
end

function labelNear(ax, instance, caption, imageSize)
bounds = instance.BoundingBox;
extraLines = numel(caption)-1;
gap = (0.026 + 0.022 * extraLines) * imageSize(1);
margin = (0.026 + 0.082 * extraLines) * imageSize(2);
centerX = instance.Centroid(1);
labelX = min(max(centerX,margin),imageSize(2)-margin);
edgeY = bounds(2);
labelY = edgeY-gap;
if labelY < gap
    edgeY = bounds(2)+bounds(4);
    labelY = edgeY+gap;
end
labelY = min(max(labelY,gap),imageSize(1)-gap);
plot(ax,[centerX,labelX],[edgeY,labelY],Color="white",LineWidth=0.7);
text(ax,labelX,labelY,caption,Color="white",BackgroundColor=[0.08,0.15,0.19], ...
    FontSize=8,FontWeight="bold",HorizontalAlignment="center",VerticalAlignment="middle", ...
    Interpreter="none",Margin=2);
end
