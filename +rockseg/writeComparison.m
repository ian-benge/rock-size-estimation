function writeComparison(path, images, labels, frameTitle)
%WRITECOMPARISON Save a consistently labeled montage for one RGB crop.

rows = ceil(numel(images) / 3);
fig = figure(Visible="off", Color="white", Position=[20 20 1440 320*rows]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, rows, 3, TileSpacing="compact", Padding="compact");
ink = [0.12 0.17 0.23];
title(layout, frameTitle, Interpreter="none", Color=ink, FontSize=15, FontWeight="bold");
for index = 1:numel(images)
    ax = nexttile(layout);
    imshow(images{index}, Parent=ax);
    title(ax, labels(index), Interpreter="none", Color=ink, FontSize=12);
end
exportgraphics(layout, path, Resolution=150, BackgroundColor="white");
end
