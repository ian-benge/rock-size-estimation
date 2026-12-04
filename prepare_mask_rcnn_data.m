function prepare_mask_rcnn_data(rgbDir, dataDir, experimentFile)
%PREPARE_MASK_RCNN_DATA Export RGB crops and the training/calibration masks.

arguments
    rgbDir (1, 1) string
    dataDir (1, 1) string
    experimentFile (1, 1) string = "rgb_mask_rcnn.json"
end

settings = jsondecode(fileread(experimentFile));
out = string(java.io.File(char(dataDir)).getCanonicalPath());
input = string(java.io.File(char(rgbDir)).getCanonicalPath());
if startsWith(out + filesep, input + filesep, IgnoreCase=ispc)
    error("rockseg:OutputLocation", "Choose a data directory outside the RGB input directory.");
end
annotations = rockseg.loadAnnotations(settings, fileparts(experimentFile));
if ~isfolder(dataDir)
    mkdir(dataDir);
end

ids = string({annotations.frames.id});
for frame = settings.frames(:)'
    rgb = rockseg.readCrop(rgbDir, frame, settings.imageSize);
    filename = "frame_" + string(frame.id);
    imwrite(rgb, fullfile(dataDir, filename + "_rgb.png"));
    if any(string(frame.split) == ["training", "calibration"])
        entry = annotations.frames(ids == frame.id);
        reference = rockseg.rasterizeReference(entry.polygons, [size(rgb,1), size(rgb,2)], settings.minimumArea);
        imwrite(reference.labels, fullfile(dataDir, filename + "_labels.png"));
        imwrite(reference.ignore, fullfile(dataDir, filename + "_ignore.png"));
        fprintf("%s %s has %d traced rocks.\n", filename, frame.split, numel(reference.touchingGroup));
    end
end

metadata = struct("frames", settings.frames, ...
    "minimumArea", settings.minimumArea, "matchIoU", settings.matchIoU);
rockseg.writeJson(fullfile(dataDir, "dataset.json"), metadata);
end
