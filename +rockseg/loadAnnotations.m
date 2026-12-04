function annotations = loadAnnotations(settings, folder)
%LOADANNOTATIONS Load the RGB-derived outline sets relative to the manifest.

files = "reference_polygons.json";
if isfield(settings, "referenceFiles")
    files = reshape(string(settings.referenceFiles), 1, []);
end
frames = struct("id", {}, "polygons", {});
for file = files
    source = jsondecode(fileread(fullfile(folder, file)));
    frames = [frames; source.frames(:)]; %#ok<AGROW>
end
annotations = struct("frames", frames);
end
