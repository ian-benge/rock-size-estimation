function reportFile = write_rgb_report(outputDir)
%WRITE_RGB_REPORT Build a local results gallery from a completed run.

arguments
    outputDir (1, 1) string
end

run = jsondecode(fileread(fullfile(outputDir, "run.json")));
scores = readtable(fullfile(outputDir, "per_crop.csv"), TextType="string");
summary = readtable(fullfile(outputDir, "summary.csv"), TextType="string");
[methods, names] = methodNames(run);
frames = run.settings.frames;
frameNumbers = str2double(string(scores.Frame));

reportFile = fullfile(outputDir, "index.html");
[file, message] = fopen(reportFile, "w", "n", "UTF-8");
if file < 0
    error("rockseg:ReportOutput", "%s", message);
end
cleanup = onCleanup(@() fclose(file));

writePageStart(file);
[~, runName] = fileparts(outputDir);
fprintf(file, '<header><h1>RGB segmentation results</h1><p>%s</p>\n', escape(runName));
fprintf(file, ['<p>A matched rock has a one-to-one mask match at IoU &ge; %.2f. ' ...
    'Mean IoU measures overlap for matched rocks. F1 accounts for missed rocks and false detections.</p>\n'], ...
    run.settings.matchIoU);
fprintf(file, '<nav aria-label="Frame navigation">');
for frame = frames(:)'
    id = escape(frame.id);
    fprintf(file, '<a href="#frame-%s">Frame %s</a>', id, id);
end
fprintf(file, '<a href="#summary">Overall scores</a></nav></header>\n');

for frame = frames(:)'
    id = string(frame.id);
    folder = "frame_" + id;
    frameScores = scores(frameNumbers == str2double(id), :);
    fprintf(file, '<section class="frame" id="frame-%s"><h2>Frame %s <span>%s</span></h2>\n', ...
        escape(id), escape(id), escape(splitName(frame.split)));
    fprintf(file, '<p class="links"><a href="%s/comparison.png">Open original comparison</a></p>\n', escape(folder));
    fprintf(file, '<div class="references">\n');
    writeReference(file, outputDir, folder, "input_rgb.png", "Input RGB");
    writeReference(file, outputDir, folder, "reference_overlay.png", "Hand-traced reference");
    fprintf(file, '</div><div class="outputs">\n');

    for method = 1:numel(methods)
        metrics = frameScores(frameScores.Method == methods(method), :);
        writeMethod(file, folder + "/" + methods(method), names(method), metrics);
    end
    fprintf(file, '</div></section>\n');
end

writeSummary(file, summary, methods, names);
fprintf(file, '</main></body></html>\n');
end

function writeReference(file, outputDir, folder, filename, name)
if isfile(fullfile(outputDir, folder, filename))
    fprintf(file, '<figure><img src="%s" alt="%s" loading="lazy"><figcaption>%s</figcaption></figure>\n', ...
        escape(folder + "/" + filename), escape(name), escape(name));
end
end

function writeMethod(file, folder, name, metrics)
fprintf(file, ['<figure class="method"><a href="%s/overlay.png">' ...
    '<img src="%s/overlay.png" alt="%s outline overlay" loading="lazy"></a>' ...
    '<figcaption><h3>%s</h3>\n'], escape(folder), escape(folder), escape(name), escape(name));
if isempty(metrics)
    fprintf(file, '<p class="counts">Visual comparison</p>\n');
else
    fprintf(file, ['<dl><div><dt>Matched rocks</dt><dd>%d / %d</dd></div>' ...
        '<div><dt>F1</dt><dd>%s</dd></div><div><dt>Mean IoU</dt><dd>%s</dd></div></dl>\n'], ...
        metrics.Matches, metrics.References, decimal(metrics.F1), decimal(metrics.MeanIoU));
    fprintf(file, '<p class="counts">Missed %d &middot; False detections %d', ...
        metrics.Misses, metrics.FalseDetections);
    if ismember("NearComplete", string(metrics.Properties.VariableNames))
        fprintf(file, ' &middot; Near-complete %d', metrics.NearComplete);
    end
    fprintf(file, '</p>\n');
end
fprintf(file, ['<p class="links"><a href="%s/foreground.png">Foreground mask</a>' ...
    '<a href="%s/instances.json">Saved instances</a></p></figcaption></figure>\n'], ...
    escape(folder), escape(folder));
end

function writeSummary(file, summary, methods, names)
fprintf(file, ['<section id="summary"><h2>Overall held-out scores</h2>' ...
    '<p class="links"><a href="summary.csv">Summary CSV</a><a href="per_crop.csv">Per-crop CSV</a>' ...
    '<a href="matches.csv">Matched pairs</a></p><div class="table-wrap"><table><thead><tr>' ...
    '<th scope="col">Method</th><th scope="col">Matched rocks</th><th scope="col">Missed</th>' ...
    '<th scope="col">False detections</th><th scope="col">F1</th><th scope="col">Mean IoU</th>' ...
    '</tr></thead><tbody>\n']);
for method = 1:numel(methods)
    metrics = summary(summary.Method == methods(method), :);
    fprintf(file, ['<tr><th scope="row">%s</th><td>%d / %d</td><td>%d</td><td>%d</td>' ...
        '<td>%s</td><td>%s</td></tr>\n'], escape(names(method)), ...
        metrics.Matches, metrics.References, metrics.Misses, metrics.FalseDetections, ...
        decimal(metrics.F1), decimal(metrics.MeanIoU));
end
fprintf(file, '</tbody></table></div></section>\n');
end

function [methods, names] = methodNames(run)
if isfield(run.settings, "fixedMethods")
    methods = string({run.settings.fixedMethods.id});
    names = string({run.settings.fixedMethods.name});
else
    methods = ["otsu", "gradient", "sobel", "texture", "watershed"];
    names = ["Otsu", "Morphological gradient", "Sobel", "Local variance", "Watershed"];
    names(end) = "Watershed on " + names(methods == string(run.watershedBase));
end
end

function name = splitName(split)
switch string(split)
    case "evaluation"
        name = "Held-out evaluation";
    case "visual"
        name = "Visual comparison";
    otherwise
        name = split;
end
end

function value = decimal(number)
if isfinite(number)
    value = sprintf('%.3f', number);
else
    value = '&mdash;';
end
end

function value = escape(value)
value = replace(string(value), "&", "&amp;");
value = replace(value, ["<", ">", string(char(34))], ["&lt;", "&gt;", "&quot;"]);
end

function writePageStart(file)
markup = [
    "<!doctype html>"
    "<html lang=""en""><head><meta charset=""utf-8"">"
    "<meta name=""viewport"" content=""width=device-width, initial-scale=1"">"
    "<title>RGB segmentation results</title>"
    "<style>"
    ":root{color-scheme:light;--ink:#192c38;--muted:#4f6472;--line:#dce4e7;--link:#086176}"
    "*{box-sizing:border-box}"
    "body{margin:0;background:#f4f7f7;color:var(--ink);font:16px/1.45 system-ui,sans-serif}"
    "main{max-width:1440px;margin:auto;padding:clamp(16px,3vw,44px)}"
    "h1,h2,h3,p,figure,dl,dd{margin:0} h1{font-size:clamp(26px,3vw,38px)}"
    "h2{font-size:24px} h2 span{color:var(--muted);font-size:.84rem;font-weight:600;text-transform:capitalize}"
    "h3{font-size:16px} header p{color:var(--muted);margin-top:8px;max-width:82ch}"
    "a{color:var(--link);text-underline-offset:3px} a:focus-visible{outline:2px solid var(--link);outline-offset:3px}"
    "nav,.links{display:flex;gap:8px 16px;flex-wrap:wrap}"
    "nav{margin-top:18px} nav a{border:1px solid var(--line);border-radius:5px;background:white;padding:5px 9px}"
    "section{margin-top:28px;padding-top:22px;border-top:1px solid var(--line)}"
    ".references,.outputs{display:grid;gap:12px;margin-top:12px}"
    ".references{grid-template-columns:repeat(2,minmax(0,310px))} .references:empty{display:none}"
    ".outputs{grid-template-columns:repeat(3,minmax(0,1fr))}"
    "figure{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:white}"
    "img{display:block;width:100%;height:auto;aspect-ratio:8/5;object-fit:contain;background:#e7ecec}"
    "figcaption{padding:12px} .references figcaption{font-size:.9rem;color:var(--muted)}"
    "dl{margin:10px 0 8px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px}"
    "dt,.counts,.links{color:var(--muted);font-size:.8rem} dd{font-weight:650;font-variant-numeric:tabular-nums}"
    ".links{margin-top:7px} .table-wrap{overflow-x:auto;margin-top:10px}"
    "table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}"
    "td,th{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left}"
    "thead{background:#e7eff0}"
    "@media(max-width:900px){.outputs{grid-template-columns:repeat(2,minmax(0,1fr))}}"
    "@media(max-width:550px){.outputs,.references{grid-template-columns:minmax(0,1fr)}}"
    "</style></head><body><main>"
];
fprintf(file, '%s\n', join(markup, newline));
end
