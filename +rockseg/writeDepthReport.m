function writeDepthReport(outputDir, name, calibrationSource, ids, measurements, validation, referenceCount)
%WRITEDEPTHREPORT Build the depth-only gallery and its per-rock dimensions.

path = fullfile(outputDir,"index.html");
[file,message] = fopen(path,"w","n","UTF-8");
if file < 0
    error("rockseg:ReportOutput","%s",message);
end
cleanup = onCleanup(@() fclose(file));

head = [
    "<!doctype html>"
    "<html lang=""en""><head><meta charset=""utf-8"">"
    "<meta name=""viewport"" content=""width=device-width,initial-scale=1"">"
    "<title>Mask R-CNN depth and size</title>"
    "<style>"
    ":root{color-scheme:light;--ink:#192c38;--muted:#4f6472;--line:#dce4e7;--link:#086176}"
    "*{box-sizing:border-box} body{margin:0;background:#f4f7f7;color:var(--ink);font:16px/1.45 system-ui,sans-serif}"
    "main{max-width:1440px;margin:auto;padding:clamp(16px,3vw,44px)}"
    "h1,h2,h3,p,figure{margin:0} h1{font-size:clamp(26px,3vw,38px)} h2{font-size:23px}"
    "header p,section p{color:var(--muted);max-width:90ch;margin-top:8px}"
    "a{color:var(--link);text-underline-offset:3px} a:focus-visible{outline:2px solid var(--link);outline-offset:3px}"
    "nav{display:flex;flex-wrap:wrap;gap:8px 12px;margin-top:16px}"
    "nav a{border:1px solid var(--line);border-radius:5px;background:white;padding:6px 9px}"
    "section{border-top:1px solid var(--line);margin-top:26px;padding-top:18px}"
    "figure{margin-top:12px;background:white;border:1px solid var(--line);border-radius:8px;overflow:hidden}"
    "img{display:block;width:100%;height:auto} .table-wrap{overflow-x:auto;margin-top:12px}"
    "table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}"
    "td,th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}"
    "thead{background:#e7eff0} td:last-child{min-width:160px}"
    "</style></head><body><main>"
];
fprintf(file,'%s\n',join(head,newline));
fprintf(file,'<header><h1>Mask R-CNN depth and size</h1><p>%s</p><p>%s</p>\n', ...
    escape(name),escape(calibrationSource));
fprintf(file,['<p>Depth is measured along the camera axis in meters. Rock numbers link the two views to the table. ' ...
    'Length and width describe the visible footprint, and height is measured above the fitted local ground.</p>' ...
    '<nav aria-label="Frame navigation">\n']);
for id = ids(:)'
    fprintf(file,'<a href="#frame-%s">Frame %s</a>',escape(id),escape(id));
end
fprintf(file,'<a href="measurements.csv">Measurements CSV</a>');
if ~isempty(validation)
    fprintf(file,'<a href="#validation">Sizing errors</a>');
end
fprintf(file,'</nav></header>\n');

for id = ids(:)'
    rows = measurements(measurements.Frame==id,:);
    fprintf(file,['<section id="frame-%s"><h2>Frame %s</h2><figure><a href="frame_%s.png">' ...
        '<img src="frame_%s.png" alt="Numbered Mask R-CNN outlines and matching depth" loading="lazy">' ...
        '</a></figure>\n'],escape(id),escape(id),escape(id),escape(id));
    writeMeasurements(file,rows);
    fprintf(file,'</section>\n');
end

if ~isempty(validation)
    matched = nnz(isfinite(measurements.ReferenceRock));
    fprintf(file,['<section id="validation"><h2>Pilot validation</h2><p>%d of %d reference rocks ' ...
        'matched at IoU &ge; 0.50. The mean absolute size errors below use matched rocks with usable, ' ...
        'unclipped estimates. The simulator records visible footprints along the model axes.</p>' ...
        '<p><a href="validation.csv">Validation CSV</a></p><div class="table-wrap"><table><thead><tr>' ...
        '<th>Comparison</th><th>Rocks</th><th>Length error (cm)</th><th>Width error (cm)</th>' ...
        '<th>Height error (cm)</th></tr></thead><tbody>\n'],matched,referenceCount);
    for index = 1:height(validation)
        row = validation(index,:);
        fprintf(file,'<tr><th scope="row">%s</th><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>\n', ...
            escape(row.Reference),row.ComparedRocks,number(row.LengthMaeCm,2), ...
            number(row.WidthMaeCm,2),number(row.HeightMaeCm,2));
    end
    fprintf(file,'</tbody></table></div></section>\n');
end
fprintf(file,'</main></body></html>\n');
end

function writeMeasurements(file, rows)
if isempty(rows)
    fprintf(file,'<p>Mask R-CNN found zero rocks in this frame.</p>\n');
    return
end
fprintf(file,['<div class="table-wrap"><table><thead><tr><th scope="col">Rock</th>' ...
    '<th scope="col">Median depth (m)</th><th scope="col">Length (cm)</th><th scope="col">Width (cm)</th>' ...
    '<th scope="col">Height (cm)</th><th scope="col">Valid depth</th><th scope="col">Status</th>' ...
    '</tr></thead><tbody>\n']);
for index = 1:height(rows)
    row = rows(index,:);
    status = row.Status;
    if row.Clipped && status ~= "Clipped at image or crop edge"
        status = status + " (at image or crop edge)";
    end
    fprintf(file,['<tr><th scope="row">#%d</th><td>%s</td><td>%s</td><td>%s</td><td>%s</td>' ...
        '<td>%.0f%%</td><td>%s</td></tr>\n'],row.Rock,number(row.MedianDepthM,2), ...
        number(row.LengthCm,1),number(row.WidthCm,1),number(row.HeightCm,1), ...
        100*row.ValidDepthFraction,escape(status));
end
fprintf(file,'</tbody></table></div>\n');
end

function value = number(value, precision)
if isfinite(value)
    value = sprintf("%.*f",precision,value);
else
    value = "&mdash;";
end
end

function value = escape(value)
value = replace(string(value),"&","&amp;");
value = replace(value,["<",">",string(char(34))],["&lt;","&gt;","&quot;"]);
end
