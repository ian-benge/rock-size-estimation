function writeJson(path, value)
%WRITEJSON Save the run or mask metadata as UTF-8 JSON.

[file, message] = fopen(path, "w", "n", "UTF-8");
if file < 0
    error("rockseg:WriteJson", "%s", message);
end
cleanup = onCleanup(@() fclose(file));
fprintf(file, "%s\n", jsonencode(value));
end
