function tests = testDepthSizing
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
project = fileparts(fileparts(mfilename("fullpath")));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(project));
end

function testNpyPreservesRowAndColumn(testCase)
path = tempname + ".npy";
testCase.addTeardown(@() delete(path));
file = fopen(path,"w","ieee-le");
header = '{''descr'': ''<f4'', ''fortran_order'': False, ''shape'': (2, 3), }';
padding = mod(-(10+numel(header)+1),64);
header = [header, repmat(' ',1,padding), newline];
fwrite(file,[147,double('NUMPY'),1,0],"uint8");
fwrite(file,numel(header),"uint16");
fwrite(file,header,"uint8");
fwrite(file,single([1,2,NaN,4,5,6]),"single");
fclose(file);

depth = rockseg.readNpyDepth(path);
verifyTrue(testCase,isequaln(depth,single([1,2,NaN;4,5,6])));
end

function testProjectionUsesFullFramePixelCenters(testCase)
camera = exampleCamera;
point = rockseg.backProjectDepth(3,5,2,[120,80],camera);
expected = [(124.5-150)*2/500,(82.5-120)*2/500,2];
verifyEqual(testCase,point,expected,AbsTol=1e-12);
end

function testGroundSuppressionAndPhysicalDimensions(testCase)
depth = 2*ones(120,140,"single");
depth(40:70,45:95) = 1.90;
labels = zeros(size(depth),"uint16");
labels(35:75,40:100) = 1;
result = rockseg.measureRockDepth(depth,labels,[70,50],exampleCamera);

verifyEqual(testCase,result.Status,"Visible estimate");
verifyEqual(testCase,result.SurfacePixels,51*31);
verifyEqual(testCase,[result.LengthCm,result.WidthCm,result.HeightCm],[19,11.4,10],AbsTol=1e-4);
end

function testDepthJumpSeparatesSurfaceFromMaskSpill(testCase)
depth = 2*ones(120,140,"single");
depth(40:70,45:95) = 1.90;
depth(40:70,96:110) = 1.985;
labels = zeros(size(depth),"uint16");
labels(35:75,40:113) = 1;
result = rockseg.measureRockDepth(depth,labels,[70,50],exampleCamera);

verifyEqual(testCase,result.Status,"Visible estimate");
verifyEqual(testCase,result.SurfacePixels,51*31);
verifyEqual(testCase,[result.LengthCm,result.WidthCm,result.HeightCm],[19,11.4,10],AbsTol=1e-4);
end

function testPreviewAndClippedSparseMasks(testCase)
depth = ones(60,60,"single");
labels = zeros(size(depth),"uint16");
labels(20:39,20:39) = 1;
preview = rockseg.measureRockDepth(depth,labels,[0,0],struct([]));
verifyEqual(testCase,preview.MedianDepthM,1);
verifyTrue(testCase,isnan(preview.WidthCm));
verifyEqual(testCase,preview.Status,"Camera intrinsics needed");

labels(1:10,1:12) = 2;
depth(1:10,1:12) = NaN;
result = rockseg.measureRockDepth(depth,labels,[0,0],exampleCamera);
verifyTrue(testCase,result.Clipped(2));
verifyTrue(testCase,isnan(result.HeightCm(2)));
verifyEqual(testCase,result.Status(2),"Insufficient depth");
end

function camera = exampleCamera
intrinsics = struct("fx",500,"fy",500,"cx",150,"cy",120,"width",300,"height",240);
camera = struct("intrinsics",intrinsics,"pixel_center_offset",0.5, ...
    "world_from_optical_rotation",diag([1,-1,-1]));
end
