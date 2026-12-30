// ==========================================
// 1. GENERAL CONFIGURATION & PARAMETERS
// ==========================================
// Replace the string with the path to your own shapefile asset
var roi = ee.FeatureCollection('projects/your-project-id/assets/your-shapefile');

// Define a project name for your output files and Drive folder
var projectName = 'MyStudyArea'; 
var exportCrs = 'EPSG:32718';
var seasonYear = 2020;

// Dynamic Drive folder name based on project and year
var driveFolder = 'DataCube_' + projectName + '_' + seasonYear; 

var sceneCloudThreshold = 60;
var cloudMaskProbability = 30;

// Temporal windows aligned with the austral fire season (t-1 to t)
var periods = [
  {name: 'P1', start: (seasonYear - 1) + '-11-15', end: seasonYear + '-02-15'},
  {name: 'P2', start: seasonYear + '-03-15', end: seasonYear + '-05-30'},
  {name: 'P3', start: seasonYear + '-06-01', end: seasonYear + '-08-15'}
];

function applyRegionMask(image, reg, nodataValue) {
  nodataValue = nodataValue || -9999;
  var clipped = image.clip(reg);
  return clipped.updateMask(clipped.mask()).unmask(nodataValue);
}

// ==========================================
// 2. EXACT SENTINEL-2 MATHEMATICS
// ==========================================
function addIndices(image) {
  var ndbi = image.expression('(SWIR - NIR) / (SWIR + NIR)', {
    'SWIR': image.select('swir1'),
    'NIR': image.select('nir')
  }).multiply(100).rename('ndbi');

  var ndvi = image.normalizedDifference(['nir', 'red']).multiply(100).rename('ndvi');
  var ndwi = image.normalizedDifference(['green', 'nir']).multiply(100).rename('ndwi');

  var evi = image.expression('2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', {
    'NIR': image.select('nir'),
    'RED': image.select('red'),
    'BLUE': image.select('blue')
  }).rename('evi');

  return image.addBands([ndvi, ndbi, ndwi, evi]);
}

function maskClouds(threshold) {
  return function(img) {
    var cloudMask = img.select('probability').lt(threshold);
    return img.updateMask(cloudMask);
  };
}

function getS2SrCloudProbability(aoi, startDate, endDate) {
  var primary = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate(startDate, endDate)
    .filterMetadata('CLOUDY_PIXEL_PERCENTAGE', 'less_than', sceneCloudThreshold)
    .select(
      ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'],
      ['blue', 'green', 'red', 'R1', 'R2', 'R3', 'nir', 'R4', 'swir1', 'swir2']
    )
    .map(addIndices);

  var secondary = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
    .filterBounds(aoi)
    .filterDate(startDate, endDate);

  var joined = ee.Join.inner().apply({
    primary: primary,
    secondary: secondary,
    condition: ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})
  });

  var merged = ee.ImageCollection(joined.map(function(feature) {
    var imgPrimary = ee.Image(feature.get('primary'));
    var imgSecondary = ee.Image(feature.get('secondary'));
    return imgPrimary.addBands(imgSecondary);
  }));

  return merged.map(maskClouds(cloudMaskProbability)).sort('system:time_start');
}

function processSentinel2(startDate, endDate, pName, reg) {
  var s2 = getS2SrCloudProbability(reg, startDate, endDate);
  var bands = ['red', 'green', 'blue', 'R1', 'R2', 'R3', 'nir', 'R4', 'swir1', 'swir2'];
  var imgList = bands.map(function(b) {
    return applyRegionMask(s2.select(b).median().rename(b + '_' + pName).toFloat(), reg);
  });
  return ee.Image(imgList);
}

function processSentinel2IndexVariables(startDate, endDate, pName, reg) {
  var s2 = getS2SrCloudProbability(reg, startDate, endDate);
  var indices = ['ndvi', 'ndbi', 'ndwi', 'evi'];
  var imgList = indices.map(function(idx) {
    return applyRegionMask(s2.select(idx).median().rename(idx + '_' + pName).toFloat(), reg);
  });
  return ee.Image(imgList);
}

function calculateEviStatistics(startDate, endDate, pName, reg) {
  var s2 = getS2SrCloudProbability(reg, startDate, endDate);
  var s2Evi = s2.map(function(img) {
    return img.expression('2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', {
      'NIR': img.select('nir'),
      'RED': img.select('red'),
      'BLUE': img.select('blue')
    }).rename('evi');
  });

  var eviMin = applyRegionMask(s2Evi.reduce(ee.Reducer.min()).rename('evi_min_' + pName).toFloat(), reg);
  var eviMax = applyRegionMask(s2Evi.reduce(ee.Reducer.max()).rename('evi_max_' + pName).toFloat(), reg);
  var eviSd = applyRegionMask(s2Evi.reduce(ee.Reducer.stdDev()).rename('evi_sd_' + pName).toFloat(), reg);

  return ee.Image([eviMin, eviMax, eviSd]);
}

// ==========================================
// 3. EXACT SENTINEL-1 MATHEMATICS
// ==========================================
function slopeCorrection(collection, buffer) {
  var elev = ee.Image('NASA/NASADEM_HGT/001');

  return collection.map(function(image) {
    var rad = 3.14159265359 / 180.0;
    var ninetyRad = ee.Image.constant(90).multiply(rad);
    var thetaIRad = image.select('angle').multiply(rad);
    var alphaSRad = ee.Terrain.slope(elev).multiply(rad);
    var phiSRad = ee.Terrain.aspect(elev).multiply(rad);
    var phiIRad = ee.Image.constant(0).multiply(rad);
    var phiRRad = phiIRad.subtract(phiSRad);
    var alphaRRad = (alphaSRad.tan().multiply(phiRRad.cos())).atan();

    var scf = (ninetyRad.subtract(thetaIRad).add(alphaRRad)).tan()
      .divide((ninetyRad.subtract(thetaIRad)).tan());
    var gamma0 = image.divide(10.0).pow(10).divide(thetaIRad.cos());
    var gamma0Flat = gamma0.divide(scf);
    var gamma0FlatDB = ee.Image.constant(10).multiply(gamma0Flat.log10()).rename(image.bandNames());

    var layover = alphaRRad.lt(thetaIRad).rename('layover');
    var shadow = alphaRRad.gt(ee.Image.constant(-1).multiply(ninetyRad.subtract(thetaIRad))).rename('shadow');

    if (buffer > 0) {
      layover = layover.not().fastDistanceTransform(30).sqrt().multiply(ee.Image.pixelArea().sqrt()).gt(buffer).rename('layover');
      shadow = shadow.not().fastDistanceTransform(30).sqrt().multiply(ee.Image.pixelArea().sqrt()).gt(buffer).rename('shadow');
    }

    var noDataMask = layover.and(shadow).rename('no_data_mask');
    return gamma0FlatDB.addBands([layover, shadow, noDataMask]);
  });
}

function processSentinel1Band(startDate, endDate, bandName, reg) {
  var col = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterDate(startDate, endDate)
    .filterBounds(reg)
    .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', bandName))
    .filter(ee.Filter.eq('instrumentMode', 'IW'));

  var corrected = slopeCorrection(col, 10);
  var bandMean = corrected.select(bandName).mean();
  return bandMean.clip(reg);
}

function processSentinel1(startDate, endDate, pName, reg) {
  var vh = processSentinel1Band(startDate, endDate, 'VH', reg).rename('VH_' + pName).toFloat();
  var vv = processSentinel1Band(startDate, endDate, 'VV', reg).rename('VV_' + pName).toFloat();
  return ee.Image([vh, vv]);
}

// ==========================================
// 4. PREPARATION, TOPOGRAPHY, AND ALIGNED EXPORT
// ==========================================
function queueExportAligned(image, description, fileName, roiGeom, refTransform) {
  Export.image.toDrive({
    image: image,
    description: description,
    folder: driveFolder,
    fileNamePrefix: fileName,
    region: roiGeom,
    crs: exportCrs,
    crsTransform: refTransform, 
    maxPixels: 1e13,
    shardSize: 1024,
    fileFormat: 'GeoTIFF',
    formatOptions: {noData: -9999}
  });
}

var roiGeom = roi.geometry();

var roiBuffered = roi.map(function(f) { return f.buffer(100); });
var tpiBuffer = roi.map(function(f) { return f.buffer(500); });
var landformBuffer = roi.map(function(f) { return f.buffer(200); });

var bounds = roiGeom.bounds(1, exportCrs).coordinates().get(0);
var coords = ee.List(bounds);
var xMin = ee.List(coords.get(0)).get(0);
var yMax = ee.List(coords.get(2)).get(1);

var origins = ee.List([
  ee.Number(xMin).divide(30).floor().multiply(30),
  ee.Number(yMax).divide(30).ceil().multiply(30)
]).getInfo(); 

var fixedTransform = [30, 0, origins[0], 0, -30, origins[1]];

// ==========================================
// TOPOGRAPHIC BLOCK
// ==========================================
var demBase = ee.Image('NASA/NASADEM_HGT/001').select('elevation');

var bufferedGeom2000 = roiGeom.buffer(2000);
var demClipped = demBase.clip(bufferedGeom2000);

var reprojectedDem = demClipped
  .resample('bilinear')
  .reproject({
    crs: exportCrs,
    crsTransform: fixedTransform
  });

// Topographic Wetness Index (TWI) calculation
var flatSlope = ee.Terrain.slope(reprojectedDem);
var slopeRad = flatSlope.multiply(Math.PI / 180.0);
slopeRad = slopeRad.where(slopeRad.eq(0), 0.001); 
var twi = slopeRad.tan().log().multiply(-1).rename('twi').toFloat();
var twiExport = applyRegionMask(twi, roi); // Masked strictly to export standalone TWI

var slopeBase = ee.Terrain.slope(demBase).rename('slope');
var aspectBase = ee.Terrain.aspect(demBase).rename('aspect');

// SINGLE NASADEM PACKAGING (WITH 1KM BUFFER, EXCLUDING TWI)
// Note: A 1km spatial buffer is added to the exported elevation data. 
// This is required so the terrain roughness predictor can be accurately 
// calculated along the region's outer boundaries later in R, avoiding 
// edge effects, as GEE lacks a native equivalent for that specific function.
var bufferedGeom1000 = roiGeom.buffer(1000);
var nasademVarsBase = ee.Image([demBase, aspectBase, slopeBase]).resample('bilinear').toFloat();
var nasademBuffered = applyRegionMask(nasademVarsBase, bufferedGeom1000);

// Global TPI
var tpi_global = ee.Image('CSP/ERGo/1_0/Global/SRTM_mTPI').rename('TPI').toFloat();
var tpiFinal = applyRegionMask(applyRegionMask(tpi_global, tpiBuffer), roi);

// Global Landform
var landformGlobal = ee.Image('CSP/ERGo/1_0/Global/SRTM_landforms').select('constant').rename('landform').toFloat();
var landformFinal = applyRegionMask(applyRegionMask(landformGlobal, landformBuffer), roi);

// ==========================================
// TOPOGRAPHIC EXPORTS
// ==========================================
// 1. Export NASADEM (elevation, aspect, slope) with extra buffer
queueExportAligned(nasademBuffered, projectName + '_NASADEM_Buffered', projectName + '_nasadem_buffered', bufferedGeom1000, fixedTransform);

// 2. Export TWI independently
queueExportAligned(twiExport, projectName + '_TWI', projectName + '_twi', roiGeom, fixedTransform);

// 3. Export TPI and Landform
queueExportAligned(tpiFinal, projectName + '_TPI', projectName + '_tpi', roiGeom, fixedTransform);
queueExportAligned(landformFinal, projectName + '_Landform', projectName + '_landform', roiGeom, fixedTransform);

// ==========================================
// SATELLITE EXPORTS
// ==========================================
periods.forEach(function(p) {
  var s2 = applyRegionMask(processSentinel2(p.start, p.end, p.name, roiBuffered), roi);
  var s2Idx = applyRegionMask(processSentinel2IndexVariables(p.start, p.end, p.name, roiBuffered), roi);
  var eviStats = applyRegionMask(calculateEviStatistics(p.start, p.end, p.name, roiBuffered), roi);
  var s1 = applyRegionMask(processSentinel1(p.start, p.end, p.name, roiBuffered), roi);

  queueExportAligned(s2, projectName + '_S2_' + p.name, projectName + '_sentinel-2_' + p.name, roiGeom, fixedTransform);
  queueExportAligned(s2Idx, projectName + '_S2_Idx_' + p.name, projectName + '_sentinel-2-index-variables_' + p.name, roiGeom, fixedTransform);
  queueExportAligned(eviStats, projectName + '_EVI_' + p.name, projectName + '_evi-stats_' + p.name, roiGeom, fixedTransform);
  queueExportAligned(s1, projectName + '_S1_' + p.name, projectName + '_sentinel-1_' + p.name, roiGeom, fixedTransform);
});
