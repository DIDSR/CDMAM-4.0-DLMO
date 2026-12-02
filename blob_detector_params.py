# These parameters worked well for corresponding DBT systems
# and may be used as starting values, when tuning CV2's
# 'SimpleBlobDetector' algorithm in 'detect_blobs.py'.
# Note that these are for 20 mm of added PMMA. With thicker
# PMMA slabs some parameters may need further adjustment.

#----- Siemens B.brilliant

params.minThreshold= 1
params.maxThreshold= 200
#params.thresholdStep= 1
params.filterByArea= True
params.minArea= 54
params.maxArea= 90
params.filterByCircularity= True
params.minCircularity= 0.7
params.filterByConvexity= True
params.minConvexity= 0.7

expected_blob_count= 7
min_x_spacing= 200

#----- new FUJI system, 2024

params.minThreshold= 5
params.maxThreshold= 100
#params.thresholdStep= 1
params.filterByArea= True
params.minArea= 20
params.maxArea= 90
params.filterByCircularity= True
params.minCircularity= 0.77
params.filterByConvexity= True
params.minConvexity= 0.77

expected_blob_count= 7
min_x_spacing= 170

#----- new FUJI system (HR), 2024

params.minThreshold= 1
params.maxThreshold= 275
params.thresholdStep= 1
params.filterByArea= True
params.minArea= 165
params.maxArea= 320
params.filterByCircularity= True
params.minCircularity= 0.7
params.filterByConvexity= True
params.minConvexity= 0.7

expected_blob_count= 7
min_x_spacing= 350

#----- new GEHC system, 2024

params.minThreshold= 10
params.maxThreshold= 50
params.thresholdStep= 1
params.filterByArea= True
params.minArea= 29
params.maxArea= 95
params.filterByCircularity= True
params.minCircularity= 0.7
params.filterByConvexity= True
params.minConvexity= 0.7

expected_blob_count= 7
min_x_spacing= 165

#----- Hologic Selenia Dimensions 3D

params.minThreshold= 20
params.maxThreshold= 90
params.thresholdStep= 1
params.filterByArea= True
params.minArea= 25
params.maxArea= 60
params.filterByCircularity= True
params.minCircularity= 0.7
params.filterByConvexity= True
params.minConvexity= 0.7

expected_blob_count= 6
min_x_spacing= 160

#----- GEHC Senographe Pristina

params.minThreshold= 13
params.maxThreshold= 50
params.thresholdStep= 1
params.filterByArea= True
params.minArea= 25
params.maxArea= 60
params.filterByCircularity= True
params.minCircularity= 0.62
params.filterByConvexity= True
params.minConvexity= 0.62

expected_blob_count= 6
min_x_spacing= 165

#----- Siemens Revelation

params.minThreshold= 1
params.maxThreshold= 200
#params.thresholdStep= 1
params.filterByArea= True
params.minArea= 40
params.maxArea= 90
params.filterByCircularity= True
params.minCircularity= 0.7
params.filterByConvexity= True
params.minConvexity= 0.7

expected_blob_count= 6
min_x_spacing= 195
