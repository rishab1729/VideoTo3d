#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import logging
from argparse import ArgumentParser
import shutil

# This Python script is based on the shell converter script provided in the MipNerF 360 repository.
parser = ArgumentParser("Colmap converter")
parser.add_argument("--no_gpu", action='store_true')
parser.add_argument("--skip_matching", action='store_true',
                     help="Skip feature extraction, matching, AND mapping - reuse an existing "
                          "distorted/sparse/* and just redo undistortion.")
parser.add_argument("--skip_feature_matching", action='store_true',
                     help="Skip feature extraction/matching only (reuse an existing database.db) "
                          "but still re-run the mapper - for retrying with different mapper "
                          "thresholds without redoing the expensive extraction/matching step.")
parser.add_argument("--source_path", "-s", required=True, type=str)
parser.add_argument("--camera", default="OPENCV", type=str)
parser.add_argument("--colmap_executable", default="", type=str)
parser.add_argument("--resize", action="store_true")
parser.add_argument("--magick_executable", default="", type=str)
# Relaxed from COLMAP defaults (16 / 100): real estate walkthrough video often pans in place more
# than it translates, which starves the default thresholds of enough parallax to bootstrap a
# reconstruction even when feature matching itself is healthy. See FINDINGS.md.
parser.add_argument("--init_min_tri_angle", type=float, default=4)
parser.add_argument("--init_min_num_inliers", type=int, default=50)
args = parser.parse_args()
colmap_command = '"{}"'.format(args.colmap_executable) if len(args.colmap_executable) > 0 else "colmap"
magick_command = '"{}"'.format(args.magick_executable) if len(args.magick_executable) > 0 else "magick"
use_gpu = 1 if not args.no_gpu else 0

if not args.skip_matching and not args.skip_feature_matching:
    os.makedirs(args.source_path + "/distorted/sparse", exist_ok=True)

    ## Feature extraction
    feat_extracton_cmd = colmap_command + " feature_extractor "\
        "--database_path " + args.source_path + "/distorted/database.db \
        --image_path " + args.source_path + "/input \
        --ImageReader.single_camera 1 \
        --ImageReader.camera_model " + args.camera + " \
        --FeatureExtraction.use_gpu " + str(use_gpu)
    exit_code = os.system(feat_extracton_cmd)
    if exit_code != 0:
        logging.error(f"Feature extraction failed with code {exit_code}. Exiting.")
        exit(exit_code)

    ## Feature matching
    feat_matching_cmd = colmap_command + " exhaustive_matcher \
        --database_path " + args.source_path + "/distorted/database.db \
        --FeatureMatching.use_gpu " + str(use_gpu)
    exit_code = os.system(feat_matching_cmd)
    if exit_code != 0:
        logging.error(f"Feature matching failed with code {exit_code}. Exiting.")
        exit(exit_code)

if not args.skip_matching:
    # Retrying the mapper (e.g. with more relaxed thresholds) needs a clean output dir - stale
    # sparse/0, sparse/1... from a previous attempt would otherwise linger and confuse the
    # largest-model selection below.
    if os.path.isdir(args.source_path + "/distorted/sparse"):
        shutil.rmtree(args.source_path + "/distorted/sparse")
    os.makedirs(args.source_path + "/distorted/sparse", exist_ok=True)

    ### Bundle adjustment
    # The default Mapper tolerance is unnecessarily large,
    # decreasing it speeds up bundle adjustment steps.
    mapper_cmd = (colmap_command + " mapper \
        --database_path " + args.source_path + "/distorted/database.db \
        --image_path "  + args.source_path + "/input \
        --output_path "  + args.source_path + "/distorted/sparse \
        --Mapper.ba_global_function_tolerance=0.000001 \
        --Mapper.init_min_tri_angle=" + str(args.init_min_tri_angle) + " \
        --Mapper.init_min_num_inliers=" + str(args.init_min_num_inliers))
    exit_code = os.system(mapper_cmd)
    if exit_code != 0:
        logging.error(f"Mapper failed with code {exit_code}. Exiting.")
        exit(exit_code)

### Image undistortion
## We need to undistort our images into ideal pinhole intrinsics.
## COLMAP's mapper can produce multiple disconnected reconstructions (sparse/0, sparse/1, ...)
## when the image set doesn't fully chain together (common with real estate walkthrough video).
## Model "0" is just whichever was found first, not necessarily the largest - so pick the model
## with the most registered images (read directly from the images.bin header) rather than
## assuming sparse/0 is the right one. See FINDINGS.md.
import struct
sparse_root = args.source_path + "/distorted/sparse"
model_dirs = [d for d in os.listdir(sparse_root) if os.path.isdir(os.path.join(sparse_root, d))]
def count_registered_images(model_dir):
    images_bin = os.path.join(sparse_root, model_dir, "images.bin")
    with open(images_bin, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]
best_model = max(model_dirs, key=count_registered_images)
if len(model_dirs) > 1:
    print(f"Multiple reconstructions found ({model_dirs}); using largest: '{best_model}' "
          f"({count_registered_images(best_model)} images)")

# Clean previous undistortion output before retrying, so a retry's registration count isn't
# polluted by leftover files from an earlier (worse) attempt.
for stale_dir in (args.source_path + "/images", args.source_path + "/sparse"):
    if os.path.isdir(stale_dir):
        shutil.rmtree(stale_dir)

img_undist_cmd = (colmap_command + " image_undistorter \
    --image_path " + args.source_path + "/input \
    --input_path " + args.source_path + "/distorted/sparse/" + best_model + " \
    --output_path " + args.source_path + "\
    --output_type COLMAP")
exit_code = os.system(img_undist_cmd)
if exit_code != 0:
    logging.error(f"Mapper failed with code {exit_code}. Exiting.")
    exit(exit_code)

files = os.listdir(args.source_path + "/sparse")
os.makedirs(args.source_path + "/sparse/0", exist_ok=True)
# Copy each file from the source directory to the destination directory
for file in files:
    if file == '0':
        continue
    source_file = os.path.join(args.source_path, "sparse", file)
    destination_file = os.path.join(args.source_path, "sparse", "0", file)
    shutil.move(source_file, destination_file)

if(args.resize):
    print("Copying and resizing...")

    # Resize images.
    os.makedirs(args.source_path + "/images_2", exist_ok=True)
    os.makedirs(args.source_path + "/images_4", exist_ok=True)
    os.makedirs(args.source_path + "/images_8", exist_ok=True)
    # Get the list of files in the source directory
    files = os.listdir(args.source_path + "/images")
    # Copy each file from the source directory to the destination directory
    for file in files:
        source_file = os.path.join(args.source_path, "images", file)

        destination_file = os.path.join(args.source_path, "images_2", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 50% " + destination_file)
        if exit_code != 0:
            logging.error(f"50% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_4", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 25% " + destination_file)
        if exit_code != 0:
            logging.error(f"25% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_8", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 12.5% " + destination_file)
        if exit_code != 0:
            logging.error(f"12.5% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

print("Done.")
