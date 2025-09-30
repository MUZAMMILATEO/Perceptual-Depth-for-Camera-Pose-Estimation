cd /home/khanm/workfolder/Muzammil_SLAM_pointmap/

conda activate depth-anything

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/NCR.py --input_dir /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/ --width 280 --height 240 --constant 1 --k 1 --top 0 --bottom 0 --left 0 --right 0

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/nullMask.py --input_dir /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/ --output_dir /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/mask/

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/algorithms/RTDL_tracking/RTDL_tracking_REG.py -i /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/ -o /home/khanm/workfolder/Muzammil_SLAM/output/ --ema_scaling_factor 0.05

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/algorithms/RTDL_tracking/RTDL_tracking_nodisp_REG.py -i /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/ -o /home/khanm/workfolder/Muzammil_SLAM/output/ --ema_scaling_factor 0.05

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/algorithms/reconstruction/reconstruction.py -i /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/volumetric_fusion/VF.pkl -o /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/

python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/viscompScaled.py --ply-file /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/mesh.ply --estimated-poses /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/trajectory.txt --gt-poses-folder /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/pose/ --theta 0   










------------------------------- EXTRAS ------------------------------------------

# Rename pose .txt files
python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/renameTXT.py /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/pose/

# Save component point clouds
python ./extra_tools/genCompCloud.py --img_folder ./output/track2/color_reg/ --depth_folder ./output/track2/depth_reg/ --intrinsics ./output/track2/intrinsics.txt --pose_file ./output/track2/map/VF/trajectory.txt --output_folder ./output/track2/component/

# To generate deformation scatter plots
python mesh_deform_comparison.py
 
# To compare and evaluate metrics in GT vs Est depth error in depth and geometric space (over all the frames)
python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/pklGen.py --gt-dir /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth/ --est-dir /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth_est/ --intrinsics /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/intrinsics.txt --baseline 5 --rgb /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000000.png --disp-scale 1.0

# To compare and evaluate metrics in GT vs Est depth error in depth and geometric space (for a single frame pair)
python /home/khanm/workfolder/Muzammil_SLAM_pointmap/extra_tools/pklGen.py --gt /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth/000000.npy --est /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth_est/000000.npy --intrinsics /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/intrinsics.txt --baseline 5 --rgb /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000000.png --disp-scale 1.0

# To compare LPIPS against SSIM and PSNR (for image pair)
python ssim_psnr_lpips_comp.py --img_pair /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000000.png /home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000100.png

# To compare LPIPS against SSIM and PSNR (for image sequence and display)


