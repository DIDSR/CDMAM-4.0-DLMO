# CDMAM-4.0-DLMO
This Regulatory Science Tool (RST) contains a set of Python scripts for extracting and analyzing CDMAM 4.0 regions of interest (ROIs) with structured background to evaluate digital breast tomosynthesis (DBT) system image quality using a deep learning (DL)-based observer. A Pytorch Lightning pre-trained deep learning model is used as a starting point for fine-tuning a *new* observer model with images collected using the subject device. The software evaluates DBT performance in terms of the four alternative forced choice (4-AFC) proportion correct (PC) score through cross-validation. The starting *baseline* model was trained using approximately 88,000 CDMAM 4.0 ROIs (1,571 acquisitions of the CDMAM with varying background and PMMA thickness) and includes images from several major DBT manufacturers, collected with assistance from the AdvaMed Imaging trade association. The training dataset represents a variety of commercially available DBT systems with different x-ray detector types, spatial resolution, reconstruction algorithms, post-processing, scanning geometries, etc., and has a good knowledge of what CDMAM signals look like in reconstructed DBT slices with non-uniform "swirl" background.
A series of DICOM DBT reconstruction volumes of the [CDMAM 4.0 + CIRS (Sun Nuclear) BR3D Model 020 "swirl" background + PMMA] phantom assembly is used as an input to produce PC score and its standard error as a measure of system performance. There are three steps involved: 1) data acquisition, 2) ROI extraction, and 3) model fine-tuning for image quality perfomance assessment. Provided below are examples of how to execute the above tasks. For additional details please refer to the PDF manuals (data collection and ROI extraction/performance analysis) in the `docs` folder. The tool is designed to be used through a console.
# ROI extraction
Assuming that imaging  data has been collected (18 DBT scans of the CDMAM assembly per given PMMA thickness) the user can proceed with generating image crops for cross-validation. To run the ROI extraction script in **manual** mode (with CDMAM 4.0 grid outer vertex (*x,y*)-coordinates as determined visually in ImageJ) use:
```bash
python3 extract_cdmam_rois.py -ctr_slc 21 <path_to_dicom_files> -m "(x_A, y_A, x_B, y_B, x_C, y_C, x_D, y_D)"
```
where `ctr_slc` is the DBT plane in focus with **numbering starting from one** [i.e. the same as in ImageJ viewer], `(x_A, y_A, x_B, y_B, x_C, y_C, x_D, y_D)` are the CDMAM 4.0 grid outer rectangle corner coordinates in pixels as highlighted (red dots) in the diagram below.

<img src="images/cdmam_corner_markings.png" alt="Alt Text" style="width:45%;">

This method can be used if data collection (for given PMMA thickness ) was done with CDMAM phantom position *unchanged* between DBT scans. [Sample dataset](https://plaque.twinbrook.org/index.php/s/ssb8YS4NzC6LWMt) (two DICOM volumes, acquisitions with 20 mm of added PMMA) for testing this mode can be used with ctr_slc= 21 and `"(619, 383, 1857, 388, 613, 2122, 1850, 2126)"` for corner coordinates. Running extraction code with these parameters will produce 112 ROIs with well-identifiable contrast details.

If the CDMAM position was accidently altered between scans the user has an option to either apply the script in manual mode, providing new (A, B, C, D) coordinates of the CDMAM grid corners for each scan when position was changed, or run the script in **semi-automatic** mode, in which the computer vision (CV2) `SimpleBlobDetector` algorithm is used to find the fiducial markers in the CDMAM image. This process is explained in the ROI extraction manual [PDF](https://huggingface.co/datasets/makeev/CDMAM_RST/resolve/main/cdmam_dlmo_manual_part2.pdf). Note that in this mode the main script uses `detect_blobs.py` module which should be located in the same folder as `extract_cdmam_rois.py`. To run the ROI extraction script in automatic mode use:
```bash
python3 extract_cdmam_rois.py -ctr_slc 21 <path_to_dicom_files> -a -z "(x_TL,y_TL,x_BR,y_BR)"
```
Note that `-z "(x_TL,y_TL,x_BR,y_BR)"` part is optional and used to black out "artinis" logo at the bottom of the image,
since in some cases `SimpleBlobDetector` confuses dots in "i" with circular fiducial markers. Integers in parentheses are x- and y-coordinates of the top-left and bottom-right vertices of the rectangle to mask out. Figure below shows the result
of applying this setting.

"Artinis" logo is masked:
<img src="images/artinis_blacked.png" alt="Alt Text" style="width:100%;">

The extaction code will automatically create `roi_img` subfolder in a current directory, where all ROI crops will be saved in PNG format. Check Python source file and PDF manual for recommended file naming convention. We recommend to always visually inspect extracted ROI crops in ImageJ by loading all `roi_*.png` files into ImageJ `File -> ImageSequence` stack before proceeding with cross-validation. Good quality patches may have some CDMAM 4.0 cell-separating lines visible at the squares borders, but no more than a few (2-4) pixels deep into an ROI. No symbols or characters in the CDMAM should be present in the ROIs. Square ROIs have two zero-valued lines drawn by the software to separate them into four qudrants. The central CDMAM detail (signal) should be approximately at the intersection of these lines, while the eccentrtic detail should be approximately in the center of one of the four quadrants. Note that the presence of a non-uniform background may make some lower-contrast details difficult to see with the human eye. Examples of acceptable and unacceptable ROI crops are shown below

Good ROIs for cross-validation:
<img src="images/good_rois.png" alt="Alt Text" style="width:75%;">

Bad ROIs that should not be used for cross-validation:
<img src="images/bad_rois.png" alt="Alt Text" style="width:75%;">

# Fine-tuning and cross validation with new data
Imaging performance evaluation is done by performing 10-fold cross-validation runs on a new data. To start cross-validation script use:
```bash
python3 run_cv.py -m <baseline_model> -d <test_dataset_path>
```
where `<baseline_model>` is the path to the pre-trained model supplied with this RST, for instance `$PWD/models/baseline_fda+advamed-88k_64neurons_fc-v1.ckpt`, `<test_dataset_path>` is a full path to where test ROI (`roi_*.png`) files are located. Note that `run_cv.py` calls the `finetune_cdmam_model_pl4.py` DL module, which should be located in the same directory as `run_cv.py`. The output of this step will be a text file named like
`cv_results__2025-01-10_19-36-54_*.txt` with PC values as computed from cross-validation. A user is free to edit `f_res_name` variable in the `run_cv.py` source file to reflect what is being tested (maybe by adding a system name, PMMA thickness, and so on). With recommended 18 scans (per given PMMA thickness) one will supply N_ROI= 18x56= 1,008 samples for cross-validation. In order to see if the new observer model reaches *saturation* (state when PC does not improve significantly with more data) the process is repeated with progressively fewer number of ROIs used in cross-validation, by randomly removing 200 images three more times, e.g. calculating PC with 808, 608, and 408 samples, such that there are four N_ROI points for which system performance is evaluated. A `temp` folder is created in the `<test_dataset_path>` to temporarily store removed files. In order to average effects of random splits and random mini-batches 10-fold cross-validation is repeated four times for each N_ROI. The final mean PC value and its SEM are calculated from 40 cross-validation folds and reported as the device’s performance metric. Typical output of the `run_cv.py` should look like shown below:
```bash
CV using 1008 ROIs
0.792 0.842 0.812 0.832 0.802 0.782 0.832 0.792 0.840 0.800
0.861 0.822 0.812 0.822 0.792 0.832 0.802 0.762 0.800 0.840
0.812 0.762 0.851 0.802 0.802 0.812 0.792 0.802 0.790 0.880
0.802 0.832 0.752 0.792 0.842 0.772 0.782 0.832 0.840 0.880
CV using 808 ROIs
0.790 0.815 0.877 0.877 0.802 0.815 0.840 0.827 0.713 0.738
0.790 0.815 0.827 0.728 0.840 0.815 0.802 0.765 0.812 0.838
0.815 0.827 0.802 0.802 0.877 0.815 0.753 0.815 0.738 0.787
0.778 0.877 0.827 0.827 0.864 0.802 0.827 0.716 0.762 0.838
CV using 608 ROIs
0.754 0.836 0.820 0.852 0.820 0.721 0.852 0.820 0.767 0.767
0.787 0.787 0.836 0.787 0.820 0.836 0.770 0.770 0.733 0.750
0.836 0.787 0.836 0.852 0.787 0.803 0.869 0.902 0.817 0.800
0.885 0.869 0.836 0.770 0.836 0.754 0.787 0.836 0.800 0.850
CV using 408 ROIs
0.829 0.878 0.902 0.756 0.854 0.805 0.780 0.805 0.875 0.725
0.805 0.854 0.780 0.878 0.780 0.805 0.829 0.780 0.725 0.900
0.805 0.756 0.829 0.780 0.829 0.829 0.707 0.780 0.900 0.875
0.780 0.805 0.854 0.756 0.780 0.780 0.780 0.756 0.775 0.900
```
# Creating PC vs. N_ROI graph for summary performance report
The output data above can be visualized and saved on disk by executing:
```bash
python3 plot_pc_vs_nroi.py -f <cv_results_file.txt> -o <output_png_filename>
```
DBT device performance (4-AFC PC score with SEM error bars) as a
function of number of images used in cross-validation will be
summarized as shown in the graph below.

<img src="images/cv_results.png" alt="Alt Text" style="width:85%;">

For FDA regulatory submissions we ask the vendors to conduct three such
tests with varied thicknesses of added PMMA (20, 40 and 50 mm simulating
different effective breast thicknesses) for the subject device.
Summary report with the results from three PMMA thickness experiments
combined together may look like this

<img src="images/cv_results_combined_1008rois.png" alt="Alt Text" style="width:85%;">

Such a plot can be generated by using:
```bash
python3 plot_pc_vs_nroi_all.py -f <cv_results_pmma_50mm.txt cv_results_pmma_40mm_.txt cv_results_pmma_20mm.txt> -o <output_png_filename>
```

# Installation

### 1. Install
```bash
# Clone repository
git clone https://github.com/DIDSR/CDMAM-4.0-DLMO.git
cd CDMAM-4.0-DLMO

# Run installation script
./setup.sh
```

### 2. Activate Environment
```bash
source venv/bin/activate
```

### 3. Run Analysis
```bash
python scripts/run_cv.py \
  -m models/baseline_fda+advamed-88k_64neurons_fc.ckpt \
  -d /path/to/your/cdmam/data
```

### 4. Deactivate When Done
```bash
deactivate
```

## System Requirements

- **OS**: Ubuntu 20.04+, Debian 11+, Linux Mint 21+
- **Python**: 3.10 or higher
- **RAM**: 16GB minimum
- **GPU**: NVIDIA GPU with CUDA 11.7+ (RTX Titan [Turing TU102] or newer tested to work)
- **Disk**: 10GB free space

<!--`pip install tensorflow[and-cuda]==2.15.` -->
<!--`pip install image-classifiers==0.2.2` -->

# Disclaimer
This software and documentation was developed at the Food and Drug Administration (FDA) by employees of the Federal Government in the course of their official duties. Pursuant to Title 17, Section 105 of the United States Code, this work is not subject to copyright protection and is in the public domain. Permission is hereby granted, free of charge, to any person obtaining a copy of the Software, to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, or sell copies of the Software or derivatives, and to permit persons to whom the Software is furnished to do so. FDA assumes no responsibility whatsoever for use by other parties of the Software, its source code, documentation or compiled executables, and makes no guarantees, expressed or implied, about its quality, reliability, or any other characteristic. Further, use of this code in no way implies endorsement by the FDA or confers any advantage in regulatory decisions. Although this software can be redistributed and/or modified freely, we ask that any derivative works bear some notice that they are derived from it, and any modified versions bear some notice that they have been modified.
