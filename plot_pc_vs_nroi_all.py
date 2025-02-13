import argparse
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib._color_data as mcd
import matplotlib.ticker as plticker
from   matplotlib.lines import Line2D

#----- set print options to suppress line breaks

np.set_printoptions(threshold= np.inf, linewidth= np.inf)

def parse_arguments():
    
    parser= argparse.ArgumentParser(description= "Visualize and save CV results for multiple datasets.")
    
    #----- accept multiple input files using nargs="+"
    
    parser.add_argument("-f", "--file_inp", required= True, nargs= "+", help= "paths to the CV results files (e.g., <cv_results_50mm.txt cv_results_40mm.txt cv_results_20mm.txt>).")
    parser.add_argument("-o", "--file_out", required= True, help= "output PNG image (e.g., <output_filename.png>).")
    
    return parser.parse_args()

def extract_nroi(fname):
    
    values= []
    with open(fname, 'r') as f:
        
        for line in f:
            
            matches= re.findall(r'CV using (\d+) ROIs', line)
            
            if matches:
                
                values.extend(map(int, matches))
                
    return np.sort(np.array(values))

#----- parse command line arguments

args= parse_arguments()
fname_inp1= args.file_inp[0]  # CV results for PMMA 50 mm
fname_inp2= args.file_inp[1]  # CV results for PMMA 40 mm
fname_inp3= args.file_inp[2]  # CV results for PMMA 20 mm
fname_out=  args.file_out     # output PNG graphics file

#----- (1) ***read CV results with 50 mm of PMMA***

#----- array with number of ROIs used in CV training

nt_array= extract_nroi(fname_inp1)  # with 50 mm data!

#----- read PC values for n_pts data points

pc_arr= []
n_rpt= 4  # number of repeated CV runs

f_res= open(fname_inp1, 'r')
lines= f_res.readlines()
lines_pc= list(range(1, 5))+list(range(6, 10))+list(range(11, 15))+list(range(16, 20))

ctr= 0
for line in lines:
    
    if ctr in lines_pc:
        
        curr_line= [float(num) for num in line.strip().split()]
        pc_arr.append(curr_line)
        
    ctr+= 1
    
#----- split 'pc_arr' list into chunks of 4 and merge each chunk into a single array

pc_arr_spl= [np.concatenate(pc_arr[i:i+n_rpt]) for i in range(0, len(pc_arr), n_rpt)]

pc0= np.round(np.mean(pc_arr_spl[3]), 3)  # round to 3 decimal points
pc1= np.round(np.mean(pc_arr_spl[2]), 3)
pc2= np.round(np.mean(pc_arr_spl[1]), 3)
pc3= np.round(np.mean(pc_arr_spl[0]), 3)

se0= np.round(np.std(pc_arr_spl[3])/np.sqrt(len(pc_arr_spl[3])), 3)
se1= np.round(np.std(pc_arr_spl[2])/np.sqrt(len(pc_arr_spl[2])), 3)
se2= np.round(np.std(pc_arr_spl[1])/np.sqrt(len(pc_arr_spl[1])), 3)
se3= np.round(np.std(pc_arr_spl[0])/np.sqrt(len(pc_arr_spl[0])), 3)

pc_array= [pc0, pc1, pc2, pc3]
sd_array= [se0, se1, se2, se3]

plt.errorbar(nt_array, pc_array, yerr= sd_array, fmt= '^', fillstyle= 'none', color= mcd.CSS4_COLORS['red'], linewidth= 1.5, capsize= 3, label= '5 cm PMMA')  # ^ triangle marker

textstr1= f"""
$PC_{{{nt_array[0]}}}$: {pc0:.3f}$\pm${se0:.3f}
$PC_{{{nt_array[1]}}}$: {pc1:.3f}$\pm${se1:.3f}
$PC_{{{nt_array[2]}}}$: {pc2:.3f}$\pm${se2:.3f}
$PC_{{{nt_array[3]}}}$: {pc3:.3f}$\pm${se3:.3f}
"""

#----- (2) ***read CV results with 40 mm of PMMA***

#----- array with number of ROIs used in CV training

nt_array= extract_nroi(fname_inp2)  # with 40 mm data!

#----- read PC values for n_pts data points

pc_arr= []
n_rpt= 4  # number of repeated CV runs

f_res= open(fname_inp2, 'r')
lines= f_res.readlines()
lines_pc= list(range(1, 5))+list(range(6, 10))+list(range(11, 15))+list(range(16, 20))

ctr= 0
for line in lines:
    
    if ctr in lines_pc:
        
        curr_line= [float(num) for num in line.strip().split()]
        pc_arr.append(curr_line)
        
    ctr+= 1
    
#----- split 'pc_arr' list into chunks of 4 and merge each chunk into a single array

pc_arr_spl= [np.concatenate(pc_arr[i:i+n_rpt]) for i in range(0, len(pc_arr), n_rpt)]

pc0= np.round(np.mean(pc_arr_spl[3]), 3)  # round to 3 decimal points
pc1= np.round(np.mean(pc_arr_spl[2]), 3)
pc2= np.round(np.mean(pc_arr_spl[1]), 3)
pc3= np.round(np.mean(pc_arr_spl[0]), 3)

se0= np.round(np.std(pc_arr_spl[3])/np.sqrt(len(pc_arr_spl[3])), 3)
se1= np.round(np.std(pc_arr_spl[2])/np.sqrt(len(pc_arr_spl[2])), 3)
se2= np.round(np.std(pc_arr_spl[1])/np.sqrt(len(pc_arr_spl[1])), 3)
se3= np.round(np.std(pc_arr_spl[0])/np.sqrt(len(pc_arr_spl[0])), 3)

pc_array= [pc0, pc1, pc2, pc3]
sd_array= [se0, se1, se2, se3]

plt.errorbar(nt_array, pc_array, yerr= sd_array, fmt= 'D', fillstyle= 'none', color= mcd.CSS4_COLORS['blue'], linewidth= 1.5, capsize= 3, label= '5 cm PMMA')  # ^ triangle marker

textstr2= f"""
$PC_{{{nt_array[0]}}}$: {pc0:.3f}$\pm${se0:.3f}
$PC_{{{nt_array[1]}}}$: {pc1:.3f}$\pm${se1:.3f}
$PC_{{{nt_array[2]}}}$: {pc2:.3f}$\pm${se2:.3f}
$PC_{{{nt_array[3]}}}$: {pc3:.3f}$\pm${se3:.3f}
"""

#----- (3) ***read CV results with 20 mm of PMMA***

#----- array with number of ROIs used in CV training

nt_array= extract_nroi(fname_inp3)  # with 20 mm data!

#----- read PC values for n_pts data points

pc_arr= []
n_rpt= 4  # number of repeated CV runs

f_res= open(fname_inp3, 'r')
lines= f_res.readlines()
lines_pc= list(range(1, 5))+list(range(6, 10))+list(range(11, 15))+list(range(16, 20))

ctr= 0
for line in lines:
    
    if ctr in lines_pc:
        
        curr_line= [float(num) for num in line.strip().split()]
        pc_arr.append(curr_line)
        
    ctr+= 1
    
#----- split 'pc_arr' list into chunks of 4 and merge each chunk into a single array

pc_arr_spl= [np.concatenate(pc_arr[i:i+n_rpt]) for i in range(0, len(pc_arr), n_rpt)]

pc0= np.round(np.mean(pc_arr_spl[3]), 3)  # round to 3 decimal points
pc1= np.round(np.mean(pc_arr_spl[2]), 3)
pc2= np.round(np.mean(pc_arr_spl[1]), 3)
pc3= np.round(np.mean(pc_arr_spl[0]), 3)

se0= np.round(np.std(pc_arr_spl[3])/np.sqrt(len(pc_arr_spl[3])), 3)
se1= np.round(np.std(pc_arr_spl[2])/np.sqrt(len(pc_arr_spl[2])), 3)
se2= np.round(np.std(pc_arr_spl[1])/np.sqrt(len(pc_arr_spl[1])), 3)
se3= np.round(np.std(pc_arr_spl[0])/np.sqrt(len(pc_arr_spl[0])), 3)

pc_array= [pc0, pc1, pc2, pc3]
sd_array= [se0, se1, se2, se3]

plt.errorbar(nt_array, pc_array, yerr= sd_array, fmt= 'o', fillstyle= 'none', color= mcd.CSS4_COLORS['green'], linewidth= 1.5, capsize= 3, label= '5 cm PMMA')  # ^ triangle marker

plt.title('System \'B\': all tests combined', color= 'purple')
plt.xlabel('#ROIs in 10-fold CV')
plt.ylabel('PC$_{4-AFC}$')
plt.ylim(0.0, 1.0)
plt.grid(which= 'major', axis= 'y')

#----- add minor grid lines to y-axis

intl= np.arange(0.1, 1, 0.1)
locn= plticker.MultipleLocator(base= 0.1)
plt.gca().yaxis.set_minor_locator(locn)
plt.grid(which= 'minor', axis= 'y', linestyle= 'dashed')  # , linewidth= 0.6)
plt.ylim(0.5, 1.025)

#----- add PC values in text box

N1= nt_array[0]

textstr3= f"""
$PC_{{{nt_array[0]}}}$: {pc0:.3f}$\pm${se0:.3f}
$PC_{{{nt_array[1]}}}$: {pc1:.3f}$\pm${se1:.3f}
$PC_{{{nt_array[2]}}}$: {pc2:.3f}$\pm${se2:.3f}
$PC_{{{nt_array[3]}}}$: {pc3:.3f}$\pm${se3:.3f}
"""

#----- add text box to plot

props= dict(boxstyle= 'round', pad= 0.2, facecolor= 'white', alpha= 1.0, linewidth= 0.25)  # 'wheat' alpha= 0.5 edgecolor= 'none'

plt.text(0.105, 0.28, "PMMA 50 mm", transform=plt.gca().transAxes, fontsize= 9, color= 'red', verticalalignment= 'bottom', fontweight= 'bold')
plt.text(0.070, 0.05, textstr1, transform=plt.gca().transAxes, fontsize= 9, bbox= props, verticalalignment= 'bottom', color= 'black')  # horizontalalignment= 'left'

plt.text(0.405, 0.28, "PMMA 40 mm", transform=plt.gca().transAxes, fontsize= 9, color= 'blue', verticalalignment= 'bottom', fontweight= 'bold')
plt.text(0.370, 0.05, textstr2, transform=plt.gca().transAxes, fontsize= 9, bbox= props, verticalalignment= 'bottom', color= 'black')

plt.text(0.705, 0.28, "PMMA 20 mm", transform=plt.gca().transAxes, fontsize= 9, color= 'green', verticalalignment= 'bottom', fontweight= 'bold')
plt.text(0.670, 0.05, textstr3, transform=plt.gca().transAxes, fontsize= 9, bbox= props, verticalalignment= 'bottom', color= 'black')

#----- save plot into PDF

plt.rcParams['figure.dpi']= 600
plt.rcParams['savefig.dpi']= 600
plt.savefig(fname_out, bbox_inches= 'tight')
