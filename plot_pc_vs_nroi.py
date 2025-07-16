import argparse
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib._color_data as mcd
import matplotlib.ticker as plticker
from   matplotlib.lines import Line2D

#----- user: edit plt.title('...') below [line 89] to reflect what was measured

#----- set print options to suppress line breaks

np.set_printoptions(threshold= np.inf, linewidth= np.inf)

def parse_arguments():
    
    parser= argparse.ArgumentParser(description= "Visualize and save CV results.")
    parser.add_argument("-f", "--file_inp", required= True, help= "Path to the CV results file (e.g., <cv_results_file.txt>).")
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

#----- wrap execution into main()

def main():

    #----- parse command line arguments

    args= parse_arguments()
    fname_inp= args.file_inp  # input text file with CV results
    fname_out= args.file_out  # output PNG graphics file

    #----- array with number of ROIs used in CV training

    nt_array= extract_nroi(fname_inp)

    #----- read PC values for n_pts data points

    pc_arr= []
    n_rpt= 4  # number of repeated CV runs

    f_res= open(fname_inp, 'r')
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

    plt.errorbar(nt_array, pc_array, yerr= sd_array, fmt= 'o', fillstyle= 'none', color= mcd.CSS4_COLORS['red'], linewidth= 1.5, capsize= 3, label= '5 cm PMMA')  # ^ triangle marker
    plt.title('System \'A\': CDMAM+BR3D+50mm PMMA', color= 'purple')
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

    textstr= f"""
    $PC_{{N={nt_array[0]}}}$: {pc0:.3f}$\pm${se0:.3f}
    $PC_{{N={nt_array[1]}}}$: {pc1:.3f}$\pm${se1:.3f}
    $PC_{{N={nt_array[2]}}}$: {pc2:.3f}$\pm${se2:.3f}
    $PC_{{N={nt_array[3]}}}$: {pc3:.3f}$\pm${se3:.3f}
    """

    #----- add text box to plot

    props= dict(boxstyle= 'round', pad= 0.2, facecolor= 'white', alpha= 1.0, linewidth= 0.25)
    plt.text(0.95, 0.05, textstr, transform=plt.gca().transAxes, fontsize= 9, bbox= props, verticalalignment= 'bottom', horizontalalignment='right')

    #----- save plot into PDF

    plt.rcParams['figure.dpi']= 600
    plt.rcParams['savefig.dpi']= 600
    plt.savefig(fname_out, bbox_inches= 'tight')

if __name__ == "__main__":
    main()
