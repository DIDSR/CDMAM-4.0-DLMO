import argparse
import numpy as np
import os
import glob
import random
import subprocess

from   datetime import datetime

now= datetime.now()
formatted_date_time= now.strftime('%Y-%m-%d_%H-%M-%S')

#----- output filename (***user***: edit to reflect what was measured)

f_res_name= f"cv_results_{formatted_date_time}_current_system.txt"

n_rmv= 200  # number of random images to remove from CV dataset
n_inc= 200  # by how much to increment n_rmv in subsequent CV runs
n_pts= 3    # number of data points to evaluate DL-model performance vs. #ROIs in CV
n_avg= 4    # number of times to repeat CV for given #ROIs

#----- parse paths to the baseline model and testing dataset from CL arguments

def parse_arguments():
    
    parser= argparse.ArgumentParser(description= "Cross-validation runs to compute PC scores.")
    parser.add_argument("-m", "--model", required= True, help= "Path to the baseline model (e.g., <cdmam_baseline_fda_advamed.ckpt>).")
    parser.add_argument("-d", "--dpath", required= True, help= "Path to the test dataset (e.g., </home/cdmam_dlmo/test_data>).")
    
    return parser.parse_args()

#----- function to temporarily remove n files from dataset

def mv_nfiles(fpath, n):
    
    #----- check if 'temp' subfolder exists, if not create it
    
    if not os.path.exists(fpath+'/temp'):
        
        os.makedirs(fpath+'/temp')
        
    dt= datetime.utcnow()  # set seed to ensure randomness
    unix_now= (dt-datetime(1970, 1, 1)).total_seconds()
    random.seed(int(unix_now))    
    
    roi_lst= glob.glob(fpath+'/*.png')  # roi_*.png
    random.shuffle(roi_lst)
    
    roi_mov= roi_lst[0:n]
    
    ctr= 1
    for fname in roi_mov:
        
        cmd= 'mv '+fname+' '+fpath+'/temp/.'
        print(ctr, cmd)
        os.system(cmd)
        
        ctr+= 1

#----- wrap execution into main()

def main():
    
    #----- parse command line arguments
    
    args= parse_arguments()
    mname= args.model  # baseline model
    fpath= args.dpath  # path to test dataset
    
    global n_rmv
    
    #----- (1) run CV with all data n_avg times
    
    for i in range(n_avg):  # repeat n_avg times to smooth out effect of random draw
        
        if i== 0:
            
            N= len(glob.glob(fpath+'/*.png'))  # roi_*.png
            f_res= open(f_res_name, 'w')
            f_res.write('CV using '+str(N)+' ROIs\n')
            f_res.close()
            
        # cmd= 'python3 finetune_cdmam_model_pl4.py '+fpath+' a '+f_res_name+' '+mname
        # os.system(cmd)
        
        subprocess.run(['python3', os.path.join(os.getcwd(), 'finetune_cdmam_model_pl4.py'), fpath, 'a', f_res_name, mname], check= True)
        
    #----- (2) run CV with less data n_avg times
    
    for j in range(n_pts):  # repeat n_pts times, e.g. if full set had 1000 ROIs, create 800, 600, 400 ROIs subsets for additional CV runs
        
        for i in range(n_avg):  # repeat n_avg times to smooth out effect of random draw
            
            #----- move n_rmv ROIs to 'temp' folder
            
            mv_nfiles(fpath, n_rmv)
            
            if i== 0:
                
                N= len(glob.glob(fpath+'/*.png'))  # roi_*.png
                f_res= open(f_res_name, 'a')
                f_res.write('CV using '+str(N)+' ROIs\n')
                f_res.close()
                
            # cmd= 'python3 finetune_cdmam_model_pl4.py '+fpath+' a '+f_res_name+' '+mname
            # os.system(cmd)
            
            subprocess.run(['python3', os.path.join(os.getcwd(), 'finetune_cdmam_model_pl4.py'), fpath, 'a', f_res_name, mname], check= True)
            
            #----- move ROIs back from 'temp' folder
            
            cmd= 'mv '+fpath+'/temp/*.png '+fpath+'/.'
            os.system(cmd)
            
        n_rmv+= n_inc
        
    f_res.close()

if __name__ == "__main__":
    
    main()
