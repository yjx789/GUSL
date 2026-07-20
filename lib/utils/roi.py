import warnings
warnings.filterwarnings("ignore")

import numpy as np
import os, math, gc
from skimage.util import view_as_windows
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from lib.utils import lib_3Dprocess


def upsampling(data, H_prime, W_prime, CH_prime):
    num_data = data.shape[0]
    feat_resized = np.zeros((num_data, H_prime, W_prime, CH_prime))

    temp_res = Parallel(n_jobs=-1)\
        (delayed(lib_3Dprocess.interp_3D)\
        (data[n, :, :, :], H_prime, W_prime, CH_prime, n)\
            for n in range(0, num_data))
    
    for n in range(0, len(temp_res)):
        feat_resized[temp_res[n][1],:,:,:] = temp_res[n][0]
    temp_res = None
    gc.collect()
    return feat_resized


def plot_distribution(data, savepath, name):
    x = np.arange(1, len(data)+1)
    plt.bar(x, data, color='b')
    plt.xlabel('Bins')
    plt.ylabel('Probability')
    plt.title('Bar for ' + str(name))
    plt.savefig(savepath + 'ROI_' + str(name) + '.png')
    plt.close()
    return


class ROI():
    def __init__(self, height_list, width_list, channel_list, window_list, start, level=None, threshold=None):
        self.H_list = height_list
        self.W_list = width_list
        self.C_list = channel_list
        self.win_list = window_list
        self.start = start
        self.level = level
        self.threshold = threshold

        self.threshold_prob_list = [0.05, 0.05, 0.05, 0.05]
        self.num_bins = 50
        self.step = 1
        if self.start:
            self.threshold_density = 0.005
        else:
            self.threshold_density = 0.01

        self.threshold_prob = None
        self.win = None
        self.window_shape = None
        self.shift = None
        return


    def roi_train(self, tr_film, n, residual_tr):
        temp_blocks = view_as_windows(np.pad(tr_film[n],((self.shift,self.shift),(self.shift,self.shift),(1,1)),'reflect'), self.window_shape, self.step).reshape(-1, self.win*self.win*3)
        temp_mean = np.mean(temp_blocks, axis=-1)
        temp_density = np.abs(residual_tr[n]).reshape(-1)

        if self.start:
            res_bg = list(temp_mean[temp_density < self.threshold_density])
            res_roi = list(temp_mean[self.threshold_density <= temp_density])
        #     res_bg = list(temp_mean[temp_density < self.threshold_density]) + list(temp_mean[temp_density >= (1-self.threshold_density)])
        #     res_roi = list(set(list(temp_mean[self.threshold_density <= temp_density])) & set(list(temp_mean[temp_density < (1-self.threshold_density)])))
        else:
            res_roi = list(temp_mean[temp_density >= self.threshold_density])
            res_bg = list(temp_mean[temp_density < self.threshold_density])
        
        temp_blocks = None
        temp_mean = None
        temp_density = None
        gc.collect()
        return res_roi, res_bg


    def choose_thre(self, thre, mean_roi, mean_bg):
        temp_mean_roi = mean_roi[mean_roi>=thre/self.num_bins]
        temp_mean_roi = temp_mean_roi[temp_mean_roi<=thre/self.num_bins+1/self.num_bins]
        p_roi = len(temp_mean_roi)/len(mean_roi)
        temp_mean_roi = None
        gc.collect()

        temp_mean_bg = mean_bg[mean_bg>=thre/self.num_bins]
        temp_mean_bg = temp_mean_bg[temp_mean_bg<=thre/self.num_bins+1/self.num_bins]
        p_bg = len(temp_mean_bg)/len(mean_bg)
        temp_mean_bg = None
        gc.collect()
        return p_roi, p_bg


    def selection(self, film, n, roi):
        threshold1 = self.threshold[0]
        threshold2 = self.threshold[1]
        temp_blocks = view_as_windows(np.pad(film[n],((self.shift,self.shift),(self.shift,self.shift),(1,1)),'reflect'), self.window_shape, self.step).reshape(-1, self.win*self.win*3)
        temp_mean = np.mean(temp_blocks, axis=-1)
        temp_roi = np.ones(roi.shape, dtype=int)
        temp_roi[temp_mean<threshold1] = 0
        temp_roi[temp_mean>=threshold2] = 0
        if self.start:
            temp_shape = temp_roi.shape
            temp_roi = temp_roi.reshape(-1)
            temp_roi[np.array(range(0,len(temp_roi),20))] = 1
            temp_roi = temp_roi.reshape(temp_shape)
        temp_blocks = None
        temp_mean = None
        gc.collect()
        return temp_roi, n
    
    def predict(self, img, level=None):
        if level:
            self.level = level
            self.threshold_prob = self.threshold_prob_list[self.level-1]
            self.win = self.win_list[self.level-1]
            self.window_shape = (self.win, self.win, 3)
            self.shift = math.floor(float(self.win)/2.0)
            
        roi = np.ones(img.shape, dtype=int)
        temp_res = Parallel(n_jobs=-1)\
            (delayed(self.selection)\
            (img, n, roi[n].reshape(-1))\
                for n in range(0, len(img)))
        
        for n in range(0, len(temp_res)):
            roi[temp_res[n][1]] = temp_res[n][0].reshape(roi[temp_res[n][1]].shape)
        temp_res = None
        gc.collect()
        return roi


    def fit(self, imgroot, saveroot, tr_gt, val_gt, plot=False):
        # Initilization
        print('Train ROI selection for level {}'.format(self.level))

        self.threshold_prob = self.threshold_prob_list[self.level-1]
        self.win = self.win_list[self.level-1]
        self.window_shape = (self.win, self.win, 3)
        self.shift = math.floor(float(self.win)/2.0)

        # Load previous probability map
        if self.start:
            tr_film = tr_gt
            val_film = val_gt
        else:
            if self.level < 4:
                tr_previous = np.load(saveroot[:-2] + str(self.level+1) + '/pred_prob_tr_'+str(self.level+1)+'.npy')
                val_previous = np.load(saveroot[:-2] + str(self.level+1) + '/pred_prob_val_'+str(self.level+1)+'.npy')
                tr_film = upsampling(tr_previous, self.H_list[self.level-1], self.W_list[self.level-1], self.C_list[self.level-1])
                val_film = upsampling(val_previous, self.H_list[self.level-1], self.W_list[self.level-1], self.C_list[self.level-1])
                tr_previous=None
                gc.collect()
                val_previous=None
                gc.collect()
                with open(saveroot + 'film_tr_'+str(self.level)+'.npy', 'wb') as f:
                    np.save(f, tr_film)
                with open(saveroot + 'film_val_'+str(self.level)+'.npy', 'wb') as f:
                    np.save(f, val_film)
            else:
                tr_film = np.load(saveroot + 'pred_prob_tr_'+str(self.level+1)+'.npy')
                val_film = np.load(saveroot + 'pred_prob_val_'+str(self.level+1)+'.npy')
        print('Shape of upsampling prediction: {}, {}'.format(tr_film.shape, val_film.shape))

        # Calculate residual map
        if self.start:
            residual_tr = np.array(tr_gt, dtype=float)
            residual_val = np.array(val_gt, dtype=float)
        else:
            residual_tr = np.subtract(np.array(tr_gt, dtype=float), np.array(tr_film, dtype=float))
            residual_val = np.subtract(np.array(val_gt, dtype=float), np.array(val_film, dtype=float))
        print('Shape of residual map: {}, {}'.format(residual_tr.shape, residual_val.shape))
        tr_gt = None
        gc.collect()
        val_gt = None
        gc.collect()

        # 3D blocks for training film
        print('Train ROI model...')
        mean_bg = []
        mean_roi = []
        temp_res = Parallel(n_jobs=-1)\
            (delayed(self.roi_train)\
            (tr_film, n,residual_tr)\
                for n in range(0, len(tr_film)))
        
        for n in range(0, len(temp_res)):
            mean_roi += list(temp_res[n][0])
            mean_bg += list(temp_res[n][1])
        temp_res = None
        gc.collect()
        mean_bg = np.array(mean_bg)
        mean_roi = np.array(mean_roi)

        # Choose the thresholds
        p_roi = []
        p_bg = []
        temp_res = Parallel(n_jobs=-1)\
            (delayed(self.choose_thre)\
            (thre, mean_roi, mean_bg)\
                for thre in range(0, self.num_bins))
        
        for n in range(0, len(temp_res)):
            p_roi.append(temp_res[n][0])
            p_bg.append(temp_res[n][1])
        temp_res = None
        gc.collect()
        
        p = np.array(p_roi)/np.array(p_bg)
        if plot:
            plot_distribution(p_bg, imgroot, 'background')
            plot_distribution(p_roi, imgroot, 'ROI')
            plot_distribution(p, imgroot, 'probability')
        p_idx = np.where(p>=self.threshold_prob)[0]
        threshold1 = p_idx[0]/self.num_bins
        threshold2 = (p_idx[-1]+1)/self.num_bins
        if threshold1 < 0.00001:
            threshold1 = 0.02
        self.threshold = [threshold1, threshold2]
        print('Low threshold: {}, high threshold: {}'.format(threshold1, threshold2))

        # ROI selection for training film
        roi_tr = self.predict(tr_film)
        count_tr = len(np.where(roi_tr==1)[0])
        
        # ROI selection for validation film
        roi_val = self.predict(val_film)
        count_val = len(np.where(roi_val==1)[0])

        print('Number of ROI training and validation samples: {}, {}'.format(count_tr, count_val))

        return roi_tr.reshape(-1), roi_val.reshape(-1), tr_film.reshape(-1), val_film.reshape(-1), residual_tr.reshape(-1), residual_val.reshape(-1), self.threshold
    
    def interface(self, val_previous, threshold):
        # Initilization
        self.threshold = threshold

        self.threshold_prob = self.threshold_prob_list[self.level-1]
        self.win = self.win_list[self.level-1]
        self.window_shape = (self.win, self.win, 3)
        self.shift = math.floor(float(self.win)/2.0)

        # Load previous probability map
        if self.start:
            val_film = None
        else:
            if self.level < 4:
                val_film = upsampling(val_previous, self.H_list[self.level-1], self.W_list[self.level-1], self.C_list[self.level-1])
                val_previous=None
                gc.collect()
            else:
                val_film = val_previous
        
        # ROI selection for testing film
        roi_val = self.predict(val_film)
        count_val = len(np.where(roi_val==1)[0])

        return roi_val.reshape(-1), val_film.reshape(-1)