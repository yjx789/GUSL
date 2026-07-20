import warnings
warnings.filterwarnings("ignore")
import numpy as np


def calculate_mse(X, Y):
    mse = np.sum(np.square(np.abs(Y - X))) / len(X)
    return mse

def truncation(data):
    data[data<0] = 0
    data[data>1] = 1
    return data

def select_comb(gt):
    num = len(gt)
    gt_comb = np.zeros((num, 2))
    gt_comb[:, 0] = 1 - gt
    gt_comb[:, 1] = gt
    return gt_comb

def dice_coef(y_true, y_pred):
    y_true = y_true.astype('float32')
    y_pred = y_pred.astype('float32')
    intersection = np.dot(y_true.reshape(1,-1),y_pred.reshape(-1,1)).squeeze()
    smooth = 1e-9
    return np.round((2. * intersection.squeeze()) / (np.sum(y_true) + np.sum(y_pred) + smooth),decimals=3)

def dice_score(y_true, y_pred):
    res = dice_coef(y_true==1, y_pred==1)
    return res

def binarize(data, threshold=0.5):
    res = np.zeros(data.shape)
    res[data>=threshold] = 1
    res[data<threshold] = 0
    return res

def find_best_dsc(gt, pred):
    dsc_pred = []
    threshold = np.arange(0.01, 1, 0.01)
    for thre in threshold:
        temp_gt = binarize(gt, thre)
        temp_pred = binarize(pred, thre)
        temp_dsc_pred = dice_score(temp_gt, temp_pred)
        dsc_pred.append(temp_dsc_pred)
        
    dsc_pred = np.array(dsc_pred)
    dsc_max = np.max(dsc_pred)
    thre_max = np.where(dsc_pred==dsc_max)[0]
    return dsc_max, threshold[thre_max]