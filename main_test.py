import warnings
warnings.filterwarnings("ignore")

import time, cv2
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from prostate_seg import JiaxinProstGlandPorject

def dice_coef(y_true, y_pred):
    y_true = y_true.astype('float32')
    y_pred = y_pred.astype('float32')
    intersection = np.dot(y_true.reshape(1,-1),y_pred.reshape(-1,1)).squeeze()
    smooth = 1e-9
    return np.round((2. * intersection.squeeze()) / (np.sum(y_true) + np.sum(y_pred) + smooth),decimals=3)

def dice_score(y_true, y_pred):
    res = dice_coef(y_true==1, y_pred==1)
    return res

if __name__ == '__main__':
    start = time.time()
    patient_id = '2446'
    root = '/home1/yangjiax/mcl/prostate/GL/GUSL/KECK_2025/prostate_seg_cpu/'
    reader = sitk.ImageSeriesReader()
    data = sitk.ReadImage(root + 'data/test_keck/' + patient_id + '/t2.nii')
    gt = sitk.ReadImage(root + 'data/test_keck/' + patient_id + '/t2_gt.nii')

    # Convert ground truth to binary map
    gt = sitk.GetArrayFromImage(gt)
    gt = gt.astype('float32')
    gt = np.moveaxis(gt, 0, -1)
    for n in range(0, len(gt[0][0])):
        _, temp_img = cv2.threshold(gt[:, :, n], 0, 1, cv2.THRESH_BINARY)
        gt[:, :, n] = temp_img
    gt = np.array(gt, dtype=int)
    
    model = JiaxinProstGlandPorject(root, data, True)
    pred = model.stage1()
    print(gt.shape, np.unique(gt), pred.shape, np.unique(pred))
    dsc = dice_score(gt, pred)
    end = time.time()
    print('Patiant ID is {}, DSC is {}, total time is {}'.format(patient_id, dsc, end-start))
