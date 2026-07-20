import warnings
warnings.filterwarnings("ignore")

import time, cv2, os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from prostate_seg import JiaxinProstGlandProject

def binary_gt(img):
    return (img > 0).astype(int)


def resample_sitk_image(img: sitk.Image,
                        out_spacing=(1.0, 1.0, 1.0),
                        is_label=False,
                        default_value=0):
    """
    img: sitk.Image
    out_spacing: (sx, sy, sz) in mm
    is_label: True for masks/labels (use nearest-neighbor)
    """
    in_spacing = img.GetSpacing()
    in_size = img.GetSize()

    out_size = [
        int(np.round(in_size[i] * (in_spacing[i] / out_spacing[i])))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetSize(out_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)

    return resampler.Execute(img)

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
    root = '/home1/yangjiax/mcl/prostate/GL/GUSL/KECK_2025/prostate_seg_cpu/'
    reader = sitk.ImageSeriesReader()
    data = sitk.ReadImage(reader.GetGDCMSeriesFileNames(root + 'data/test/img/20/'))

    model = JiaxinProstGlandProject(root, data, True)
    pred1 = model.stage1()
    print(pred1.shape)
    print('Stage 1 prediction is done!')
    pred2 = model.stage2(pred1) 
    # pred2 = pred1
    print(pred2.shape)
    print('Stage 2 prediction is done!')

    end = time.time()
    print('Total time is {}'.format(end-start))
    # img = sitk.GetArrayFromImage(data)
    # pred = np.moveaxis(pred2, -1, 0)
    # gt = sitk.ReadImage(root + 'data/test/gt/20/Segmentation.nii')
    # gt = sitk.GetArrayFromImage(gt)
    # gt = binary_gt(gt)
    # print(img.shape, gt.shape, pred.shape, np.unique(gt), np.unique(pred))
    # dsc = dice_score(gt, pred)
    # print(dsc)

    # saveroot = '/home1/yangjiax/mcl/prostate/GL/GUSL/KECK_2025/prostate_seg_cpu/img/stage2_space_old/11/'
    # if not os.path.isdir(saveroot): os.makedirs(saveroot)
    # for n in range(0, len(img)):
    #     fig, ax = plt.subplots() 
    #     ax.clear()
    #     ax.imshow(img[n], cmap="gray")
    #     ax.imshow(pred[n], cmap="Greens", alpha=pred[n]*0.5)
    #     ax.axis("off")
    #     plt.savefig(saveroot+str(n)+'_pred.png', bbox_inches="tight", dpi=300)
    #     plt.close()
    
    # gt = sitk.ReadImage(root + 'data/test/gt/11/Segmentation.nii')
    # gt = sitk.GetArrayFromImage(gt)
    # gt = binary_gt(gt)
    # print(img.shape, gt.shape, pred.shape)
    # for n in range(0, len(img)):
    #     fig, ax = plt.subplots() 
    #     ax.clear()
    #     ax.imshow(img[n], cmap="gray")
    #     ax.imshow(gt[n], cmap="Blues", alpha=gt[n]*0.5)
    #     ax.axis("off")
    #     plt.savefig(saveroot+str(n)+'_gt.png', bbox_inches="tight", dpi=300)
    #     plt.close()