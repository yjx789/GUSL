from scipy.interpolate import RegularGridInterpolator,LinearNDInterpolator
import numpy as np
from scipy import misc
import matplotlib.pyplot as plt
from skimage import exposure, img_as_float


def get_location(data):
    W_list = []
    H_list = []
    C_list = []
    center_list = []
    for c in range(data.shape[-1]):
        H_list.append(np.sum((np.sum(data[:,:,c],axis=1)>0)))
        W_list.append(np.sum((np.sum(data[:,:,c],axis=0)>0)))
        if H_list[-1]>0 and W_list[-1]>0:
            C_list.append(c)
            min_x = np.min(np.argwhere(np.sum(data[:,:,c],axis=1)>0).squeeze())
            max_x = np.max(np.argwhere(np.sum(data[:,:,c],axis=1)>0).squeeze())
            min_y = np.min(np.argwhere(np.sum(data[:,:,c],axis=0)>0).squeeze())
            max_y = np.max(np.argwhere(np.sum(data[:,:,c],axis=0)>0).squeeze())
            center_list.append(np.array([(min_x+max_x)/2.0, (min_y+max_y)/2.0, c]))
    center_list = np.array(center_list)
    center = np.round(np.mean(center_list,axis=0)).astype('int64')
    maxH = int(max(H_list)/2+39)
    maxW = int(max(W_list)/2+30) 
    maxC = int((max(C_list)-min(C_list))/2+2)
    max_list = [maxH, maxW, maxC]

    return center, np.array(max_list)


def hist_equalise(dataset):
    # Perform histogram equalisation on each scan slice
    for i in range(dataset.shape[0]):  # Over subjects
        for j in range(dataset.shape[-1]):  # Over scan slices
            tmp = np.copy(dataset[i,:, :, j])
            # plt.imshow(tmp,cmap='gray');plt.show()
            tmp = (tmp - np.min(tmp))/(np.max(tmp) - np.min(tmp))
            dataset[i,:, :, j] = exposure.equalize_adapthist(tmp)
            # plt.imshow(dataset[i][:, :, j],cmap='gray');plt.show()
            # plt.imshow(exposure.equalize_hist(tmp),cmap='gray');plt.show()
    return dataset

def hist_equalise2(dataset):
    # Perform histogram equalisation on each scan slice
    for i in range(len(dataset)):  # Over subjects
        dataset[i] = exposure.equalize_adapthist(dataset[i])

def interp_3D_lanc(img_3D, H_prime, W_prime, CH_prime):


    img2 = misc.imresize(img_3D,[H_prime, W_prime, CH_prime], interp='lanczos')
    return img2


def interp_3D(img_3D, H_prime, W_prime, CH_prime):
    ### trilinear
    H, W, CH = img_3D.shape

    x = np.arange(H)
    y = np.arange(W)
    z = np.arange(CH)

    x_prime = np.linspace(0, H- 1, H_prime)
    y_prime = np.linspace(0, W - 1, W_prime)
    z_prime = np.linspace(0, CH - 1, CH_prime)

    xx, yy, zz = np.meshgrid(x_prime, y_prime, z_prime, indexing='ij')

    RGI = RegularGridInterpolator((x, y, z), img_3D, method='linear')

    points = np.concatenate((xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)), axis=1)
    interpolated = RGI(points).reshape(x_prime.size, y_prime.size, z_prime.size)

    return interpolated


def interp_3D_GT(img_3D, H_prime, W_prime, CH_prime):
    ### trilinear
    num_cls = 3
    if len(img_3D.shape)==3:
        H, W, CH = img_3D.shape
        # img_3D_interp = np.zeros((H, W, CH, num_cls))
        img_3D_interp = np.eye(3)[img_3D]
    else:
        img_3D_interp = np.copy(img_3D)
        H, W, CH, _ = img_3D.shape


    x = np.arange(H)
    y = np.arange(W)
    z = np.arange(CH)

    x_prime = np.linspace(0, H- 1, H_prime)
    y_prime = np.linspace(0, W - 1, W_prime)
    z_prime = np.linspace(0, CH - 1, CH_prime)

    xx, yy, zz = np.meshgrid(x_prime, y_prime, z_prime, indexing='ij')

    interpolated = np.zeros((H_prime, W_prime, CH_prime, num_cls))

    for k in range(num_cls):
        RGI = RegularGridInterpolator((x, y, z), img_3D_interp[:,:,:,k], method='linear')

        points = np.concatenate((xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)), axis=1)
        interpolated[:,:,:,k] = RGI(points).reshape(x_prime.size, y_prime.size, z_prime.size)

    interpolated = interpolated/np.sum(interpolated, axis=-1, keepdims=True)
    idx = []
    # tt = np.sum(interpolated[:, :, :, 0], axis=0)
    # tt = np.sum(tt,axis=0)
    # # plt.plot(tt);plt.show()
    # # idx = int(np.round((np.mean(np.argwhere(tt<H_prime*W_prime).squeeze())+np.argmin(tt))/2))
    #
    # idx = int(np.round(np.mean(np.argwhere(tt<H_prime*W_prime).squeeze())))
    # if idx < 28:
    #     idx = 28
    # elif idx > (CH_prime-28):
    #     idx = CH_prime-28
    #
    # interpolated = interpolated[:,:,(idx-28):(idx+28),:]

    return interpolated, idx


def interp_label(img_3D, H_prime, W_prime, CH_prime):
    data, _ = interp_3D_GT(img_3D, H_prime, W_prime, CH_prime)

    # Shrink into two classes
    gt_ori = np.zeros(data.shape)
    gt_ori = gt_ori[:,:,:,:2]
    gt_ori[:,:,:,0] = data[:,:,:,0]
    gt_ori[:,:,:,1] = np.sum(data[:,:,:,1:],axis=-1)
    
    # Find max value as label
    img = np.argmax(gt_ori,axis=-1)
    img = img.reshape(H_prime, W_prime, CH_prime)
    return img
