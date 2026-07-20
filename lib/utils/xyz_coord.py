import warnings
warnings.filterwarnings("ignore")

import numpy as np


def get_position(H=128, W=128, C=64):
    # get spatial location feature
    x_list = np.tile(np.arange(H).reshape(-1,1,1),(1,W,C))
    y_list = np.tile(np.arange(W).reshape(1,-1,1),(H,1,C))
    z_list = np.tile(np.arange(C).reshape(1,1,-1),(H,W,1))
    xyz_map = np.concatenate((x_list[np.newaxis,:,:,:,np.newaxis],y_list[np.newaxis,:,:,:,np.newaxis],z_list[np.newaxis,:,:,:,np.newaxis]),axis=-1)
    return xyz_map