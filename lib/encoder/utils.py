import warnings

warnings.filterwarnings("ignore")

import gc
import os

import numpy as np
from lib.encoder.voxelhop2 import Voxelhop
from skimage.measure import block_reduce
from skimage.util import view_as_windows


def Shrink(X, shrinkArg):
    ch = X.shape[-1]
    
    poolX, poolY, poolZ = shrinkArg['pool']
    if poolX>1 or poolY>1:
        X = block_reduce(X, (1, poolX, poolY, poolZ, 1), np.max)
            
    padX,padY,padZ = shrinkArg['pad']
    if padX>0 or padY>0 or padZ>0:
        X = np.pad(X,((0,0),(padX,padX),(padY,padY),(padZ,padZ),(0,0)),'reflect')
     
    winX,winY,winZ = shrinkArg['win']
    strideX,strideY,strideZ = shrinkArg['stride']
    X = view_as_windows(X, (1,winX,winY,winZ,ch), (1,strideX,strideY,strideZ,ch))
    return X.reshape(X.shape[0], X.shape[1], X.shape[2], X.shape[3], -1)

# Example callback function for how to concate features from different hops
def Concat(X, concatArg):
    return X

def get_feat(X, p2, num_layers=4, output_all=False):
    # print('Level 1')
    if output_all == True:
        output = []
        output.append(p2.transform_singleHop(X, layer=0))
    else:
        output = p2.transform_singleHop(X, layer=0)

    if num_layers > 1:
        for i in range(num_layers - 1):
            if output_all == True:
                tmp = p2.transform_singleHop(output[-1], layer=i+1)
                output.append(tmp)
            else:
                output = p2.transform_singleHop(output, layer=i+1)

    return output

def save_feat(X, p2, BS=10, mode='tr', saveroot='./', num_layers=4, output_all=True):
    N_Full = X.shape[0]
    if BS>0:
        for i in range(int(np.ceil(N_Full/BS))):
            tmp_output = get_feat(X[i*BS:(i+1)*BS], p2, num_layers=num_layers, output_all=output_all)
            NUM_HOPS = len(tmp_output)
            for k in range(NUM_HOPS):
                with open(saveroot + mode + '_output_stage'+str(k+1)+'_'+str(i)+'.npy', 'wb') as f:
                    np.save(f, tmp_output[k])
            tmp_output = None
            gc.collect()

        for k in range(num_layers):
            output = []
            for i in range(int(np.ceil(N_Full/BS))):
                with open(saveroot + mode + '_output_stage'+str(k+1)+'_'+str(i)+'.npy', 'rb') as f:
                    output.append(np.load(f))
                os.remove(saveroot + mode + '_output_stage'+str(k+1)+'_'+str(i)+'.npy')
            output = np.concatenate(output,axis=0)
            print('Shape of features for layer {}: {}'.format(k+1, output.shape))
            with open(saveroot + mode + '_feature_Hop'+str(k+1)+'.npy', 'wb') as f:
                np.save(f, output)
            output = None
            gc.collect()
    else:
        output = get_feat(X, num_layers=num_layers, output_all=output_all)
        NUM_HOPS = len(output)
        for k in range(NUM_HOPS):
            with open(saveroot + mode + '_feature_Hop'+str(k+1)+'.npy', 'wb') as f:
                np.save(f, output)