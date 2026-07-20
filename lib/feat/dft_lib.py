import numpy as np
from tqdm import tqdm
import random 
import matplotlib.pyplot as plt
from skimage.measure import block_reduce
from skimage.util import view_as_windows, view_as_blocks


def cal_entropy_from_y(y_array, y_distribution, num_cls):
    prob = np.zeros(num_cls)
    for c in range(num_cls):
        prob[c] = np.sum(y_array==c)/y_distribution[c]
    prob = prob/np.sum(prob)

    prob_tmp = np.copy(prob)
    prob_tmp[prob_tmp==0] = 1
    tmp = np.sum(-1*prob*np.log(prob_tmp),axis=-1)

    return tmp/np.log(num_cls)

def cal_entropy(prob, num_cls=10):
    prob_tmp = np.copy(prob)
    prob_tmp[prob_tmp==0] = 1
    tmp = np.sum(-1*prob*np.log(prob_tmp),axis=-1)
    return tmp/np.log(num_cls)

def class_distribution(y, num_cls=10):
    distribution = np.zeros(num_cls)
    for c in range(num_cls):
        distribution[c] = y.tolist().count(c)
    return distribution


def cal_weighted_H(X, y, bound, num_cls=10): # weighted entropy
    classwise = class_distribution(y, num_cls=num_cls)

    # only two bins
    if np.sum(X<bound)==0 or np.sum(X>=bound)==0:
        wH = 1
    else:
        left_y = y[X<bound]
        right_y = y[X>=bound]
        left_num = left_y.size
        right_num = right_y.size

        entropy = np.array([cal_entropy_from_y(left_y, classwise, num_cls), cal_entropy_from_y(right_y, classwise, num_cls)]).reshape(-1,1)

        num = np.array([left_num, right_num]).reshape(1,-1)
        num = num/np.sum(num,keepdims=1)

        wH = num @ entropy
    return wH


class Disc_Feature_Test():
    def __init__(self, num_class=10, num_Candidate=16, loss='entropy'):
        self.num_class = num_class
        self.B_ = num_Candidate
        self.loss = loss
        self.loss_list = []

    def binning(self,x,y):
        if np.max(x) ==  np.min(x):
            return 1 

        # B bins (B-1) candicates of partioning point
        candidates = np.arange(np.min(x),np.max(x),(np.max(x)-np.min(x))/(self.B_))
        candidates = candidates[1:]
        candidates = np.unique(candidates)

        loss_i = np.zeros(candidates.shape[0])
        # if self.loss == 'cross_entropy':
        #     for idx in range(candidates.shape[0]):
        #         loss_i[idx] = cal_weighted_CE(x, y, candidates[idx],num_cls=self.num_class)
        # elif self.loss == 'entropy':
        for idx in range(candidates.shape[0]):
            loss_i[idx] = cal_weighted_H(x, y, candidates[idx],num_cls=self.num_class)

        best_loss = np.min(loss_i)

        return best_loss

    def loss_estimation(self, x, y):
        x = x.astype('float64')
        y = y.astype('int64')
        y = y.squeeze()
        minimum_loss = self.binning(x.squeeze(), y)
        return minimum_loss

    def get_all_loss(self, X, Y):
        '''
        Parameters
        ----------
        X : shape (N, P).
        Y : shape (N).

        Returns
        -------
        feat_loss: DFT loss for all the feature dimensions. The smaller, the better.
        '''
        idx = np.arange(0, len(X), 1)
        if(len(idx)>10000000):
            sel = random.sample(idx.tolist(), 10000000)
        else:
            sel = idx

        feat_loss = np.zeros(X.shape[-1])
        for k in tqdm(range(X.shape[-1])):
            feat_loss[k] = self.loss_estimation(X[sel,[k]], Y[sel])
        return feat_loss