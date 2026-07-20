import numpy as np
import matplotlib.pyplot as plt
from lib.feat.rft_lib import FeatureTest
from lib.feat.dft_lib import Disc_Feature_Test


class RFT:
    def __init__(self, num_bins=4, name='RFT'):
        self.num_bins = num_bins
        self.name = name
        self.clf = FeatureTest(loss='rmse')
        return
    
    def fit(self, x, y):
        rft_loss = self.clf.fit(x, y, n_bins=16)
        return np.array(rft_loss)
    
    def plot_loss_scatter(self, rft_loss_tr, rft_loss_val, saveroot):
        plt.scatter(rft_loss_tr, rft_loss_val)
        plt.xlabel('Train loss')
        plt.ylabel('Validation loss')
        plt.title('RFT loss distribution')
        plt.savefig(saveroot + 'RFT_scatter_' + str(self.name) + '.png')
        plt.close()
        return
    
    def plot_loss_curve(self, rft_loss, name, saveroot):
        loss = rft_loss.copy()
        loss.sort()
        idx = np.arange(1, len(loss)+1)
        plt.plot(idx, loss)
        plt.xlabel('Feature index')
        plt.ylabel('RFT loss')
        plt.title('RFT loss curve')
        plt.savefig(saveroot + 'RFT_curve_' + str(name) + '_' + str(self.name) + '.png')
        plt.close()
        return
    
    def plot_loss_hist_saab(self, rft_loss, feat_idx, saveroot):
        sorted_indices = np.argsort(rft_loss)
        rft_loss_sort = rft_loss[sorted_indices]
        feat_idx_sort = feat_idx[sorted_indices]

        # Divide loss into different layers
        loss = []
        for n in range(1, 7):
            temp_idx = np.where(feat_idx_sort==n)[0]
            loss.append(rft_loss_sort[temp_idx])

        plt.plot(np.arange(len(loss[0])), loss[0], label='3x3x3', color='blue')
        plt.plot(np.arange(len(loss[1])), loss[1], label='5x5x5', color='red')
        plt.plot(np.arange(len(loss[2])), loss[2], label='7x7x7', color='yellow')
        plt.plot(np.arange(len(loss[3])), loss[3], label='9x9x9 ', color='black')
        # plt.plot(np.arange(len(loss[4])), loss[4], label='11x11x11 ', color='green')
        # plt.plot(np.arange(len(loss[5])), loss[5], label='13x13x13 ', color='orange')

        plt.xlabel('Feature index')
        plt.ylabel('Loss of tarining set')
        plt.title('RFT loss curve')
        plt.legend()
        plt.savefig(saveroot + 'RFT_curve_saab_' + str(self.name) + '.png')
        plt.close()
        return
    
    def plot_loss_hist_lnt(self, rft_loss, feat_idx, saveroot, depth):
        sorted_indices = np.argsort(rft_loss)
        rft_loss_sort = rft_loss[sorted_indices]
        feat_idx_sort = feat_idx[sorted_indices]

        # Divide loss into different layers
        temp_idx = np.where(feat_idx_sort!=8)[0]
        loss_other = rft_loss_sort[temp_idx]
        temp_idx = np.where(feat_idx_sort==8)[0]
        loss_lnt = rft_loss_sort[temp_idx]

        plt.plot(np.arange(len(loss_other)), loss_other, label='Saab features', color='blue')
        plt.plot(np.arange(len(loss_lnt)), loss_lnt, label='LNT ', color='red')

        plt.xlabel('Feature index')
        plt.ylabel('Loss of tarining set')
        plt.title('RFT loss curve for depth ' + str(depth))
        plt.legend()
        plt.savefig(saveroot + 'RFT_curve_lnt_' + str(depth) + '.png')
        plt.close()
        return
    
    def plot_loss_hist_all(self, rft_loss, feat_idx, saveroot):
        sorted_indices = np.argsort(rft_loss)
        rft_loss_sort = rft_loss[sorted_indices]
        feat_idx_sort = feat_idx[sorted_indices]

        # Divide loss into different layers
        loss = []
        for n in range(1, 9):
            temp_idx = np.where(feat_idx_sort==n)[0]
            loss.append(rft_loss_sort[temp_idx])

        plt.plot(np.arange(len(loss[0])), loss[0], label='3x3x3', color='blue')
        plt.plot(np.arange(len(loss[1])), loss[1], label='5x5x5', color='red')
        plt.plot(np.arange(len(loss[2])), loss[2], label='7x7x7', color='yellow')
        plt.plot(np.arange(len(loss[3])), loss[3], label='9x9x9 ', color='black')
        # plt.plot(np.arange(len(loss[4])), loss[4], label='11x11x11 ', color='green')
        # plt.plot(np.arange(len(loss[5])), loss[5], label='13x13x13 ', color='orange')
        plt.plot(np.arange(len(loss[6])), loss[6], label='xyz coordinate ', color='purple')
        if len(loss[7]) > 0:
            plt.plot(np.arange(len(loss[7])), loss[7], label='LNT ', color='grey')

        plt.xlabel('Feature index')
        plt.ylabel('Loss of tarining set')
        plt.title('RFT loss curve')
        plt.legend()
        plt.savefig(saveroot + 'RFT_curve_seperate_' + str(self.name) + '.png')
        plt.close()
        return
    
def plot_joint_elbow(rft_loss_tr, rft_loss_val, name, saveroot):
    # Sort the index
    sorted_indices_tr = np.argsort(rft_loss_tr)
    sorted_indices_val = np.argsort(rft_loss_val)
    sorted_joint_tr = np.argsort(rft_loss_tr[sorted_indices_tr])
    sorted_joint_val = np.argsort(rft_loss_val[sorted_indices_tr])
    rft_loss_tr_sorted = rft_loss_tr[sorted_indices_tr]
    rft_loss_val_sorted = rft_loss_val[sorted_indices_val]

    # Plot joint loss figure
    plt.scatter(sorted_joint_tr, sorted_joint_val)
    plt.xlabel('Training index')
    plt.ylabel('Validation index')
    plt.title('RFT joint loss curve for LNT with depth '+str(name))
    plt.savefig(saveroot + 'LNT_joint_' + str(name) + '.png')
    plt.close()

    # Plot elbow loss curve
    plt.plot(np.arange(len(rft_loss_tr_sorted)), rft_loss_tr_sorted, label='training')
    plt.plot(np.arange(len(rft_loss_val_sorted)), rft_loss_val_sorted, label='validation')
    plt.legend()
    plt.xlabel('Feature index')
    plt.ylabel('RFT loss')
    plt.title('RFT elbow curve for LNT with depth '+str(name))
    plt.savefig(saveroot + 'LNT_elbow_' + str(name) + '.png')
    plt.close()

    distance = np.mean(rft_loss_val_sorted) - np.mean(rft_loss_tr_sorted)
    plt.plot(np.arange(len(rft_loss_tr_sorted)), rft_loss_tr_sorted, label='training')
    plt.plot(np.arange(len(rft_loss_val_sorted)), rft_loss_val_sorted-distance, label='validation')
    plt.legend()
    plt.xlabel('Feature index')
    plt.ylabel('RFT loss')
    plt.title('RFT normalized elbow curve for LNT with depth '+str(name))
    plt.savefig(saveroot + 'LNT_elbow_nor_' + str(name) + '.png')
    plt.close()
    return


def rft_feat_selection(feat_tr, tr_gt, feat_val, val_gt, imgroot, name, th=0.2):
    feat_select = RFT(name=name)
    feat_select_tr = FeatureTest(loss='rmse')
    tr_loss = feat_select_tr.fit(feat_tr, tr_gt, n_bins=16)
    feat_select_val = FeatureTest(loss='rmse')
    val_loss = feat_select_val.fit(feat_val, val_gt, n_bins=16)
    feat_select.plot_loss_scatter(tr_loss, val_loss, imgroot)
    tr_loss = (tr_loss-np.min(tr_loss))/(np.max(tr_loss)-np.min(tr_loss))
    val_loss = (val_loss-np.min(val_loss))/(np.max(val_loss)-np.min(val_loss))
    # feat_select.plot_loss_scatter(tr_loss, val_loss, imgroot)
    loss_difference = np.abs(val_loss-tr_loss)
    feat_idx_selected = np.where(loss_difference<=th)[0]
    return np.array(feat_idx_selected)

def dft_feat_selection(feat_tr, tr_gt, feat_val, val_gt, imgroot, name, th=0.2):
    NUM_CLS = np.unique(tr_gt).size
    dft = Disc_Feature_Test(num_class=NUM_CLS, num_Candidate=16, loss='entropy')
    tr_loss = dft.get_all_loss(feat_tr, tr_gt)
    val_loss = dft.get_all_loss(feat_val, val_gt)
    # tr_loss = (tr_loss-np.min(tr_loss))/(np.max(tr_loss)-np.min(tr_loss))
    # val_loss = (val_loss-np.min(val_loss))/(np.max(val_loss)-np.min(val_loss))
    feat_select = RFT(name=name)
    feat_select.plot_loss_scatter(tr_loss, val_loss, imgroot)
    loss_difference = np.abs(val_loss-tr_loss)
    feat_idx_selected = np.where(loss_difference<=th)[0]
    return np.array(feat_idx_selected)