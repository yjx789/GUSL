import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import TruncatedSVD
import xgboost as xgb


def select_comb(gt):
    num = len(gt)
    gt_comb = np.zeros((num, 2))
    gt_comb[:, 0] = 1 - gt
    gt_comb[:, 1] = gt
    return gt_comb


class LNT:
    def __init__(self, depth, num_tree, mode, saveroot=None, name=None):
        self.svd = []
        self.depth = depth
        self.num_tree = num_tree
        self.mode = mode
        self.saveroot = saveroot
        self.name = name
        return


    def fit(self, x, y, plot=False):
        print('Mode {}'.format(self.mode))
        if self.mode == 'gpu':
            params = {
                'tree_method': 'gpu_hist',
                'objective': 'reg:squarederror',
                'max_depth': self.depth,
                'min_child_weight': 1,
                'subsample': 1,
                'colsample_bytree': 1,
                'n_estimators': self.num_tree,
                'learning_rate': 0.1,
            }
        else:
            params = {
                'objective': 'reg:squarederror',
                'max_depth': self.depth,
                'min_child_weight': 1,
                'subsample': 1,
                'colsample_bytree': 1,
                'n_estimators': self.num_tree,
                'learning_rate': 0.1,
            }

        model = xgb.XGBRegressor(**params)
        model.fit(x, y)

        trees_df = model.get_booster().trees_to_dataframe()
        tree_features = set()
        for tree_index in range(self.num_tree):
            df = trees_df[trees_df['Tree'] == tree_index]
            fs = df[df['Feature'] != 'Leaf']['Feature'].unique()
            fs = tuple(sorted(int(f[1:]) for f in fs))
            tree_features.add(fs)
        tree_features = [np.array(fs) for fs in tree_features]
        print('LNT feature dimension {}'.format(len(tree_features)))

        num_features = x.shape[-1]
        num_tree_features = 0
        for i in range(len(tree_features)):
            selected = tree_features[i]
            selected = [int(idx) for idx in selected]
            if len(selected) > 0:
                num_tree_features += 1
        A = np.zeros((num_features, num_tree_features))

        count = 0
        for i in range(len(tree_features)):
            selected = tree_features[i]
            selected = [int(idx) for idx in selected]
            if len(selected) > 0:
                X_sel = x[:, selected]

                lin_reg = LinearRegression()
                lin_reg.fit(X_sel, y)

                theta = np.zeros(num_features)
                theta[selected] = lin_reg.coef_

                A[:, count] = theta
                count += 1

        self.svd.append(A)
        return

    def transform(self, x):
        res = []
        for n in range(0, len(self.svd)):
            temp_kernel = self.svd[n]
            res.append(x @ temp_kernel)
        res = np.concatenate(res, axis=-1)
        return res
    