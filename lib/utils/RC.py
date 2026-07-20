import numpy as np
import gc
from matplotlib import pyplot as plt
import pickle
from sklearn.linear_model import LinearRegression
import xgboost as xgb


def truncation(data):
    data[data<0] = 0
    data[data>1] = 1
    return data


class RC:
    def __init__(self, iteration, n_trees, film_tr, film_val, FS, savepath, mode, name=None):
        self.num_iteration = iteration
        self.n_trees = n_trees
        self.film_tr = film_tr
        self.film_val = film_val
        self.FS = FS
        self.savepath = savepath
        self.mode = mode
        self.name = name
        self.clf = []

    def fit(self, x_tr, y_tr, x_val, y_val):
        mse_tr = []
        mse_val = []
        
        for ite in range(0, self.num_iteration+1):
            if ite == 0:
                pred_tr = self.film_tr
                pred_val = self.film_val

            else:
                # clf = LinearRegression()
                if self.mode == 'gpu':
                    clf = xgb.XGBRegressor(tree_method='gpu_hist', n_estimators=self.n_trees)
                else:
                    clf = xgb.XGBRegressor(n_estimators=self.n_trees)

                clf.fit(x_tr, residual_tr)
                self.clf.append(clf)

                pred_tr = clf.predict(x_tr)
                pred_val = clf.predict(x_val)
                
                pred_tr += previous_tr
                pred_val += previous_val
            
            pred_tr = truncation(pred_tr)
            pred_val = truncation(pred_val)
            previous_tr = pred_tr
            previous_val = pred_val
            residual_tr = y_tr - pred_tr
            residual_val = y_val - pred_val

            # Calculate MSE
            temp_mse_tr = self.calculate_mse(pred_tr, y_tr)
            temp_mse_val = self.calculate_mse(pred_val, y_val)
            mse_tr.append(temp_mse_tr)
            mse_val.append(temp_mse_val)
            print('Iteration:{}, train MSE:{}, validation MSE:{}'.format(ite, temp_mse_tr, temp_mse_val))
        
        self.plot_mse(mse_tr, mse_val)
        return truncation(pred_tr), truncation(pred_val)
    
    def calculate_mse(self, X, Y):
        mse = np.sum(np.square(np.abs(Y - X))) / len(X)
        return mse
    
    def predict(self, X, film):

        for tree in range(0, len(self.clf)):
            if tree == 0:
                pred = film
            else:
                pred = self.clf[tree-1].predict(X)
                pred += previous
            
            pred = truncation(pred)
            previous = pred
        return truncation(pred)
    
    def plot_mse(self, mse_tr, mse_val):
        x = np.arange(self.num_iteration+1) + 1
        plt.plot(x, mse_tr, color='b', marker='o', label='Training MSE', markersize=4)
        plt.plot(x, mse_val, color='r', marker='o', label='Validation MSE', markersize=4)
        plt.xlabel('iteration')
        plt.ylabel('MSE')
        plt.title(f'MSE per iteration: {self.name}')
        plt.legend()
        plt.savefig(self.savepath + 'MSE_curve.png')
        plt.close()
        return
    
    def plot_distribution(self, data, name):
        plt.hist(data, bins=10, color='b')
        plt.xlabel('Density')
        plt.ylabel('Frequency')
        plt.title('Histogram for ' + str(name))
        plt.savefig(self.savepath + 'Histogram_' + str(name) + '.png')
        plt.close()
        return

    def save(self, save_path):
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
