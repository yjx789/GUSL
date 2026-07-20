import warnings
warnings.filterwarnings("ignore")

import os, cv2, gc, pickle
import SimpleITK as sitk
import numpy as np
import xgboost as xgb
from skimage.measure import block_reduce
from skimage.util import view_as_windows
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import TruncatedSVD
from scipy.ndimage import binary_closing
from scipy import ndimage as ndi

from lib.lib_3Dprocess import interp_3D,interp_3D_GT, hist_equalise, get_location
from lib.encoder.utils import Concat, Shrink, get_feat
from lib.encoder.voxelhop2 import Voxelhop
from lib.utils.dsc import binarize, truncation
from lib.utils.roi import ROI
from lib.utils.RC import RC
from lib.utils.xyz_coord import get_position
from lib.feat.rft import rft_feat_selection
from lib.feat.lnt import LNT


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


class JiaxinProstGlandProject():
    def __init__(self, root, data, gpu=True):
        self.root = root
        self.data = data
        self.spacing = data.GetSpacing()
        self.gpu = gpu
        self.shape = None
        self.shape_resize = None
        self.shape_crop = None
        self.pred_whole = None
        self.array1 = None
        self.array2 = None
        self.crop = []
        self.feat1 = []
        self.feat2 = []
        self.pred1 = []
        self.pred2_whole = []
        self.pred2_tz = []
        self.pred2_pz = []
        return
    
    def resize_stage1(self):
        # Transfer to numpy array
        img = sitk.GetArrayFromImage(self.data)
        img = np.moveaxis(img, 0, -1)
        img = img.astype('float32')

        img = np.rot90(img, k=2, axes=(0, 1))
        self.shape = img.shape

        # Resize
        img = interp_3D(img, 128, 128, 24)

        img = img[np.newaxis,:,:,:]
        self.array1 = hist_equalise(img)
        return
    
    def resize_stage2(self):
        # Resample
        target_spacing = (0.3906, 0.3906, 3.0)
        data_resized = resample_sitk_image(self.data, out_spacing=target_spacing, is_label=False, default_value=0)

        # Transfer to numpy array
        # img = sitk.GetArrayFromImage(data_resized)
        img = sitk.GetArrayFromImage(self.data)
        img = np.moveaxis(img, 0, -1)
        img = img.astype('float32')

        img = np.rot90(img, k=2, axes=(0, 1))
        self.shape_resize = img.shape
        self.pred_whole = interp_3D(self.pred_whole, self.shape_resize[0], self.shape_resize[1], self.shape_resize[2])

        # Resize
        cent_n, max_n = get_location(self.pred_whole)
        temp_channel = self.pred_whole.shape[-1]
        self.crop = [cent_n, max_n, temp_channel]
        img = img[(cent_n[0]-max_n[0]):(cent_n[0]+max_n[0]), (cent_n[1]-max_n[1]):(cent_n[1]+max_n[1]), max(cent_n[2]-max_n[2], 0):min(cent_n[2]+max_n[2], temp_channel)]
        self.shape_crop = img.shape
        img = interp_3D(img, 128, 128, 18)

        img = img[np.newaxis,:,:,:]
        self.array2 = hist_equalise(img)
        return
    
    def get_feat(self, stage):
        # Initialize
        shrinkArgs = [{'func':Shrink, 'win':[3,3,3], 'stride': [1,1,1], 'pad':[1,1,1], 'pool': [1,1,1]}, 
                      {'func': Shrink, 'win':[3,3,3], 'stride': [1,1,1], 'pad':[1,1,1], 'pool': [2,2,1]},
                      {'func': Shrink, 'win':[3,3,3], 'stride': [1,1,1], 'pad':[1,1,1], 'pool': [2,2,1]},
                      {'func': Shrink, 'win':[3,3,3], 'stride': [1,1,1], 'pad':[1,1,1], 'pool': [2,2,1]}]
        SaabArgs = [{'num_AC_kernels':-1, 'needBias':False, 'cw': False},
                    {'num_AC_kernels':-1, 'needBias':True, 'cw':True},
                    {'num_AC_kernels':-1, 'needBias':True, 'cw':True},
                    {'num_AC_kernels':-1, 'needBias':True, 'cw':True}]
        concatArg = {'func':Concat}

        # Load model
        p2 = Voxelhop(depth=4,
                      TH1=0.0001,
                      TH2=0.0001,
                      SaabArgs=SaabArgs,
                      shrinkArgs=shrinkArgs,
                      concatArg=concatArg)
        p2.load(self.root+str(stage)+'_model/VoxelHop_3')
        
        # Get feature
        if stage == 1:
            data = self.array1[:,:,:,:,np.newaxis]
            self.feat1 = get_feat(data, p2, num_layers=4, output_all=True)
        else:
            data = self.array2[:,:,:,:,np.newaxis]
            self.feat2 = get_feat(data, p2, num_layers=4, output_all=True)
        return
    
    def get_initial_pred_help(self, stage, feat, model, depth_lnt, ls_list, height, width, channel):
        # Expand feature
        temp_blocks = view_as_windows(np.pad(feat,((0,0),(1,1),(1,1),(0,0),(0,0)),'reflect'), (1,3,3,1,1), (1,1,1,1,1))
        saab_feat = temp_blocks.reshape(1, height, width, channel, -1)
        test_F = saab_feat.reshape(-1, saab_feat.shape[-1])

        # Get xyz coordinate into features
        xyz_map = np.tile(get_position(height,width,channel),(1,1,1,1,1))
        test_xyz = xyz_map.reshape(-1,3)
        scaler = model['scaler']
        test_xyz = scaler.transform(test_xyz)
        feat_test = np.concatenate((test_F, test_xyz),axis=-1)

        # LNT feature generation
        feat_lnt_test = feat_test @ model['lnt_linear']
        for depth in depth_lnt:
            feat_gene = model['lnt_'+str(depth)] 
            test_new_feat = feat_gene.transform(feat_test)
            if stage == 1:
                feat_idx_selected = model['rft_'+str(depth)] 
                test_new_feat = test_new_feat[:, feat_idx_selected]
                
            feat_lnt_test = np.concatenate((feat_lnt_test, test_new_feat), axis=-1)
            test_new_feat=None
            gc.collect()
        feat_test_all = np.concatenate((feat_test, feat_lnt_test), axis=1)

        # Renormalize the feature
        feat_mean = model['feat_mean'] 
        feat_std = model['feat_std'] 
        feat_test_all -=  feat_mean
        feat_test_all /= feat_std

        # Obtain initial probability map
        clf1 = model['clf1'] 
        test_film = clf1.predict(feat_test_all)

        # Label smoothing
        for i in range(len(ls_list)):
            temp_win = ls_list[i]
            temp_reflect = int(temp_win/2)
            test_film_3D = np.pad(test_film.reshape(1,height, width, channel),((0,0),(temp_reflect,temp_reflect),(temp_reflect,temp_reflect),(temp_reflect,temp_reflect)),'reflect')
            test_F_clf_pro = view_as_windows(test_film_3D, (1,temp_win,temp_win,temp_win), (1,1,1,1)).reshape(1*height*width*channel,-1)
            test_film_3D=None
            gc.collect()

            clf2 = model['clf2'] 
            test_film_roi = clf2.predict(test_F_clf_pro)
            test_film = truncation(test_film_roi)
            test_F_clf_pro = None
            gc.collect()

        # Save results
        test_film = test_film.reshape(1,height, width, channel)
        return test_film
    
    def get_initial_pred(self, stage):
        # Initialize
        height = 16
        width = 16
        if stage == 1:
            self.resize_stage1()
            self.get_feat(stage)
            channel = 24
            ls_list = [5]
            depth_lnt = [3,4,5,6]
            feat = self.feat1[3]
        else:
            self.resize_stage2()
            self.get_feat(stage)
            channel = 18
            ls_list = [3]
            depth_lnt = [3,4]
            feat = self.feat2[3]
        
        # Load model
        if stage == 1:
            with open(self.root+str(stage)+'_model/level5.pkl', 'rb') as file:
                model = pickle.load(file)
            test_film = self.get_initial_pred_help(stage, feat, model, depth_lnt, ls_list, height, width, channel)
            self.pred1.append(test_film)
        else:
            with open(self.root+str(stage)+'_model/whole_level5.pkl', 'rb') as file:
                model_whole = pickle.load(file)
            test_film = self.get_initial_pred_help(stage, feat, model_whole, depth_lnt, ls_list, height, width, channel)
            self.pred2_whole.append(test_film)
        return
    
    def rc_pred_help(self, stage, level, ls_list, depth_lnt, win_list, H_list, W_list, C_list, pred, feat, height, width, channel, model):
        # ROI region selection
        roi_selection = ROI(H_list, W_list, C_list, win_list, False, level)
        roi_test, test_film = roi_selection.interface(pred[4-level], model['roi'])
        idx_test_pure = np.where(roi_test==0)[0]
        idx_test = np.where(roi_test==1)[0]

        # Expand feature
        temp_blocks = view_as_windows(np.pad(feat,((0,0),(1,1),(1,1),(0,0),(0,0)),'reflect'), (1,3,3,1,1), (1,1,1,1,1))
        saab_feat = temp_blocks.reshape(height*width*channel, -1)
        test_F = saab_feat.reshape(-1, saab_feat.shape[-1])
        test_F = test_F[idx_test]

        # Get xyz coordinate into features
        xyz_map = np.tile(get_position(height,width,channel),(1,1,1,1,1))
        test_xyz = xyz_map.reshape(-1,3)
        scaler = model['scaler']
        test_xyz = scaler.transform(test_xyz)        
        feat_test = np.concatenate((test_F, test_xyz[idx_test]),axis=-1)

        # RFT feature selection
        if stage == 2:
            feat_idx_selected = model['rft'] 
            feat_test = feat_test[:, feat_idx_selected]

        # LNT feature generation
        feat_lnt_test = feat_test @ model['lnt_linear']
        for depth in depth_lnt:
            feat_gene = model['lnt_'+str(depth)] 
            test_new_feat = feat_gene.transform(feat_test)
            if stage == 1:
                feat_idx_selected = model['rft_'+str(depth)] 
                test_new_feat = test_new_feat[:, feat_idx_selected]
            feat_lnt_test = np.concatenate((feat_lnt_test, test_new_feat), axis=-1)
            test_new_feat=None
            gc.collect()
        feat_test_all = np.concatenate((feat_test, feat_lnt_test), axis=1)

        # Renormalize the feature
        feat_mean = model['feat_mean'] 
        feat_std = model['feat_std'] 
        feat_test_all -=  feat_mean
        feat_test_all /= feat_std

        # Residual correction
        clf1 = model['clf1'] 
        test_prob_roi = clf1.predict(feat_test_all, test_film[idx_test])
        test_prob = test_film
        test_prob[idx_test] = test_prob_roi

        # Label smoothing
        if level==4:
            temp_win = ls_list[level-1]
            temp_reflect = int(temp_win/2)
            for i in range(1):
                test_prob_3D = np.pad(test_prob.reshape(1,height, width, channel),((0,0),(temp_reflect,temp_reflect),(temp_reflect,temp_reflect),(temp_reflect,temp_reflect)),'reflect')
                test_F_clf_pro = view_as_windows(test_prob_3D, (1,temp_win,temp_win,temp_win), (1,1,1,1)).reshape(1*height*width*channel,-1)
                test_prob_3D=None
                gc.collect()

                clf2 = model['clf2'] 
                test_prob_roi = clf2.predict(test_F_clf_pro)
                test_prob = truncation(test_prob_roi)
                test_F_clf_pro = None
                gc.collect()

        # Save results
        test_prob = test_prob.reshape(1,height, width, channel)
        return test_prob

    def rc_pred(self, stage, level):
        # Initialize
        win_list = [9, 7, 5, 3]
        H_list = [128,64,32,16]
        W_list = [128,64,32,16]
        if stage == 1:
            C_list = [24,24,24,24]
            ls_list = [9,7,5,3]
            depth_lnt = [3,4,5,6]
            pred = self.pred1
            feat = self.feat1[level-1]
        else:
            C_list = [18,18,18,18]
            ls_list = [5,5,5,5]
            depth_lnt = [3,4]
            pred_whole = self.pred2_whole
            feat = self.feat2[level-1]
        height = H_list[level-1]
        width = W_list[level-1]
        channel = C_list[level-1]
        
        # Load model
        if stage == 1:
            with open(self.root+str(stage)+'_model/level'+str(level)+'.pkl', 'rb') as file:
                model = pickle.load(file)
            test_prob = self.rc_pred_help(stage, level, ls_list, depth_lnt, win_list, H_list, W_list, C_list, pred, feat, height, width, channel, model)
            self.pred1.append(test_prob)
        else:
            with open(self.root+str(stage)+'_model/whole_level'+str(level)+'.pkl', 'rb') as file:
                model_whole = pickle.load(file)
            test_prob_whole = self.rc_pred_help(stage, level, ls_list, depth_lnt, win_list, H_list, W_list, C_list, pred_whole, feat, height, width, channel, model_whole)
            self.pred2_whole.append(test_prob_whole)
        return
    
    def resize(self, stage):
        if stage == 1:
            temp_pred = self.pred1[-1]
            res = interp_3D(temp_pred[0], self.shape[0], self.shape[1], self.shape[2])
            res = binarize(res, 0.5)
            res = np.rot90(res, k=2, axes=(0, 1))
            return res

        else:
            cent_n, max_n, temp_channel = self.crop[0], self.crop[1], self.crop[2]

            # temp_pred_whole = self.pred2_whole[-1]
            temp_pred_whole = self.pred2_whole[2]

            res_whole = np.zeros(self.shape_resize)
            res_whole_crop = interp_3D(temp_pred_whole[0], self.shape_crop[0], self.shape_crop[1], self.shape_crop[2])
            res_whole[(cent_n[0]-max_n[0]):(cent_n[0]+max_n[0]), (cent_n[1]-max_n[1]):(cent_n[1]+max_n[1]), max(cent_n[2]-max_n[2], 0):min(cent_n[2]+max_n[2], temp_channel)] = res_whole_crop
            res_whole = interp_3D(res_whole, self.shape[0], self.shape[1], self.shape[2])
            res_whole = binarize(res_whole, 0.4)
            res_whole = np.rot90(res_whole, k=2, axes=(0, 1))

            # temp_pred_tz = self.pred2_tz[-1]
            # res_tz = np.zeros(self.shape)
            # res_tz_crop = interp_3D(temp_pred_tz[0], self.shape_crop[0], self.shape_crop[1], self.shape_crop[2])
            # res_tz[(cent_n[0]-max_n[0]):(cent_n[0]+max_n[0]), (cent_n[1]-max_n[1]):(cent_n[1]+max_n[1]), max(cent_n[2]-max_n[2], 0):min(cent_n[2]+max_n[2], temp_channel)] = res_tz_crop
            # res_tz = binarize(res_tz, 0.47)
            # res_tz = np.rot90(res_tz, k=2, axes=(0, 1))

            # temp_pred_pz = self.pred2_pz[-1]
            # res_pz = np.zeros(self.shape)
            # res_pz_crop = interp_3D(temp_pred_pz[0], self.shape_crop[0], self.shape_crop[1], self.shape_crop[2])
            # res_pz[(cent_n[0]-max_n[0]):(cent_n[0]+max_n[0]), (cent_n[1]-max_n[1]):(cent_n[1]+max_n[1]), max(cent_n[2]-max_n[2], 0):min(cent_n[2]+max_n[2], temp_channel)] = res_pz_crop
            # res_pz = binarize(res_pz, 0.47)
            # res_pz = np.rot90(res_pz, k=2, axes=(0, 1))
            return res_whole
    
    def ellipsoid_structure(self):
        radius_mm = (2*self.spacing[0], 2*self.spacing[1], 1*self.spacing[2])
        rx, ry, rz = radius_mm
        sx, sy, sz = self.spacing

        nx = int(np.ceil(rx / sx))
        ny = int(np.ceil(ry / sy))
        nz = int(np.ceil(rz / sz))

        x = np.arange(-nx, nx + 1) * sx
        y = np.arange(-ny, ny + 1) * sy
        z = np.arange(-nz, nz + 1) * sz

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        return (X**2 / rx**2 + Y**2 / ry**2 + Z**2 / rz**2) <= 1
    
    def keep_largest_cc_3d(self, mask, connectivity=1):
        structure = ndi.generate_binary_structure(rank=3, connectivity=connectivity)
        labeled, num = ndi.label(mask, structure=structure)

        if num == 0:
            return mask01.astype(int)

        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        largest_label = sizes.argmax()

        out = (labeled == largest_label).astype(int)
        return out
    
    def keep_largest_cc_per_slice(self, mask, connectivity=2):
        if mask.ndim != 3:
            raise ValueError(f"mask must be 3D, got shape {mask.shape}")

        # ensure binary foreground for labeling
        mask_bin = (mask > 0)

        H, W, D = mask_bin.shape
        out = np.zeros_like(mask_bin, dtype=np.int32)

        structure2d = ndi.generate_binary_structure(rank=2, connectivity=connectivity)

        for z in range(D):
            sl = mask_bin[:, :, z]
            if not np.any(sl):
                continue

            labeled, num = ndi.label(sl, structure=structure2d)
            if num == 0:
                continue

            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            largest_label = sizes.argmax()

            out[:, :, z] = (labeled == largest_label).astype(np.int32)

        return out
    
    def post_processing(self, data):
        # Morphological closing
        structure = self.ellipsoid_structure()
        closed = binary_closing(data.astype(bool), structure=structure)
        clean = self.keep_largest_cc_3d(closed, connectivity=1)
        clean = self.keep_largest_cc_per_slice(clean, connectivity=2).astype(int)
        return clean
    
    def stage1(self):
        for n in range(4, 0, -1):
            if n == 4:
                self.get_initial_pred(1)
            self.rc_pred(1,n)
        res = self.resize(1)
        res = self.post_processing(res.astype(int))
        return res
    
    def stage2(self, pred):
        self.pred_whole = np.rot90(pred, k=2, axes=(0, 1))
        for n in range(4, 0, -1):
            if n == 4:
                self.get_initial_pred(2)
            self.rc_pred(2,n)
        res_whole = self.resize(2)
        res_whole = self.post_processing(res_whole.astype(int))
        return res_whole