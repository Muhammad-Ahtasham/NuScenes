  #copyright (c) OpenMMLab. All rights reserved.

import numpy as np
import torch
from torch.nn import functional as F
import cv2
import time
import os


class SimplifiedPreprocess:
   def __init__(self):

        self.mean = [116.28,103.53,123.675]
        self.std = [57.12,57.375,58.395]
        # self.mean = [103.530, 116.280, 123.675]
        # self.std = [1.0, 1.0, 1.0]
        self.pad_size_divisor=1 # To remove padding we modified 32 to 1
        self.pad_value=0

   def transpose_image(self, np_image):
 
        transposed_np_image = np.transpose(np_image, (2, 0, 1)) # (3, 900, 1600)

        assert  transposed_np_image.shape[0] == 3, (
                            'the input numpy '
                            'should be in shape of (3, H, W), but got the '
                            f'numpy with shape {transposed_np_image.shape}')
        return transposed_np_image
    
   def tranform_image_and_convert_to_float(self, np_img):
       # channel transform
       np_img = np_img[[2, 1, 0], ...]
       # Convert to float after channel conversion to ensure efficiency
       np_img = np_img.astype(float)
       return np_img
   
   def normalize_image(self, np_img):
       # Normalization
       return (np_img - np.array(self.mean).reshape(3, 1, 1)) / np.array(self.std).reshape(3, 1, 1)

   def pad_and_stack_images(self, normalized_np_imgs):
        # Pad and stack .
        dim = normalized_np_imgs[0].ndim
        num_img = len(normalized_np_imgs)
        all_sizes = np.array([normalized_np_img.shape for normalized_np_img in normalized_np_imgs])
        max_sizes = np.ceil(
            np.max(all_sizes, axis=0) / self.pad_size_divisor) * self.pad_size_divisor
        padded_sizes = max_sizes - all_sizes
        # The first dim normally means channel,  which should not be padded.
        padded_sizes[:, 0] = 0
        if np.sum(padded_sizes) == 0:           
            preprocessed_imgs_tensor = torch.tensor(normalized_np_imgs).float()
            return preprocessed_imgs_tensor.numpy()
    
        # This array will store the padding amounts for each image along each dimension
        pad = np.zeros((num_img, 2 * dim), dtype=int)
        pad[:, 1::2] = padded_sizes[:, np.arange(dim - 1, -1, -1)]
        batch_imgs_tensor = []
        preprocessed_imgs_tensor = torch.tensor(normalized_np_imgs)
        for idx, preprocessed_img_tensor in enumerate(preprocessed_imgs_tensor):
            batch_imgs_tensor.append(
            F.pad(preprocessed_img_tensor, tuple(pad[idx].tolist()), value=self.pad_value).float())

        stacked_batch_imgs_tensor = torch.stack(batch_imgs_tensor)
        return stacked_batch_imgs_tensor.numpy()
       
   def load_and_resize_img(self, img_path, new_size = (1600,900)):
        # # Read the image using OpenCV
        image = cv2.imread(img_path)
        # Resize the image using OpenCV
        resized_image = cv2.resize(image, new_size)
        return resized_image
   

   def preprocess_images(self, np_imgs):
        normalized_np_imgs = []
        
        for np_img in np_imgs:
            np_img = self.transpose_image(np_img)
            np_img = self.tranform_image_and_convert_to_float(np_img)
            np_img = self.normalize_image(np_img)
            normalized_np_imgs.append(np_img)

        preprocessed_imgs = self.pad_and_stack_images(normalized_np_imgs)
        return preprocessed_imgs



if __name__ == "__main__": 

    st = time.time()
    image_pth = "D:/software_motion/mmdetection3d/mmdetection3d/demo/data/nuscenes/n015-2018-07-24-11-22-45+0800__CAM_BACK__1532402927637525.jpg"
    simplified_process = SimplifiedPreprocess()
    loaded_np_images = [simplified_process.load_and_resize_img(image_pth)]
    preprocessed_images = simplified_process.preprocess_images(loaded_np_images)
    np.save('data_out_pre.npy', preprocessed_images)
    
    en = time.time()
    print(f'Preprocess Time of Execution: {en-st} ms')