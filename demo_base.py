import os
import json
import cv2
import torch
import onnxruntime as ort
from pathlib import Path
from datetime import datetime
from preprocess import SimplifiedPreprocess
from postprocess_base import SimplifiedPostprocess
from mmengine.utils import mkdir_or_exist
from mmdet3d.core.visualizer.image_vis import draw_camera_bbox3d_on_img
from mmdet3d.core.bbox import CameraInstance3DBoxes
import mmcv
import numpy as np
import time
from glob import glob

# Manually defining the InstanceData class
class InstanceData:
    def __init__(self):
        self.bboxes_3d = None
        self.scores_3d = None
        self.labels_3d = None
        self.attr_labels = None

class inference_on_images:
    def __init__(self, intrinsct_dictionary: dict, model_pth: str, new_size: tuple, visualization="", save_txt=""):

        self.intrinscit_dictionary = intrinsct_dictionary
        self.model_pth = model_pth
        self.new_size = new_size

        # Specify the execution providers here
        self.onnx_model = ort.InferenceSession(model_pth, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])

        self.visualization_path = visualization
        self.save_txt = save_txt

        self.prediction = []
        self.ground_truth = []
        self.bbox_2d = []

        self.global_time_counter = -1
        self.pre_time = []
        self.post_time = []
        self.model_time = []
        self.pipline_time = []

    def __preprocess(self):
        self.simplified_process = SimplifiedPreprocess()
        self.loaded_np_image = self.simplified_process.load_and_resize_img(self.image_pth, self.new_size)
        st_pre = time.time()
        self.preprocessed_images = self.simplified_process.preprocess_images([self.loaded_np_image])
        en_pre = time.time()
        if self.global_time_counter == -1 or self.global_time_counter >= 9:
            self.pre_time.append((en_pre - st_pre) * 1000)

    def __inference_onnx(self):
        st_model = time.time()
        input_data = {"img": self.preprocessed_images}
        self.model_output = self.onnx_model.run(None, input_data)
        en_model = time.time()
        self.model_time.append((en_model - st_model) * 1000)

    def __postprocess_onnx(self):
        image = cv2.imread(self.image_pth)
        camera_name = os.path.basename(os.path.dirname(self.image_pth))
        cam2img_file_path = '/home/perception/Muhammad_Shazal/update_demo/up/mmdetection3d/camera_intrinsics.json'
        with open(cam2img_file_path, 'r') as file:
            cam2img_matrices = json.load(file)
        cam2img = cam2img_matrices.get(camera_name, None)
        cam2img = np.array(cam2img)
        self.cam2img = cam2img
        input_h = self.new_size[1]
        input_w = self.new_size[0]
        raw_h = 900
        raw_w = 1600  # nuscenes dataset's size
        img_resize_scale_h_ = raw_h / input_h
        img_resize_scale_w_ = raw_w / input_w
        pixel = np.array([img_resize_scale_h_ / cam2img[0, 0], img_resize_scale_w_ / cam2img[1, 1]])

        pixel_size = np.linalg.norm(pixel)
        depth_factor_ = 1 / (pixel_size * 500)

        img_ids = [0]
        self.simplified_postprocessor = SimplifiedPostprocess(cam2img=cam2img)
        cls_scores = [self.model_output[i] for i in range(0, 25, 5)]
        bbox_preds = [self.model_output[i] for i in range(1, 25, 5)]
        dir_cls_preds = [self.model_output[i] for i in range(2, 25, 5)]
        centernesses = [self.model_output[i] for i in range(3, 25, 5)]
        bbox_2d_preds = [self.model_output[i] for i in range(4, 25, 5)]

        self.simplified_postprocess_output = self.simplified_postprocessor.predict_by_feat(cls_scores,
                                                                             bbox_preds,
                                                                             dir_cls_preds,
                                                                             centernesses,
                                                                             img_ids,
                                                                             depth_factor_,
                                                                             bbox_2d_preds,
                                                                             img_resize_scale_h_,
                                                                             img_resize_scale_w_,
                                                                             np.array(image),
                                                                             self.new_size)

    def __postprocess(self,ID):
        st_post = time.time()
        self.__postprocess_onnx()
        en_post = time.time()
        self.post_time.append((en_post - st_post) * 1000)

    def __output_creator(self):
        self.pred_instances_3d = InstanceData()  # Use the manually defined InstanceData class
        self.pred_instances_3d.bboxes_3d = torch.tensor(self.simplified_postprocess_output[0].bboxes_3d)
        self.pred_instances_3d.scores_3d = torch.tensor(self.simplified_postprocess_output[0].scores_3d)
        self.pred_instances_3d.labels_3d = torch.tensor(self.simplified_postprocess_output[0].labels_3d)
        return self.pred_instances_3d

    def __visualization(self,ID):
        image = cv2.imread(self.image_pth)

        # Modify the file name by appending "_pred"
        pred_img_name = ID + "_pred.jpg"
        camera_bboxes = CameraInstance3DBoxes(self.pred_instances_3d.bboxes_3d.numpy())
        # Construct the new path by replacing the file name
        pred_img_pth = os.path.join(self.visualization_path, pred_img_name)
        img_with_bboxes = draw_camera_bbox3d_on_img(camera_bboxes, image, self.cam2img, None)

        mmcv.imwrite(img_with_bboxes, pred_img_pth)

    def __write_the_result(self,ID):
        pred_instances_3d = InstanceData()  # Use the manually defined InstanceData class

        pred_instances_3d.bboxes_3d = torch.tensor(self.simplified_postprocess_output[0].bboxes_3d)
        pred_instances_3d.scores_3d = torch.tensor(self.simplified_postprocess_output[0].scores_3d)
        pred_instances_3d.labels_3d = torch.tensor(self.simplified_postprocess_output[0].labels_3d)

        scores_txt = open(fr"{self.save_txt}/{ID}_scores.txt", "w")
        bboxes_txt = open(fr"{self.save_txt}/{ID}_bboxes.txt", "w")
        labels_txt = open(fr"{self.save_txt}/{ID}_labels.txt", "w")
        box = torch.Tensor(self.simplified_postprocess_output[0].bboxes_3d).numpy()
        lbl = torch.Tensor(self.simplified_postprocess_output[0].labels_3d).numpy()
        scr = torch.Tensor(self.simplified_postprocess_output[0].scores_3d).numpy()
        for iwrite in range(len(lbl)):
            labels_txt.write(f"{int(lbl[iwrite])}\n")
            scores_txt.write(f"{scr[iwrite]}\n")
            for jwrite in range(len(box[iwrite])):
                bboxes_txt.write(fr"   {box[iwrite][jwrite]}")
            bboxes_txt.write("\n")
        bboxes_txt.close()
        scores_txt.close()
        labels_txt.close()

    def __process(self,ID):
        self.__preprocess()
        self.__inference_onnx()
        self.__postprocess(ID)
        self.__output_creator()
        if self.save_txt != "":
            self.__write_the_result(ID)
        if self.visualization_path != "":
            self.__visualization(ID)

    def itreate_on_folder(self,images_data_folder_path):
        LEN = len(glob(os.path.join(images_data_folder_path,"*.jpg")))
        for image_path in glob(os.path.join(images_data_folder_path,"*.jpg")):
            ID = os.path.basename(image_path).replace(".jpg", "")
            if LEN >= 10:
                self.global_time_counter += 1
            self.image_pth = image_path
            self.__process(ID)

    def image_process(self,image_path):
        ID = os.path.basename(image_path).replace(".jpg", "")
        self.image_pth = image_path
        self.__process(ID)

# Main execution code
if __name__ == '__main__':
    new_size = (1024, 576)
    model_path = r"/home/perception/Muhammad_Shazal/update_demo/up/mmdetection3d/fcos3d-576-1024.onnx"
    name = os.path.basename(model_path).split(".")[1] + "_" + os.path.basename(model_path).split(".")[0]
    visualization_path =  f"/home/perception/Muhammad_Shazal/update_demo/up/object_result/{name}_visualization"
    save_txt = f"/home/perception/Muhammad_Shazal/update_demo/up/result/{name}_txt"
    if not os.path.exists(save_txt):
        os.mkdir(save_txt)
    if not os.path.exists(visualization_path):
        os.mkdir(visualization_path)
    with open('/home/perception/Muhammad_Shazal/update_demo/up/mmdetection3d/camera_intrinsics.json', 'r') as handle:
        intrinsic_matrix = json.load(handle)
    infer = inference_on_images(intrinsic_matrix, model_path, new_size, visualization_path, save_txt)
    infer.itreate_on_folder(r"/home/perception/Muhammad_Shazal/update_demo/up/data/nuscenes/samples/CAM_FRONT")