import copy
import pickle

import numpy as np
import onnxruntime as ort
from pathlib import Path
import os
import json
from preprocess import SimplifiedPreprocess
from postprocess import SimplifiedPostprocess
import eval_metrics
# Copyright (c) OpenMMLab. All rights reserved.
import argparse
from os import path as osp
from datetime import datetime
import cv2
import mmengine
import torch
from mmengine.config import Config, DictAction
from mmengine.registry import init_default_scope
from mmengine.utils import ProgressBar, mkdir_or_exist
import numpy as np
from mmdet3d.datasets import KittiDataset, NuScenesDataset
from mmdet3d.core.visualizer.image_vis import draw_camera_bbox3d_on_img
from mmdet3d.core.bbox import CameraInstance3DBoxes
import mmcv
import torch.nn as nn
from eval_meter import Evaluator
#import amct_onnx as amct
from mmdet3d.apis import init_model

import timeit
ImagesDir = "/home/qiusf/qiusf/mmdetection3d/coco_data/val/"
gt_info_json = "/home/qiusf/qiusf/mmdetection3d/coco_data/coco_val_cornered.json"
label2cat = {int(i): class_name for i, class_name in enumerate(['vehicle', 'bike', 'pedestrian'])}
metric_thrshs = [0.1 for _ in label2cat]


def visualize_2d_bboxes(image, bboxes_2d, scores_3d, labels_3d, classes, thickness=2, font_scale=0.5):
    for bbox, score, label in zip(bboxes_2d, scores_3d, labels_3d):
        bbox = bbox.int().numpy()
        start_point = tuple(bbox[:2])
        end_point = tuple(bbox[2:])
        color = (0, 255, 0)
        cv2.rectangle(image, start_point, end_point, color, thickness)
        label_text = '{}: {:.2f}'.format(classes[label], score)
        cv2.putText(image, label_text, (start_point[0], start_point[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return image


def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def extract_annotations_by_filename(data):
    annotations_by_filename = {}

    # 遍历 data_images，初始化字典
    for image_info in data['images']:
        filename = image_info['filename'].split('.')[0]  # 移除文件扩展名
        if filename not in annotations_by_filename:
            annotations_by_filename[filename] = {
                'gt_bboxes_3d': [],
                'gt_bboxes_2d': [],
                'gt_labels_3d': []
            }

    # 遍历 annotations，填充注释信息
    for annotation in data['annotations']:
        filename = annotation['filename'].split('.')[0]  # 移除文件扩展名
        if filename in annotations_by_filename:
            # 先将 bbox_cam3d 转换为一维张量并收集
            bbox_cam3d = torch.Tensor(annotation['bbox_cam3d'])
            annotations_by_filename[filename]['gt_bboxes_3d'].append(bbox_cam3d)
            annotations_by_filename[filename]['gt_bboxes_2d'].append(annotation['bbox'])
            annotations_by_filename[filename]['gt_labels_3d'].append(annotation['category_id'])
    
    # 将收集到的所有 bbox_cam3d 转换为 CameraInstance3DBoxes
    for filename, annotations in annotations_by_filename.items():
        if annotations['gt_bboxes_3d']:
            bboxes_3d = torch.stack(annotations['gt_bboxes_3d'])
            annotations['gt_bboxes_3d'] = CameraInstance3DBoxes(bboxes_3d, box_dim=7)
    
    return annotations_by_filename

def main():
    file_path = gt_info_json  # 替换为你的JSON文件路径
    data = read_json(file_path)
    
    annotations_by_filename = extract_annotations_by_filename(data)
    return annotations_by_filename

class FCOS3DModel(nn.Module):
    def __init__(self, model):
        super(FCOS3DModel, self).__init__()
        self.backbone = model.backbone
        self.neck = model.neck
        self.bbox_head = model.bbox_head
        self.img_metas = [{"depth_factor": 1.}]
    def forward(self, x):
        x = self.backbone(x)
        x = self.neck(x)
        x = self.bbox_head(x,self.img_metas)
        return x

# 初始化模型
model_config = '/home/qiusf/qiusf/fcos3D_base/configs/fcos3d/fcos3d_r18_new.py'
checkpoint ='/home/qiusf/qiusf/mmdetection3d/mono3d.pth'

# 初始化原始模型
original_model = init_model(config=model_config, checkpoint=checkpoint, device='cuda:0')


gt_calib_infos = main()
new_size = (1024, 576)
ex_time_per_img = 0
ex_time_total = 0
ex_time_ave = 0

model_ex_time_per_img = 0
model_ex_time_total = 0
model_ex_time_ave = 0
i = 0
kk=0
jjj = 0
gt_info = read_json(gt_info_json)
prediction= []
ground_truth = []    
for img in os.listdir(ImagesDir):
    jjj += 1
    if jjj < 70:
        continue
    image_pth = os.path.join(ImagesDir, img)
    ID = img.split('.')[0]
    print(ID,type(ID))
    cam2img = gt_info["images"][kk]["cam_intrinsic"]
    ######################## PREPROCESS #################################

    # start = time.time()
    start = timeit.default_timer()
    


    simplified_process = SimplifiedPreprocess()
    loaded_np_image = simplified_process.load_and_resize_img(image_pth, new_size)
    preprocessed_images = simplified_process.preprocess_images([loaded_np_image])

    if not isinstance(preprocessed_images, torch.Tensor):
        preprocessed_images = torch.tensor(preprocessed_images)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    preprocessed_images = preprocessed_images.to(device)

    torch_model = FCOS3DModel(original_model).cuda()
    torch_model.eval()  

    

    model_start = timeit.default_timer()
    with torch.no_grad():
        model_output = torch_model(preprocessed_images)
    model_end = timeit.default_timer()

    print(f'Time of Model-Only Execution: {model_end-model_start} ms')

    model_ex_time_per_img = model_end-model_start

    model_ex_time_total += model_ex_time_per_img
    # Process model output
    
    cls_scores = [score.detach().cpu().numpy() for score in model_output[0]]
    bbox_preds = [pred.detach().cpu().numpy() for pred in model_output[1]]
    dir_cls_preds = [pred.detach().cpu().numpy() for pred in model_output[2]]
    centernesses = [center.detach().cpu().numpy() for center in model_output[4]]
    bbox_2d_preds = [pred.detach().cpu().numpy() for pred in model_output[5]]

    assert len(cls_scores) == len(bbox_preds) == len(dir_cls_preds) == len(centernesses)

    cam2img = np.array(cam2img)
    input_h = 576
    input_w = 1024
    # raw_h = 1080
    # raw_w = 1920
    raw_h = 900
    raw_w = 1600  # nuscenes——dataset's size
    img_resize_scale_h_ = raw_h/input_h
    img_resize_scale_w_ = raw_w/input_w
    pixel = np.array([1 / cam2img[0, 0], 1 / cam2img[1, 1]])

    pixel_size = np.linalg.norm(pixel)
    depth_factor_ = 1 / (pixel_size * 500)

    img_ids = [0]
    simplified_postprocessor = SimplifiedPostprocess(cam2img=cam2img)
    image = cv2.imread(image_pth)

    simplified_postprocess_output = simplified_postprocessor.predict_by_feat(cls_scores,
                                                                             bbox_preds,
                                                                             dir_cls_preds,
                                                                             centernesses,
                                                                             img_ids,
                                                                             depth_factor_,
                                                                             bbox_2d_preds,
                                                                             img_resize_scale_h_,
                                                                             img_resize_scale_w_,
                                                                             np.array(image))
    end = timeit.default_timer()
    
    ex_time_per_img = end-start
    ex_time_total += ex_time_per_img



    image = cv2.imread(image_pth)

    pred_instances_3d = mmengine.structures.InstanceData()

    pred_instances_3d.bboxes_3d = torch.tensor(simplified_postprocess_output[0].bboxes_3d)
    pred_instances_3d.bboxes_2d = torch.tensor(simplified_postprocess_output[0].bboxes_2d)
    pred_instances_3d.scores_3d = torch.tensor(simplified_postprocess_output[0].scores_3d)
    pred_instances_3d.labels_3d = torch.tensor(simplified_postprocess_output[0].labels_3d)
  

    data_input = dict(img=image,
                      cam2img=cam2img,
                      classes=['vehicle', 'bike', 'pedestrian'],
                      palette=[(255, 158, 0), (255, 99, 71), (255, 140, 0), (255, 127, 80), (233, 150, 70), (220, 20, 60), (255, 61, 99), (0, 0, 230), (47, 79, 79), (112, 128, 144)]
                      )


    print(f'Total Time of Execution: {end-start} ms')
    # simplified_postprocess_output[0].labels_3d,
    p = [{"bboxes_3d":CameraInstance3DBoxes(torch.Tensor(simplified_postprocess_output[0].bboxes_3d),box_dim=7),
          "bboxes_2d": torch.Tensor(simplified_postprocess_output[0].bboxes_2d),
          "labels_3d": torch.Tensor(simplified_postprocess_output[0].labels_3d),
          "scores_3d": torch.Tensor(simplified_postprocess_output[0].scores_3d),
          }]
    print(simplified_postprocess_output[0].labels_3d)
    prediction+=p
    ground_truth+=[gt_calib_infos[ID]]
    if len(ground_truth) != len(prediction):
        print(f"{len(ground_truth)} and {len(prediction)}")
        raise f"{len(ground_truth)} and {len(prediction)}"

    ex_time_per_img = end-start
    ex_time_total += ex_time_per_img
    i += 1
    pred_img_pth = f'/home/qiusf/qiusf/fcos3D_base/infer_result_pt/img{kk}.png'
    pred_img_2d_pth= f'/home/qiusf/qiusf/fcos3D_base/infer_result_pt/img_2d{kk}.png'


    # 使用function进行2D可视化
    visualized_image = visualize_2d_bboxes(image,
                                            pred_instances_3d.bboxes_2d,
                                            pred_instances_3d.scores_3d,
                                            pred_instances_3d.labels_3d,
                                            data_input['classes'])

    # 保存或展示可视化的图像
    cv2.imwrite(pred_img_2d_pth, visualized_image)  # 假设 pred_img_pth 是你希望保存图像的路径变量
    camera_bboxes = CameraInstance3DBoxes(pred_instances_3d.bboxes_3d.numpy())

    # 绘制3D边界框到图像上
    img_with_bboxes = draw_camera_bbox3d_on_img(camera_bboxes, image, cam2img,None)


    mmcv.imwrite(img_with_bboxes, pred_img_pth)
    if kk> 400:
        break
    
    kk += 1
print(i)
indoor_metrics = eval_metrics.indoor_eval(
            gt_annos=ground_truth, dt_annos=prediction,
            metric=metric_thrshs, logger=None,
            label2cat=label2cat, mode='3d'
        )#self.mod = '3d'
evaluator = Evaluator(ground_truth, prediction, label2cat)

# Compute metrics
evaluation_results = evaluator.compute_metrics()

ex_time_ave = ex_time_total / len(os.listdir(ImagesDir))

model_ex_time_ave = model_ex_time_total / len(os.listdir(ImagesDir))

print("ex_time_ave is: " + str(ex_time_ave))

print("model_ex_time_ave is: " + str(model_ex_time_ave))
#taking result into files


# Writing the results to a file
#with open('/work/home/smonesmpeople/mmdetection3d/evaluation_results.txt', 'w') as file:
file_path = '/work/home/smonesmpeople/mmdetection3d/half42-val.txt'
with open(file_path, 'w') as file: 
    file.write("ex_time_ave is: " + str(ex_time_ave) + "\n")
    file.write("model_ex_time_ave is: " + str(model_ex_time_ave) + "\n")
    file.write("Detailed Evaluation Tables:\n")
    for iou_thr, table in indoor_metrics['tables'].items():
        file.write(f"IoU Threshold: {iou_thr:.2f}\n")
        file.write(table + "\n")
    for category, result in evaluation_results.items():
        if category != 'tables':
            file.write(f"{category}:\n")
            for key, value in result.items():
                file.write(f"  {key}: {value}\n")
        else:
            file.write("Evaluation Tables:\n")
            for table_str in evaluation_results['tables']:
                file.write(table_str + "\n")

print("Results have been written to evaluation_results.txt")
