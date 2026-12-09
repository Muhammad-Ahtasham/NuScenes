import copy
import pickle

import numpy as np
import onnxruntime as ort
from pathlib import Path
import os
import json
from preprocess import SimplifiedPreprocess
from postprocess_base import SimplifiedPostprocess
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
from mmdet3d.registry import DATASETS, VISUALIZERS
from mmdet3d.utils import replace_ceph_backend
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import  Det3DDataSample
from eval_meter import Evaluator
#import amct_onnx as amct


# import time
from mmdet3d.structures import CameraInstance3DBoxes
import timeit
ImagesDir = "/work/home/smonesmpeople/dataset/nus-mini/samples/CAM_FRONT/"
#ImagesDir = '/work/share/acuzow79dd/data/nuscenes/samples/CAM_FRONT/'
StoreTxtResultsDir = "/work/home/smonesmpeople/mmdetection3d/Results/outputs_txt_pc_100"
StoreImgResultsDir = "/work/home/smonesmpeople/mmdetection3d/Results/outputs_img_pc_100"
label2cat = {int(i): class_name for i, class_name in enumerate(['vehicle', 'bike', 'pedestrian'])}
metric_thrshs = [0.1 for _ in label2cat]
cam2img_file_path = '/work/home/smonesmpeople/mmdetection3d/camera_intrinsics.json'
# Load the cam2img_matrices dictionary from the JSON file
with open(cam2img_file_path, 'r') as file:
    cam2img_matrices = json.load(file)
class InstanceData:
    def __init__(self):
        self.bboxes_3d = None
        self.scores_3d = None
        self.labels_3d = None
        self.attr_labels = None
def parse_args():
    parser = argparse.ArgumentParser(description='Browse a dataset')
    parser.add_argument('config', default="/work/home/smonesmpeople/mmdetection3d/visualize_onnx_output.py", help='train config file path')
    parser.add_argument(
        '--output-dir',
        default="/work/home/smonesmpeople/mmdetection3d/myresult",
        type=str,
        help='If there is no display interface, you can save it')
    parser.add_argument('--not-show', default=False, action='store_true')
    parser.add_argument(
        '--show-interval',
        type=float,
        default=2,
        help='the interval of show (s)')
    parser.add_argument(
        '--task',
        type=str,
        default="mono_det",
        choices=[
            'mono_det', 'multi-view_det', 'lidar_det', 'lidar_seg',
            'multi-modality_det'
        ],
        help='Determine the visualization method depending on the task.')
    parser.add_argument(
        '--aug',
        action='store_true',
        help='Whether to visualize augmented datasets or original dataset.')
    parser.add_argument(
        '--ceph', action='store_true', help='Use ceph as data storage backend')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    args = parser.parse_args()
    return args


def build_data_cfg(config_path, aug, cfg_options):
    """Build data config for loading visualization data."""

    cfg = Config.fromfile(config_path)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)

    # extract inner dataset of `RepeatDataset` as
    # `cfg.train_dataloader.dataset` so we don't
    # need to worry about it later
    if cfg.train_dataloader.dataset['type'] == 'RepeatDataset':
        cfg.train_dataloader.dataset = cfg.train_dataloader.dataset.dataset
    # use only first dataset for `ConcatDataset`
    if cfg.train_dataloader.dataset['type'] == 'ConcatDataset':
        cfg.train_dataloader.dataset = cfg.train_dataloader.dataset.datasets[0]
    if cfg.train_dataloader.dataset['type'] == 'CBGSDataset':
        cfg.train_dataloader.dataset = cfg.train_dataloader.dataset.dataset

    train_data_cfg = cfg.train_dataloader.dataset

    if aug:
        show_pipeline = cfg.train_pipeline
    else:
        show_pipeline = cfg.test_pipeline
        for i in range(len(cfg.train_pipeline)):
            if cfg.train_pipeline[i]['type'] == 'LoadAnnotations3D':
                show_pipeline.insert(i, cfg.train_pipeline[i])
            # Collect data as well as labels
            if cfg.train_pipeline[i]['type'] == 'Pack3DDetInputs':
                if show_pipeline[-1]['type'] == 'Pack3DDetInputs':
                    show_pipeline[-1] = cfg.train_pipeline[i]
                else:
                    show_pipeline.append(cfg.train_pipeline[i])

    train_data_cfg['pipeline'] = show_pipeline

    return cfg
CAM2IMG=None


def main():
    kkk=0
    instrinsic_matrix_img = {}
    is_fill = False
    camera_name = "CAM_FRONT"
    global CAM2IMG
    cam2img = cam2img_matrices[camera_name]
    answers = {}
    args = parse_args()

    if args.output_dir is not None:
        mkdir_or_exist(args.output_dir)

    cfg = build_data_cfg(args.config, args.aug, args.cfg_options)

    # TODO: We will unify the ceph support approach with other OpenMMLab repos
    if args.ceph:
        cfg = replace_ceph_backend(cfg)

    init_default_scope(cfg.get('default_scope', 'mmdet3d'))

    try:
        dataset = DATASETS.build(
            cfg.train_dataloader.dataset,
            default_args=dict(filter_empty_gt=False))
        datasetval = DATASETS.build(
            cfg.test_dataloader.dataset,
            default_args=dict(filter_empty_gt=False))
    except TypeError:  # seg dataset doesn't have `filter_empty_gt` key
        dataset = DATASETS.build(cfg.train_dataloader.dataset)
    # configure visualization mode
    vis_task = args.task

    visualizer = VISUALIZERS.build(cfg.visualizer)
    visualizer.dataset_meta = dataset.metainfo

    progress_bar = ProgressBar(len(dataset))
    annotations_2d = '/work/home/smonesmpeople/dataset/nus-mini/2dimage_annotations.json'
    # Load 2D annotations
    with open(annotations_2d, 'r') as f:
        annotations_2d = json.load(f)

    # Organize 2D annotations for quick lookup
    annotations_by_filename = {}
    for ann in annotations_2d:
        filename = os.path.basename(ann['filename'])
        if filename not in annotations_by_filename:
            annotations_by_filename[filename] = []
        annotations_by_filename[filename].append(ann)

    X = 0
    for i in range(len(datasetval)):
        # print(X + 1)
        X += 1
        try:
            item = datasetval[i]
        except:
            continue
        # Extract required data
        data_input = item['inputs']
        data_sample = item['data_samples'].numpy()
        img_path = item['data_samples'].img_path.split("\\")[-1]
        if not ("__CAM_FRONT__" in img_path):
            continue
        out_file = osp.join(
            args.output_dir,
            f'{i}.jpg') if args.output_dir is not None else None

        # o3d_save_path is valid when args.not_show is False
        o3d_save_path = osp.join(args.output_dir, f'pc_{i}.png') if (
                args.output_dir is not None
                and vis_task in ['lidar_det', 'lidar_seg', 'multi-modality_det']
                and not args.not_show) else None
        simplified_postprocessor = SimplifiedPostprocess(cam2img=CAM2IMG)
        gt_bbox = torch.tensor(data_sample.eval_ann_info["gt_bboxes_3d"].tensor)
        gt_bbox = torch.tensor(gt_bbox)
        pred_det3d_data_sample = Det3DDataSample()

        pred_instances_3d = mmengine.structures.InstanceData()
        pred_instances_3d.bboxes_3d = gt_bbox
        pred_instances_3d.labels_3d = torch.tensor(data_sample.eval_ann_info["gt_labels_3d"], dtype=torch.int)
        pred_instances_3d.scores_3d = torch.ones(pred_instances_3d.labels_3d.shape[0])
        pred_det3d_data_sample.pred_instances_3d = pred_instances_3d
        filename = os.path.basename(img_path)
        file_id = os.path.splitext(filename)[0]

        answers[file_id] = {}
        answers[file_id]["gt_bboxes_3d"] = data_sample.eval_ann_info["gt_bboxes_3d"]
        answers[file_id]["gt_labels_3d"] = pred_instances_3d.labels_3d
        cv2_image = np.transpose(data_input["img"].numpy(), (1, 2, 0))
        cv2_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        answers[file_id]["img"] = cv2_image

        if str(data_sample.cam2img) not in instrinsic_matrix_img.keys():
            instrinsic_matrix_img[str(data_sample.cam2img)] = []
        instrinsic_matrix_img[str(data_sample.cam2img)].append(img_path)
        CAM2IMG = copy.deepcopy(data_sample.cam2img)
        
        # Include bbox_corners from 2D annotations if available
        answers[file_id]["gt_bboxes_2d"] = []
        if filename in annotations_by_filename:
            for ann in annotations_by_filename[filename]:
                answers[file_id]["gt_bboxes_2d"].append(ann["bbox_corners"])

        data_input = dict(img=cv2_image,
                          cam2img=CAM2IMG,
                          classes=['car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle', 'motorcycle',
                                   'pedestrian', 'traffic_cone', 'barrier'],
                          palette=[(255, 158, 0), (255, 99, 71), (255, 140, 0), (255, 127, 80), (233, 150, 70),
                                   (220, 20, 60), (255, 61, 99), (0, 0, 230), (47, 79, 79), (112, 128, 144)]
                          )

        pred_img_pth = f'/work/home/smonesmpeople/mmdetection3d/gt_result/img{kkk}'
        det3d_local_visualizer = Det3DLocalVisualizer()
        # det3d_local_visualizer.add_datasample('3D Scene',
        #                                         data_input,
        #                                         pred_det3d_data_sample,
        #                                         draw_gt=False,
        #                                         show=False,
        #                                         pred_score_thr=0,
        #                                         out_file=pred_img_pth
        #                                         )
        kkk+=1
    
    # Save intrinsic matrix and img path pairs
    file_path = "/work/home/smonesmpeople/mmdetection3d/intrinsicMatrix_img_path_CAMFRONT.pkl"
    with open(file_path, 'wb') as f:
        pickle.dump(instrinsic_matrix_img, f)

    # print("Dictionary has been written to pickle file successfully.")

    return answers

answer = main()
# Function to save bbox3d, label, and bbox2d to a txt file
def save_to_txt(filename, data):
    with open(filename, 'a') as file:
        for item in data:
            file.write(f"bbox3d: {item['bbox3d']}\n")
            file.write(f"label: {item['label']}\n")
            file.write(f"bbox2d: {item['bbox2d']}\n")
            file.write("\n")


def filter_and_print_data(answers, label_set, bbox3d_indices=[0, 1], bbox2d_indices=[0, 1]):
    filtered_data = []
    
    labels = answers["labels_3d"]
    bboxes3d = answers["bboxes_3d"].tensor
    bboxes2d = answers["bboxes_2d"]
    filtered_item = {
        "bbox3d": bboxes3d,
        "label": labels,
        "bbox2d": bboxes2d
    }
    filtered_data.append(filtered_item)


    return filtered_data

def filter_and_print_gt_data(answers, label_set, bbox3d_indices=[0, 1], bbox2d_indices=[0, 1]):
    filtered_data = []

    labels = answers["gt_labels_3d"]
    bboxes3d = answers["gt_bboxes_3d"]
    bboxes2d = answers["gt_bboxes_2d"]


    filtered_item = {
        "bbox3d": bboxes3d,
        "label": labels,
        "bbox2d": bboxes2d
    }
    filtered_data.append(filtered_item)
    
    # 打印过滤后的数据
    print(f"bbox3d: {filtered_item['bbox3d']}")
    print(f"label: {filtered_item['label']}")
    print(f"bbox2d: {filtered_item['bbox2d']}")
    print("\n")

    return filtered_data
    
    
def convert_ground_truth(pkl_files = [r"/work/home/smonesmpeople/dataset/nus-mini/nuscenes_mini_infos_train.pkl",r"/work/home/smonesmpeople/dataset/nus-mini/nuscenes_mini_infos_val.pkl"]):
    pkl_files = pkl_files
    answers = {}
    two_d_bbox={}
    for index in range(len(pkl_files)):
        with open(pkl_files[index],"rb") as f:
            reader = pickle.load(f)
        for i in range(1,len(reader["data_list"])):
            bboxes_3d= CameraInstance3DBoxes(torch.Tensor([item["bbox_3d"] for item in reader["data_list"][i]["cam_instances"]["CAM_BACK"]]),box_dim=7)#[0]["bbox_3d"]
            bboxes_2d = torch.Tensor([item["bbox"] for item in reader["data_list"][i]["cam_instances"]["CAM_BACK"]]),
            id=reader["data_list"][i]["images"]["CAM_BACK"]["img_path"].replace(".jpg","")
            labels=torch.Tensor([item['bbox_label_3d'] for item in reader["data_list"][i]["cam_instances"]["CAM_BACK"]])#[0]["bbox_label"]
            answers[id]={}
            two_d_bbox[id] = {}
            answers[id]["gt_bboxes_3d"] = bboxes_3d
            answers[id]["gt_labels_3d"] = labels
            if len(bboxes_2d)>1:
                raise "error in length"
            two_d_bbox[id] = bboxes_2d[0]
    return answers,two_d_bbox

#X, two_d_bbox= convert_ground_truth()
prediction= []
ground_truth = []
bbox_2d= []


def create_onnx_output_txtfiles(postprocessOutput, FName):


    bboxes_file = open(StoreTxtResultsDir + FName + '_bboxes.txt', 'w')
    scores_file = open(StoreTxtResultsDir + FName + '_scores.txt', 'w')
    labels_file = open(StoreTxtResultsDir + FName + '_labels.txt', 'w')

    for idx in range(len(postprocessOutput[0].labels_3d)):

        scores_file.write(str(postprocessOutput[0].scores_3d[idx]))
        scores_file.write("\n")

        labels_file.write(str(postprocessOutput[0].labels_3d[idx]))
        labels_file.write("\n")

        for i in range(len(postprocessOutput[0].bboxes_3d[idx])):
            bboxes_file.write(str(postprocessOutput[0].bboxes_3d[idx][i]))
            bboxes_file.write("     ")

        bboxes_file.write("\n")

    
    bboxes_file.close()
    scores_file.close()
    labels_file.close()


#To visualize the simplify version mmdet3d/visualization/vis_utils.py & mmdet3d/visualization/local_visualizer.py
real_data_folder_path = r'./Results/'

new_size = (1024,576) # no padding


# ######################## MODEL #################################

sess_opt = ort.SessionOptions()
sess_opt.intra_op_num_threads = 4
# ordinary_model_path = "/work/home/smonesmpeople/mmdetection3d/model_dynamic.onnx"
# # onnx_model = ort.InferenceSession(ordinary_model_path, amct.AMCT_SO)   # quantized ONNX Model loading using amct_onnx lib
# onnx_model = ort.InferenceSession(ordinary_model_path, sess_opt)         
       # ordinary loading for ONNX

# quantized_model_path= "/home/amirali/Desktop/Projects/MDC/Files/Models/Biniazian/fcos_quan_fake_quant_model.onnx"
# onnx_model = ort.InferenceSession(quantized_model_path, amct.AMCT_SO)   # quantized ONNX Model loading using amct_onnx lib
with open(cam2img_file_path, 'r') as file:
    cam2img_matrices = json.load(file)

####################### GET IMAGE #################################

ex_time_per_img = 0
ex_time_total = 0
ex_time_ave = 0

model_ex_time_per_img = 0
model_ex_time_total = 0
model_ex_time_ave = 0
i = 0
kk=0

for img in os.listdir(ImagesDir):
    image_pth = os.path.join(ImagesDir, img)
    ID = img.split('.')[0]
    
    if not(ID in answer.keys()):
        continue

    ImgPureName = Path(image_pth).stem
    
    # Extract timestamp from image path
    timestamp_str = img.split('__')[2]
    timestamp = int(timestamp_str.split('.')[0]) / 1e6  # Convert from microseconds to seconds


    image_date = datetime.utcfromtimestamp(timestamp)
    
    # Determine the camera name and whether the image is from August
    camera_name = os.path.basename(os.path.dirname(image_pth))
    is_august = image_date.month == 8
    
    if is_august:
        camera_name += "_August"
    
    # Get the appropriate camera intrinsic matrix
    cam2img = cam2img_matrices.get(camera_name, None)
    if cam2img is None:
        print(f"No intrinsic found for {camera_name}")
        break
    
    ######################## PREPROCESS #################################

    # start = time.time()
    start = timeit.default_timer()
    
    # Your additional preprocessing steps here...
    
    # Example: Print the selected intrinsic matrix
    print(f"Using intrinsic for {camera_name}: {cam2img}")

    simplified_process = SimplifiedPreprocess()
    loaded_np_image = simplified_process.load_and_resize_img(image_pth, new_size)
    preprocessed_images = simplified_process.preprocess_images([loaded_np_image])

    
    model_pth = "/work/home/smonesmpeople/onnx/fcos3d-576-1024.onnx"
    onnx_model = ort.InferenceSession(model_pth)

    input_data = {"img": preprocessed_images}
    

    model_start = timeit.default_timer()
    model_output = onnx_model.run(None, input_data)
    model_end = timeit.default_timer()
    
    
    print(f'Time of Model-Only Execution: {model_end-model_start} ms')

    model_ex_time_per_img = model_end-model_start

    model_ex_time_total += model_ex_time_per_img

    # Process model output
    cls_scores = [model_output[i] for i in range(0, 25, 5)]
    bbox_preds = [model_output[i] for i in range(1, 25, 5)]
    dir_cls_preds = [model_output[i] for i in range(2, 25, 5)]
    centernesses = [model_output[i] for i in range(3, 25, 5)]
    bbox_2d_preds = [model_output[i] for i in range(4, 25, 5)]

    assert len(cls_scores) == len(bbox_preds) == len(dir_cls_preds) == len(centernesses)

    cam2img = np.array(cam2img)
    input_h = new_size[1]
    input_w = new_size[0]
    # raw_h = 1080
    # raw_w = 1920
    raw_h = 900
    raw_w = 1600  # nuscenes—dataset's size
    img_resize_scale_h_ = raw_h/input_h
    img_resize_scale_w_ = raw_w/input_w
    pixel = np.array([img_resize_scale_h_ / cam2img[0, 0], img_resize_scale_w_ / cam2img[1, 1]])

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
                                                                             np.array(image),
                                                                             new_size)
    end = timeit.default_timer()
    
    ex_time_per_img = end-start
    ex_time_total += ex_time_per_img


    det3d_local_visualizer = Det3DLocalVisualizer()
    image = cv2.imread(image_pth)

    pred_instances_3d = mmengine.structures.InstanceData()

    pred_instances_3d.bboxes_3d = torch.tensor(simplified_postprocess_output[0].bboxes_3d)
    pred_instances_3d.bboxes_2d = torch.tensor(simplified_postprocess_output[0].bboxes_2d)
    pred_instances_3d.scores_3d = torch.tensor(simplified_postprocess_output[0].scores_3d)
    pred_instances_3d.labels_3d = torch.tensor(simplified_postprocess_output[0].labels_3d)
    pred_det3d_data_sample = Det3DDataSample()
    pred_det3d_data_sample.pred_instances_3d = pred_instances_3d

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

    prediction+=p
    ground_truth+=[answer[ID]]
    if len(ground_truth) != len(prediction):
        print(f"{len(ground_truth)} and {len(prediction)}")
        raise f"{len(ground_truth)} and {len(prediction)}"

    if kk >56:
        break    

    ex_time_per_img = end-start
    ex_time_total += ex_time_per_img
    pred_img_3d_pth = f'/work/home/smonesmpeople/mmdetection3d/infer_result1/img{kk}'
    det3d_local_visualizer.add_datasample('3D Scene',
                                        data_input,
                                        pred_det3d_data_sample,
                                        draw_gt=False,
                                        show=False,
                                        pred_score_thr=0,
                                        out_file=pred_img_3d_pth
                                        )
    i += 1                                     
    kk += 1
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
