README.md
## Overview

This project performs inference on a set of images using a 3D object detection model in ONNX format. It includes preprocessing, inference, and postprocessing steps, and provides options to save the results as text files and visualize the detected objects.
For running the code you have run **demo.py**

## Venv and other things
*   First Extract the Config_files. 
*   Download the mini-nuscenes dataset from https://www.nuscenes.org/nuscenes#data-collection and place it into data folder which is in Config_files.zip.
*   Training
For training (python tools/train.py configs/fcos3d/fcos3d_r18_new.py).
*   Convert Onnx
*   For converting to onnx (python tools/convert_fcos3d_to_onnx.py configs/fcos3d/fcos3d_r18_new.py /home/qiusf/qiusf/mmdetection3d/mono3d.pth onnx/ --prefix test
（set is_deploy = true(is_deploy is in the config inside Config_files.zip)）
*   Test Onnx
For testing onnx (python infer.py)
*   Visuilize Onnx
for the visuilization results from mini nuscenes dataset (python demo_base.py)
*   The virtual environment (venv) should be like that,
    * export http_proxy=http://<user>:<password>@<proxy-host>:<port>/
    * export https_proxy=http://<user>:<password>@<proxy-host>:<port>/
    * conda create --name fcos3d python=3.7 -y
    * conda activate fcos3d
    * conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 cudatoolkit=11.3 -c pytorch -c conda-forge
    * pip install openmim
    * mim install mmcv-full==1.4.8
    * below for mmdet
    -git clone GitHub - open-mmlab/mmdetection: OpenMMLab Detection Toolbox and Benchmark
    -cd mmdetection
    -git checkout v2.24.0  # switch to v2.24.0 branch
    -pip install -r requirements/build.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    -pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple # or "python setup.py develop"
    * below for mmdsegmentation
    -git clone GitHub - open-mmlab/mmsegmentation: OpenMMLab Semantic Segmentation Toolbox and Benchmark.
    -cd mmsegmentation
    -git checkout v0.24.0  # switch to v0.20.0 branch
    -pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple # or "python setup.py develop"
    * below for mmdet3d
    -module load nvidia/cuda/11.3
    -git clone GitHub - open-mmlab/mmdetection3d: OpenMMLab's next-generation platform for general 3D object detect
    -cd mmdetection3d
    -git checkout v1.0.0rc1
    -pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple # or "python setup.py develop"
    -pip install mmengine -i https://pypi.tuna.tsinghua.edu.cn/simple
    -pip install yapf==0.40.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
*   For the demo_base.py you got to change the paths. 
*   3d_to_2d.py will change 3d images obtained from running demo.py into 2d pixel coordinates without mmdet3d
*   script.py will than map those pixel coordintes onto the CAM_FRONT images from mini_nuscenes dataset. 
## Prerequisites

Ensure you have the following packages installed:

  * numpy
  * onnxruntime
  * opencv-python
  * mmengine
  * torch
  * glob
  * cv2
  * warnings

You can install these packages using pip:

**bash**

```pip install numpy onnxruntime opencv-python mmengine torch```

## Files

 * __preprocess.py__: Contains the SimplifiedPreprocess class for preprocessing the images.
 * __postprocess_base.py__: Contains the SimplifiedPostprocess class for postprocessing the model output.
 * __inference.py__: Main script for performing inference on images.
 * __3D-to-2d.py__: Converts 3D bounding boxes (FCOS3D result) to 2D projections, stores the 2D pixel coordinates in separate files.
 * __script.py__: Maps those 2d results onto the CAM_FRONT from mini nuscenes dataset. 

![2d boxes](test2.jpg "2d boxes")

* __3D-to-2d-new.py-__: Converts and maps 3d bounding boxes to 2D projections and saves them only (2D rectangular boxes)
![2d boxes](test1.jpg "2d boxes")
    
How to Run

 *Prepare the Model and Intrinsic Matrices:*
     Place your ONNX model file (e.g., fcos3d.onnx) in the onnx directory.
     Ensure the intrinsic matrices for your images are available in the intrinsci_matrix directory as a pickle file named intrinsic_all.pickle.

 *Prepare the Images:*
     Place the images you want to run inference on in a directory (e.g., E:\datasets\nuscenes\samples\CAM_FRONT).

 *Run the Inference Script:*

 Run the script using the following command:

 ```bash

 python inference.py
```
 This will:
     Load the model and intrinsic matrices.
     Perform inference on the images in the specified folder.
     Save the results (bounding boxes, scores, and labels) as text files.
     Generate visualizations of the detected objects and save them as images.

## Code Explanation

The script performs the following steps:

**Initialization:**
    Loads the intrinsic matrices from intrinsic_all.pickle.
    Initializes the inference_on_images class with the intrinsic matrices, model path, new image size, visualization path, and text result path.

**Preprocessing:**
    Resizes and preprocesses the input images.

**Inference:**
    Runs the ONNX model on the preprocessed images.

**Postprocessing:**
    Postprocesses the model outputs to obtain 3D bounding boxes, scores, and labels.
    Optionally saves the results to text files and visualizes the detections.

**Visualization:**
    Visualizes the detected objects and saves the images to the specified directory.

## Detailed Steps
**1. Load the Model and Intrinsic Matrices**

python
```python
model_path = r"onnx/fcos3d.onnx"
with open('intrinsci_matrix/intrinsic_all.pickle', 'rb') as handle:
    intrinsic_matrix = pickle.load(handle)
```


**2. Initialize the Inference Class**

```python

new_size = (1600, 900)
visualization_path =  f"object_orineted_result/{name}_visualization"
save_txt= f"object_orineted_result/{name}_txt"
if not os.path.exists(save_txt):
    os.mkdir(save_txt)
    os.mkdir(visualization_path)
infer = inference_on_images(intrinsic_matrix, model_path, new_size, visualization_path, save_txt)
```

**3. Run Inference on Images**

```python

infer.itreate_on_folder(r"E:\datasets\nuscenes\samples\CAM_FRONT")
```
This iterates over all images in the specified folder, performs preprocessing, inference, and postprocessing, and saves the results.
**4. View Results**

The results will be saved in the object_orineted_result directory, including:

    Text files containing the bounding boxes, scores, and labels.
    Visualized images showing the detected objects.
