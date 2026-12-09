import copy

import numpy as np
import torch

from typing import List, Sequence, Tuple

from torch import Tensor
from torch import nn as nn
#this is a built-in function using c++ so coud not be simplified 
from mmcv.ops import nms_rotated
import time
import pickle
import numpy as np
import copy

import matplotlib.pyplot as plt
import matplotlib.patches as patches


class InstanceData:
        def __init__(self):
            self.bboxes_3d = None
            self.bboxes_2d = None
            self.scores_3d = None
            self.labels_3d = None
            self.attr_labels = None
            

class SimplifiedPostprocess:

    strides: Sequence[int] = [8, 16, 32, 64, 128] #Downsample factor of the feature map.

    use_direction_classifier = True
    pred_attrs = True
    cls_out_channels=3
    num_attrs=12
    group_reg_dims=[2, 1, 3, 1]  # offset, depth, size, rot, velo
    bbox_code_size=7
    nms_pre = 1000
    top_k=1000

    dir_offset=0.7854# pi/4
    cfg_max_per_img=200
    cfg_score_thr=0.4
    cfg_nms_thr=0.005  #（类内nms，分3类）
    #cfg_nms_thr=0.005  #0.06
    #cfg_nms_bike_ped = 0.1   #进行类间nms，设置0.5
    cfg_use_rotate_nms=True
    scale_factor=(1.0, 1.0) # test config mmdet.Resize
    scale_offset = [1.5785467624664307, 1.6424232721328735, 1.7402434349060059, 1.6895838975906372, 1.5999674797058105]
    scale_depth=[1.4590879678726196, 1.1583361625671387, 0.9092394709587097, 0.7061211466789246, 0.5473408699035645]
    scale_size=[0.8854725360870361, 0.8880600333213806, 0.8911795616149902, 0.8929466605186462, 0.8936278820037842]
    scale_bbox2ds = [1.8411844968795776, 1.8724045753479004, 1.869441270828247, 1.8394585847854614, 1.7896069288253784]
    def __init__(
        self,
        cam2img =  np.array([[809.221, 0.0, 829.2196],
                            [0.0, 809.221, 481.7784],
                            [0.0, 0.0, 1.0]], dtype=np.float32),
       
    ):
        self.cam2img = cam2img

    
    
    def predict_by_feat(self,
                        cls_scores: List[np.ndarray],
                        bbox_preds: List[np.ndarray],
                        dir_cls_preds: List[np.ndarray],
                        # attr_preds: List[np.ndarray],
                        centernesses: List[np.ndarray],
                        img_ids: List,
                        depth_factor_: int,
                        bbox_2d_preds,
                        img_resize_scale_h_,
                        img_resize_scale_w_,
                        image,
                        new_size
                        ) -> List:
        """Transform network output for a batch into bbox predictions.

        Args:
            cls_scores (list[np.ndarray]): Box scores for each scale level
                Has shape (N, num_points * num_classes, H, W)
            bbox_preds (list[np.ndarray]): Box energies / deltas for each scale
                level with shape (N, num_points * 4, H, W)
            dir_cls_preds (list[np.ndarray]): Box scores for direction class
                predictions on each scale level, each is a 4D-tensor,
                the channel number is num_points * 2. (bin = 2)
            attr_preds (list[np.ndarray]): Attribute scores for each scale level
                Has shape (N, num_points * num_attrs, H, W)
            centernesses (list[np.ndarray]): Centerness for each scale level with
                shape (N, num_points * 1, H, W)

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

                - scores_3d (np.ndarray): Classification scores, has a shape
                  (num_instance, )
                - labels_3d (np.ndarray): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes_3d (np.ndarray): Contains a np.ndarray with shape
                  (num_instances, C), where C >= 7.
        """
        if new_size[0] == 1600: 
            featmap_sizes = [(113, 200), (57, 100), (29, 50), (15, 25), (8, 13)]  # 1600*900
        elif new_size[0] == 1024:
            featmap_sizes =[(72, 128), (36, 64), (18, 32), (9, 16), (5, 8)]   # input是1024*576
        elif new_size[0] == 512:
            featmap_sizes = [(36, 64), (18, 32), (9, 16), (5, 8), (3, 4)]   # 512 *288
        mlvl_points = self.get_points_np( featmap_sizes, bbox_preds[0].dtype) 
    
        results = []
        result = self._predict_by_feat_single(
                            cls_score_list=cls_scores,
                            bbox_pred_list=bbox_preds,
                            dir_cls_pred_list=dir_cls_preds,
                            centerness_pred_list=centernesses,
                            bbox_2d_list=bbox_2d_preds,
                            mlvl_points=mlvl_points,  
                            depth_factor_=depth_factor_,
                            img_resize_scale_h_=img_resize_scale_h_,
                            img_resize_scale_w_=img_resize_scale_w_,
                            image = image
                        )
        results.append(result)  
        return results
    

    def _predict_by_feat_single(self,
                            cls_score_list,
                            bbox_pred_list,
                            dir_cls_pred_list,
                            centerness_pred_list,
                            bbox_2d_list,
                            mlvl_points,
                            depth_factor_,
                            img_resize_scale_h_,
                            img_resize_scale_w_,
                            image
                                ):
        view = self.cam2img

        assert len(cls_score_list) == len(bbox_pred_list) == len(mlvl_points)
        mlvl_center_2d = []
        mlvl_pred_2d = []
        mlvl_bboxes = []
        mlvl_scores = []
        mlvl_dir_scores = []
        mlvl_centerness = []

        for cls_score, bbox_pred,bbox_2d_pred, dir_cls_pred, centerness, points, oneoffset, onedepth, onesize, stride , scale_bbox2d in zip(cls_score_list, bbox_pred_list,bbox_2d_list,
                                                                                    dir_cls_pred_list, # attr_pred_list,
                                                                                    centerness_pred_list,
                                                                                    mlvl_points,
                                                                                    SimplifiedPostprocess.scale_offset,
                                                                                    SimplifiedPostprocess.scale_depth,
                                                                                    SimplifiedPostprocess.scale_size,
                                                                                    SimplifiedPostprocess.strides,
                                                                                    SimplifiedPostprocess.scale_bbox2ds):

            cls_score = 1 / (1 + np.exp(-cls_score)) #Why did you comment it?
            dir_cls_score = np.argmax(dir_cls_pred, axis=-1)

            centerness = centerness.reshape(-1)

            bbox_pred = bbox_pred[:, :SimplifiedPostprocess.bbox_code_size]
            # multiply the class score and centerness as the confidence for each prediction
            X_center = copy.deepcopy(1 / (1 + np.exp(-centerness)))
            max_scores = (cls_score * X_center[:, None]).max(axis=1)

            if SimplifiedPostprocess.top_k > 0 and cls_score.shape[0] > SimplifiedPostprocess.top_k:

                topk_inds = np.argsort(-max_scores)[:SimplifiedPostprocess.top_k]

                points = points[topk_inds, :]
                bbox_pred = bbox_pred[topk_inds, :]
                bbox_2d_pred = bbox_2d_pred[topk_inds, :]
                cls_score = cls_score[topk_inds, :]
                dir_cls_pred = dir_cls_pred[topk_inds, :]
                centerness = centerness[topk_inds]
                dir_cls_score = dir_cls_score[topk_inds]
       
            # change the offset to actual center predictions
            bbox_pred[:, :2] = points - bbox_pred[:, :2]*oneoffset*stride
            bbox_pred[:, 0] *= img_resize_scale_w_
            bbox_pred[:, 1] *= img_resize_scale_h_ 
            # return boxes in original image space
            bbox_pred[:, :2] /= np.array(SimplifiedPostprocess.scale_factor)   # scale_offeset
            pred_center_2d = bbox_pred[:, :3].copy()
            bbox_pred[:, 3:6] *= (onesize)
            bbox_pred[:, 3:6] = np.exp(bbox_pred[:, 3:6])


            bbox_pred[:, :3] = self.points_img2cam_np(bbox_pred[:, :3],onedepth, depth_factor_ ,view)

            # Plot projected 2D bounding boxes on the image
            Pred_2d = bbox_2d_pred[:, :4].copy()
            # Offsets into the array `bbox_2d_pred` that holds [left, top, right, bottom] predictions
            Pred_2d[..., 0] *= scale_bbox2d
            Pred_2d[..., 1] *= scale_bbox2d
            Pred_2d[..., 2] *= scale_bbox2d
            Pred_2d[..., 3] *= scale_bbox2d

            # Adjust bounding box positions with exponential transformations based on points
           # Adjust the values:
            Pred_2d[..., 0] = points[:,0] - np.maximum(Pred_2d[..., 0], 0.0) * stride
            Pred_2d[..., 1] = points[:,1] - np.maximum(Pred_2d[..., 1], 0.0) * stride
            Pred_2d[..., 2] = points[:,0] + np.maximum(Pred_2d[..., 2], 0.0) * stride
            Pred_2d[..., 3] = points[:,1] + np.maximum(Pred_2d[..., 3], 0.0) * stride

            # Apply resizing scales
            Pred_2d[..., 0] *= img_resize_scale_w_
            Pred_2d[..., 2] *= img_resize_scale_w_
            Pred_2d[..., 1] *= img_resize_scale_h_
            Pred_2d[..., 3] *= img_resize_scale_h_
            mlvl_center_2d.append(pred_center_2d)
            mlvl_pred_2d.append(Pred_2d)
            mlvl_bboxes.append(bbox_pred)
            mlvl_scores.append(cls_score)
            mlvl_dir_scores.append(dir_cls_score)
            mlvl_centerness.append(centerness)
        mlvl_centers_2d = np.concatenate(mlvl_center_2d)
        mlvl_preds_2d = np.concatenate(mlvl_pred_2d)
        mlvl_bboxes = np.concatenate(mlvl_bboxes)
        mlvl_bboxes_copy = np.copy(mlvl_bboxes)

        mlvl_dir_scores = np.concatenate(mlvl_dir_scores)

        cam2img = np.zeros((4, 4))
        cam2img[:view.shape[0], :view.shape[1]] = view

        mlvl_bboxes = self.decode_yaw_np(mlvl_bboxes, mlvl_preds_2d, mlvl_dir_scores,
                                        SimplifiedPostprocess.dir_offset, cam2img)

        camera_instance_3dbox_bev = self.camera_instance_3dbox_bev_np(mlvl_bboxes,
                                               box_dim=SimplifiedPostprocess.bbox_code_size,
                                               origin=(0.5, 0.5, 0.5))

        
        mlvl_bboxes_for_nms = self.xywhr2xyxyr_np(camera_instance_3dbox_bev)

        mlvl_scores = np.concatenate(mlvl_scores)
        padding = np.zeros((mlvl_scores.shape[0], 1))
        mlvl_scores = np.concatenate((mlvl_scores, padding), axis=1)
        mlvl_centerness = np.concatenate(mlvl_centerness)
        mlvl_nms_scores = mlvl_scores * mlvl_centerness[:, None]
        

        results = self.box3d_multiclass_nms_np(mlvl_bboxes,
                                               mlvl_bboxes_for_nms,
                                               mlvl_nms_scores,
                                               SimplifiedPostprocess.cfg_score_thr,
                                               SimplifiedPostprocess.cfg_max_per_img,
                                               mlvl_dir_scores,
                                               mlvl_bboxes2d=mlvl_preds_2d
                                               )
        bboxes, scores, labels, dir_scores, bboxes_2d = results
        bboxes = self.camera_instance_3dbox_np(
            bboxes, box_dim=self.bbox_code_size, origin=(0.5, 0.5, 0.5))

        results = InstanceData()
        results.bboxes_3d = bboxes.tolist()
        results.bboxes_2d = bboxes_2d.tolist()
        results.scores_3d = scores.tolist()
        results.labels_3d = labels.tolist()

        return results

    def draw(self,corners_2d,image):
        x_coords, y_coords, z_coords = zip(*corners_2d)

        # Plotting
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x_coords, y_coords, z_coords)

        # Plotting the edges
        for i in range(4):
            ax.plot([x_coords[i], x_coords[i + 4]], [y_coords[i], y_coords[i + 4]], [z_coords[i], z_coords[i + 4]],
                    'k-')

        for i in range(4):
            ax.plot([x_coords[i], x_coords[(i + 1) % 4]], [y_coords[i], y_coords[(i + 1) % 4]],
                    [z_coords[i], z_coords[(i + 1) % 4]], 'k-')

        for i in range(4):
            ax.plot([x_coords[i + 4], x_coords[(i + 1) % 4 + 4]], [y_coords[i + 4], y_coords[(i + 1) % 4 + 4]],
                    [z_coords[i + 4], z_coords[(i + 1) % 4 + 4]], 'k-')

        # Set labels and title
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Cube')

        plt.show()
        
        

    def camera_instance_3dbox_np(self,
                                        np_array: np.ndarray,
                                        box_dim: int = 7,
                                        origin: Tuple[float, float, float] = (0.5, 1.0, 0.5)):

            np_array = np_array.astype(np.float32)
            if np_array.size == 0:
                np_array = np_array.reshape((-1, box_dim))

            if np_array.shape[-1] == 6:
                fake_rot = np.zeros((np_array.shape[0], 1))
                np_array = np.concatenate((np_array, fake_rot), axis=-1)
            else:
                np_array = np_array.copy()

            if origin != (0.5, 1.0, 0.5):
                dst = np.array((0.5, 1.0, 0.5))
                src = np.array(origin)
                np_array[:, :3] += np_array[:, 3:6] * (dst - src)

           
            return np_array
        
    def camera_instance_3dbox_bev_np(self,
                                    np_array: np.ndarray,
                                    box_dim: int = 7,
                                    origin: Tuple[float, float, float] = (0.5, 1.0, 0.5)):
        
        """3D boxes of instances in CAM coordinates.

        Coordinates in Camera:

        .. code-block:: none

                    z front (yaw=-0.5*pi)
                /
                /
                0 ------> x right (yaw=0)
                |
                |
                v
            down y

        The relative coordinate of bottom center in a CAM box is (0.5, 1.0, 0.5),
        and the yaw is around the y axis, thus the rotation axis=1. The yaw is 0 at
        the positive direction of x axis, and decreases from the positive direction
        of x to the positive direction of z.

        Args:
            tensor (Tensor or np.ndarray or Sequence[Sequence[float]]): The boxes
                data with shape (N, box_dim).
            box_dim (int): Number of the dimension of a box. Each row is
                (x, y, z, x_size, y_size, z_size, yaw). Defaults to 7.
            with_yaw (bool): Whether the box is with yaw rotation. If False, the
                value of yaw will be set to 0 as minmax boxes. Defaults to True.
            origin (Tuple[float]): Relative position of the box origin.
                Defaults to (0.5, 1.0, 0.5). This will guide the box be converted
                to (0.5, 1.0, 0.5) mode.

        Attributes:
            tensor (Tensor): Float matrix with shape (N, box_dim).
            box_dim (int): Integer indicating the dimension of a box. Each row is
                (x, y, z, x_size, y_size, z_size, yaw, ...).
            with_yaw (bool): If True, the value of yaw will be set to 0 as minmax
                boxes.
        """

        np_array = np_array.astype(np.float32)
        if np_array.size == 0:
            np_array = np_array.reshape((-1, box_dim))

        if np_array.shape[-1] == 6:
            fake_rot = np.zeros((np_array.shape[0], 1))
            np_array = np.concatenate((np_array, fake_rot), axis=-1)
        else:
            np_array = np_array.copy()

        if origin != (0.5, 1.0, 0.5):
            dst = np.array((0.5, 1.0, 0.5))
            src = np.array(origin)
            np_array[:, :3] += np_array[:, 3:6] * (dst - src)

        bev = np_array[:, [0, 2, 3, 5, 6]].copy()

        bev[:, -1] = -bev[:, -1]
        return bev
    
    def camera_instance_3dbox_np(self,
                                    np_array: np.ndarray,
                                    box_dim: int = 7,
                                    origin: Tuple[float, float, float] = (0.5, 1.0, 0.5)):

        np_array = np_array.astype(np.float32)
        if np_array.size == 0:
            np_array = np_array.reshape((-1, box_dim))

        if np_array.shape[-1] == 6:
            fake_rot = np.zeros((np_array.shape[0], 1))
            np_array = np.concatenate((np_array, fake_rot), axis=-1)
        else:
            np_array = np_array.copy()

        if origin != (0.5, 1.0, 0.5):
            dst = np.array((0.5, 1.0, 0.5))
            src = np.array(origin)
            np_array[:, :3] += np_array[:, 3:6] * (dst - src)

        return np_array

 

    def box3d_multiclass_nms_np(self,
                                mlvl_bboxes,
                                mlvl_bboxes_for_nms,
                                mlvl_scores,
                                score_thr,
                                max_num,
                                mlvl_dir_scores=None,
                                mlvl_attr_scores=None,
                                mlvl_bboxes2d=None):
        num_classes = mlvl_scores.shape[1] - 1
        bboxes = []
        scores = []
        labels = []
        dir_scores = []
        attr_scores = []
        bboxes2d = []

        for i in range(0, num_classes):
            cls_inds = mlvl_scores[:, i] > score_thr
            if not cls_inds.any():
                continue

            _scores = mlvl_scores[cls_inds, i]

            _bboxes_for_nms = mlvl_bboxes_for_nms[cls_inds, :]

            selected = self.nms_bev_np(_bboxes_for_nms, _scores, SimplifiedPostprocess.cfg_nms_thr)

            _mlvl_bboxes = mlvl_bboxes[cls_inds, :]
            bboxes.append(_mlvl_bboxes[selected])
            scores.append(_scores[selected])
            print(selected)

            cls_label = np.full((len(selected),), i, dtype=np.int64)
            labels.append(cls_label)

            if mlvl_dir_scores is not None:
                _mlvl_dir_scores = mlvl_dir_scores[cls_inds]
                dir_scores.append(_mlvl_dir_scores[selected]) 
            if mlvl_attr_scores is not None:
                _mlvl_attr_scores = mlvl_attr_scores[cls_inds]
                attr_scores.append(_mlvl_attr_scores[selected])
            if mlvl_bboxes2d is not None:
                _mlvl_bboxes2d = mlvl_bboxes2d[cls_inds]
                bboxes2d.append(_mlvl_bboxes2d[selected])  

        if bboxes:
            bboxes = np.concatenate(bboxes, axis=0)
            scores = np.concatenate(scores, axis=0)
            labels = np.concatenate(labels, axis=0)
            if mlvl_dir_scores is not None:
                dir_scores = np.concatenate(dir_scores, axis=0)
            if mlvl_attr_scores is not None:
                attr_scores = np.concatenate(attr_scores, axis=0)
            if mlvl_bboxes2d is not None:
                bboxes2d = np.concatenate(bboxes2d, axis=0)
            if bboxes.shape[0] > max_num:
                inds = np.argsort(scores)[::-1][:max_num]
                bboxes = bboxes[inds, :]
                labels = labels[inds]
                scores = scores[inds]
                if mlvl_dir_scores is not None:
                    dir_scores = dir_scores[inds]
                if mlvl_attr_scores is not None:
                    attr_scores = attr_scores[inds]
                if mlvl_bboxes2d is not None:
                    bboxes2d = bboxes2d[inds]
        else:
            bboxes = np.zeros((0, mlvl_bboxes.shape[-1]))
            scores = np.zeros((0,))
            labels = np.zeros((0,), dtype=np.int64)
            if mlvl_dir_scores is not None:
                dir_scores = np.zeros((0,))
            if mlvl_attr_scores is not None:
                attr_scores = np.zeros((0,))
            if mlvl_bboxes2d is not None:
                bboxes2d = np.zeros((0, 4))

        results = (bboxes, scores, labels)

        if mlvl_dir_scores is not None:
            results = results + (dir_scores,)
        if mlvl_attr_scores is not None:
            results = results + (attr_scores,)
        if mlvl_bboxes2d is not None:
            results = results + (bboxes2d,)

        return results

    
    def nms_bev_np(self, boxes, scores, thresh,
                pre_max_size=None, post_max_size=None):
        """NMS function GPU implementation (for BEV boxes). The overlap of two
        boxes for IoU calculation is defined as the exact overlapping area of the
        two boxes. In this function, one can also set ``pre_max_size`` and
        ``post_max_size``.

        Args:
            boxes (np.ndarray): Input boxes with the shape of [N, 5]
                ([x1, y1, x2, y2, ry]).
            scores (np.ndarray): Scores of boxes with the shape of [N].
            thresh (float): Overlap threshold of NMS.
            pre_max_size (int, optional): Max size of boxes before NMS.
                Defaults to None.
            post_max_size (int, optional): Max size of boxes after NMS.
                Defaults to None.

        Returns:
            np.ndarray: Indexes after NMS.
        """
        assert boxes.shape[1] == 5, 'Input boxes shape should be [N, 5]'
        order = np.argsort(-scores)
        if pre_max_size is not None:
            order = order[:pre_max_size]
        boxes = boxes[order]
        scores = scores[order]
        

        # xyxyr -> back to xywhr
        # note: better skip this step before nms_bev call in the future
        boxes = np.stack(
            ((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
            boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1], boxes[:, 4]),
            axis=-1)
    
        scores = scores.astype(np.float32)


        keep = nms_rotated(torch.from_numpy(boxes), torch.from_numpy(scores), thresh)[1]
     
        keep = order[keep]
        if post_max_size is not None:
            keep = keep[:post_max_size]
            
        # if not isinstance(keep, np.ndarray) and keep == 0:
        if not isinstance(keep, np.ndarray):

            return np.array([0])
  
        return keep
  
       
   
    def xywhr2xyxyr_np(self, boxes_xywhr):
        """Convert a rotated boxes in XYWHR format to XYXYR format.

        Args:
            boxes_xywhr (np.ndarray): Rotated boxes in XYWHR format.

        Returns:
            np.ndarray: Converted boxes in XYXYR format.
        """
        boxes = np.zeros_like(boxes_xywhr)
        half_w = boxes_xywhr[..., 2] / 2
        half_h = boxes_xywhr[..., 3] / 2

        boxes[..., 0] = boxes_xywhr[..., 0] - half_w
        boxes[..., 1] = boxes_xywhr[..., 1] - half_h
        boxes[..., 2] = boxes_xywhr[..., 0] + half_w
        boxes[..., 3] = boxes_xywhr[..., 1] + half_h
        boxes[..., 4] = boxes_xywhr[..., 4]
        return boxes
    
    def points_img2cam_np(self, points,onedepth, depth_factor_,cam2img):
        """Project points in image coordinates to camera coordinates.

        Args:
            points (np.ndarray): 2.5D points in 2D images with shape
                [N, 3], 3 corresponds with x, y in the image and depth.
            cam2img (np.ndarray): Camera intrinsic matrix. The shape can
                be [3, 3], [3, 4] or [4, 4].

        Returns:
            np.ndarray: Points in 3D space with shape [N, 3], 3
            corresponds with x, y, z in 3D space.
        """

        assert cam2img.shape[0] <= 4
        assert cam2img.shape[1] <= 4
        assert points.shape[1] == 3

        xys = points[:, :2]
        new_points = points.copy()
        new_points[:, 2] *= (onedepth)
        new_points[:, 2] = np.exp(new_points[:, 2])
        new_points[:, 2] *= depth_factor_

        depths = new_points[:, 2].reshape(-1, 1)
        unnormed_xys = np.concatenate((xys * depths, depths), axis=1)

        dtype = xys.dtype

        pad_cam2img = np.eye(4, dtype=dtype)
        pad_cam2img[:cam2img.shape[0], :cam2img.shape[1]] = cam2img
        inv_pad_cam2img = np.linalg.inv(pad_cam2img).transpose().astype(dtype)

        # Do operation in homogeneous coordinates.
        num_points = unnormed_xys.shape[0]
        homo_xys = np.concatenate((unnormed_xys, np.ones((num_points, 1), dtype=dtype)), axis=1)
        points3D = np.dot(homo_xys, inv_pad_cam2img)[:, :3]

        return points3D


    def decode_yaw_np(self, bbox, centers2d, dir_cls, dir_offset, cam2img):
        """Decode yaw angle and change it from local to global.

        Args:
            bbox (np.ndarray): Bounding box predictions in shape [N, C] with yaws to be decoded.
            centers2d (np.ndarray): Projected 3D-center on the image planes corresponding to the box predictions.
            dir_cls (np.ndarray): Predicted direction classes.
            dir_offset (float): Direction offset before dividing all the directions into several classes.
            cam2img (np.ndarray): Camera intrinsic matrix in shape [4, 4].

        Returns:
            np.ndarray: Bounding boxes with decoded yaws.
        """
        if bbox.shape[0] > 0:
            dir_rot =  self.limit_period_np(bbox[..., 6] - dir_offset, 0, np.pi)
            bbox[..., 6] = dir_rot + dir_offset + np.pi * dir_cls.astype(bbox.dtype)

        bbox[:, 6] = np.arctan2(centers2d[:, 0] - cam2img[0, 2], cam2img[0, 0]) + bbox[:, 6]

        return bbox
    

    def limit_period_np(self, val, offset=0.5, period=np.pi):
        """Limit the value into a period for periodic function.

        Args:
            val (np.ndarray): The value to be converted.
            offset (float): Offset to set the value range. Defaults to 0.5.
            period (float): Period of the value. Defaults to np.pi.

        Returns:
            np.ndarray: Value in the range of
            [-offset * period, (1-offset) * period].
        """
        limited_val = val - np.floor(val / period + offset) * period
    
        return limited_val


    def _get_points_single_np(self, featmap_size, stride, dtype):
        # Given a feature map at layer i of the backbone,denoted as Fi,
        # we need to predict objects based on each point on this feature map, 
        # which corresponds to uniformly distributed points on the original input image
    
        # for each location (x, y) on the feature map Fi, suppose the total stride until layer i is s, then
        # the corresponding location on the original image should be (sx + [s/2], sy + [s/2])
        # Unlike anchor-based detectors regressing targets by taking predefined anchors as a reference,
        # we directly predict objects based on these locations
   
        h, w = featmap_size
        x_range = np.arange(w, dtype=dtype)
        y_range = np.arange(h, dtype=dtype)
        y, x = np.meshgrid(y_range, x_range)

        points = np.stack((np.transpose(x).reshape(-1) * stride, np.transpose(y).reshape(-1) * stride), axis=-1) + stride // 2
        return points

    def get_points_np(self, featmap_sizes, dtype):
        """Get points of a single scale level.

        Args:
            featmap_size (tuple[int]): Single scale level feature map size.
            dtype (dtype): Type of points.

        Returns:
            Numpy: points of each image.
        """
   
            
        mlvl_points = []
        for featmap_size, stride in zip(featmap_sizes, SimplifiedPostprocess.strides):

            mlvl_points.append(
                self._get_points_single_np(featmap_size, stride, dtype)
            )
        return mlvl_points
    

if __name__ == "__main__": 
    with open("data_out_onnx", "rb") as fp:   
        model_output = pickle.load(fp)
        
    st = time.time()

    cls_scores_np = model_output[:5]
    bbox_preds_np = model_output[5:10]
    dir_cls_preds_np = model_output[10:15]
    attr_preds_np = model_output[15:20]
    centernesses_np = model_output[20:25]
    
    assert len(cls_scores_np) == len(bbox_preds_np) == len(dir_cls_preds_np) == \
            len(attr_preds_np) == len(centernesses_np)
            
    # batch
    img_ids = [0] 

    simplified_processor = SimplifiedPostprocess()
    simplified_output = simplified_processor.predict_by_feat(cls_scores_np,
                                                            bbox_preds_np,
                                                            dir_cls_preds_np,
                                                            attr_preds_np,
                                                            centernesses_np,
                                                            img_ids)
    
    en = time.time()
    print(f'Postprocess Time of Execution: {en-st} ms')

