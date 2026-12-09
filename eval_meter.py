import os
import json
import torch
import numpy as np
from mmdet3d.core.bbox import CameraInstance3DBoxes
from terminaltables import AsciiTable
from mmcv.ops import box_iou_rotated

class SimplifiedPreprocess:
    def __init__(self):
        self.mean = [116.28, 103.53, 123.675]
        self.std = [57.12, 57.375, 58.395]
        self.pad_size_divisor = 1
        self.pad_value = 0

    def transpose_image(self, np_image):
        return np_image.transpose(2, 0, 1)


def ensure_camera_instance_3d_boxes(bbox):
    if not isinstance(bbox, CameraInstance3DBoxes):
        bbox = torch.tensor(bbox)
        bbox = CameraInstance3DBoxes(bbox, box_dim=7)
    return bbox


class Evaluator:
    def __init__(self, ground_truth, predictions, categories):
        self.gt_annos = ground_truth
        self.dt_annos = predictions
        self.categories = categories

    def compute_metrics(self):
        assert len(self.dt_annos) == len(self.gt_annos)

        self.prediction = {}
        self.ground_truth = {}

        for img_id in range(len(self.dt_annos)):
            det_anno = self.dt_annos[img_id]
            bboxes_3d = det_anno['bboxes_3d']
            
            for i in range(len(det_anno['labels_3d'])):
                label = int(det_anno['labels_3d'].cpu().numpy()[i])
                bbox =bboxes_3d[i]# CameraInstance3DBoxes(bboxes_3d[i].unsqueeze(0), box_dim=7)da
                score = det_anno['scores_3d'].cpu().numpy()[i]
                if label not in self.prediction:
                    self.prediction[label] = {}
                if img_id not in self.prediction[label]:
                    self.prediction[label][img_id] = []
                self.prediction[label][img_id].append((bbox, score))

            gt_anno = self.gt_annos[img_id]
            gt_boxes = gt_anno['gt_bboxes_3d'].tensor
            labels_3d = gt_anno['gt_labels_3d']

            for i in range(len(labels_3d)):
                label = int(labels_3d[i])
                bbox = CameraInstance3DBoxes(gt_boxes[i].unsqueeze(0), box_dim=9)
                if label not in self.ground_truth:
                    self.ground_truth[label] = {}
                if img_id not in self.ground_truth[label]:
                    self.ground_truth[label][img_id] = []
                self.ground_truth[label][img_id].append(bbox)

        results = {}
        result_tables = []
        for category in self.categories:
            gt_cat = self.ground_truth.get(category, {})
            pred_cat = self.prediction.get(category, {})
            ate_3d = self.compute_3d_translation_error(gt_cat, pred_cat)
            scale_error = self.compute_avg_scale_error(gt_cat, pred_cat)
            orient_error_rad, orient_error_deg = self.compute_avg_orientation_error(gt_cat, pred_cat)
            xpect_error = self.compute_xpect(gt_cat, pred_cat)
            aetpct = self.compute_aetpct(gt_cat, pred_cat)
            ate_per_range,total_matched,matched_per_range = self.compute_ate_per_dist_range(gt_cat, pred_cat)

            results[category] = {
                "Average 3D Translation Error [m]": ate_3d,
                "Average Scale Error": scale_error,
                "Average Orientation Error [rad]": orient_error_rad,
                "Average Orientation Error [degree]": orient_error_deg,
                "XPECT": xpect_error,
                "AETPCT": aetpct,
                "ATE per Distance Range": ate_per_range,
                "Total Matched Boxes": total_matched
            }

            # Print each category's results immediately
            print(f"Results for category {category}:")
            print(results[category])
            print("\n")

            table_str = f"Category {category} Results:\n"
            for metric, value in results[category].items():
                if metric == "ATE per Distance Range":
                    table_str += f"{metric}:\n"
                    table_data = [["Distance Range", "ATE", "ATE_X", "ATE_Y", "Matched Boxes"]]
                    for range_key, ate_data in value.items():
                        table_data.append([
                            range_key, 
                            f"{ate_data['ate']:.2f}", 
                            f"{ate_data['ate_x']:.2f}", 
                            f"{ate_data['ate_y']:.2f}",
                            f"{ate_data['matching_bbox']}"
                        ])
                    table = AsciiTable(table_data)
                    table_str += table.table + "\n"
                else:
                    table_str += f"{metric}: {value:.2f}\n"
            result_tables.append(table_str)
            print(table_str)  # Print the result table

        # Print overall results at the end
        print("Overall Results:")
        print(results)

        results['tables'] = result_tables
        return results

    def iou(self, bbox1, bbox2):
        bbox1 = ensure_camera_instance_3d_boxes(bbox1)
        bbox2 = ensure_camera_instance_3d_boxes(bbox2)
        return bbox1.overlaps(bbox1, bbox2)
    #box_iou_rotated(bbox1.tensor, bbox2.tensor)

    def compute_prf(self, gt, pred):
        tp = 0
        fp = 0
        fn = 0

        for img_id in pred.keys():
            if img_id not in gt:
                fp += len(pred[img_id])
                continue

            gt_boxes = gt[img_id]
            pred_boxes = pred[img_id]

            matched_gt = set()

            for p in pred_boxes:
                if any(self.iou(p[0], g) > 0.1 for g in gt_boxes):
                    tp += 1
                    matched_gt.add(next(g for g in gt_boxes if self.iou(p[0], g) > 0.1))
                else:
                    fp += 1

            fn += len(gt_boxes) - len(matched_gt)

        precision = tp / (tp + fp) if tp + fp != 0 else 0
        recall = tp / (tp + fn) if tp + fn != 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if precision + recall != 0 else 0

        return precision, recall, f1_score
    def compute_3d_translation_error(self, gt, pred, mode="3d"):
        error_sum = 0.0
        count = 0
        

        # Process predictions and calculate errors
        for img_id, pred_objs in pred.items():
            if img_id not in gt:
                continue
            if not pred_objs:
                continue

            for i, p in enumerate(pred_objs):
                matching_gt = [g for g in gt[img_id] if self.iou(p[0], g) > 0.1]
                if matching_gt:
                    gt_pos = matching_gt[0].tensor.numpy()[:3]
                    pred_pos = p[0].tensor.numpy()[:3]
                    error_sum += np.linalg.norm(pred_pos - gt_pos)
                    count += 1

        return error_sum / count if count != 0 else 0

    def compute_avg_scale_error(self, gt, pred):
        return self.compute_error(gt, pred, slice(3, 6), "scale")

    def compute_error(self, gt, pred, slice_indices, error_type):
        error_sum = 0.0
        count = 0

        for img_id, pred_objs in pred.items():
            if img_id not in gt:
                continue
            if not pred_objs:
                continue

            for p in pred_objs:
                matching_gt = [g for g in gt[img_id] if self.iou(p[0], g) > 0.1]
                if matching_gt:
                    pred_vals = p[0].tensor.numpy()[slice_indices]
                    gt_vals = matching_gt[0].tensor.numpy()[slice_indices]
                    error_sum += np.linalg.norm(pred_vals - gt_vals)
                    count += 1

        return error_sum / count if count != 0 else 0

    def compute_avg_orientation_error(self, gt, pred):
        orient_error_sum_rad = 0.0
        count = 0

        for img_id in pred.keys():
            if img_id not in gt:
                continue
            cur_num = len(pred[img_id])
            if cur_num == 0:
                continue

            for p in pred[img_id]:
                matching_gt = [g for g in gt[img_id] if self.iou(p[0], g) > 0.1]
                if matching_gt:
                    angle_diff = np.abs((p[0].tensor.numpy())[0][6] - (matching_gt[0].tensor.numpy())[0][6])
                    if angle_diff > np.pi:
                        angle_diff = 2 * np.pi - angle_diff
                    orient_error_sum_rad += angle_diff
                    count += 1

        avg_orient_error_rad = orient_error_sum_rad / count if count != 0 else 0
        avg_orient_error_deg = np.degrees(avg_orient_error_rad)

        return avg_orient_error_rad, avg_orient_error_deg

    def compute_xpect(self, gt, pred):
        exp_sum = 0.0
        count = 0

        for img_id in pred.keys():
            if img_id not in gt:
                continue
            cur_num = len(pred[img_id])
            if cur_num == 0:
                continue

            for p in pred[img_id]:
                matching_gt = [g for g in gt[img_id] if self.iou(p[0], g) > 0.1]
                if matching_gt:
                    exp_sum += np.abs((p[0].tensor.numpy())[0][0] -(matching_gt[0].tensor.numpy())[0][0])
                    count += 1

        return exp_sum / count if count != 0 else 0

    def compute_aetpct(self, gt, pred):
        return 0.0
    def compute_ate_per_dist_range(self, gt, pred, start=0, end=200, step=10):


        ate_per_range = {}
        total_matched_boxes = 0
        matched_boxes_per_range = {}

        for dist in range(start, end, step):
            ate, ate_x, ate_y, count = 0.0, 0.0, 0.0, 0

            for img_id in pred.keys():
                if img_id not in gt:
                    continue

                for p in pred[img_id]:
                    pred_pos = p[0].tensor.numpy()[0][:3]

                    # 寻找当前范围内的匹配 ground truth
                    matching_gt = [
                        g for g in gt[img_id]
                        if dist <= np.linalg.norm(g.tensor.numpy()[0][:3]) < (dist + step) and self.iou(p[0], g) > 0.1
                    ]
                    
                    # 如果找到匹配的 ground truth
                    if matching_gt:
                        closest_gt = matching_gt[0]  # 假设我们只考虑第一个匹配的 gt
                        gt_pos = closest_gt.tensor.numpy()[0][:3]
                        dist_error = np.linalg.norm(pred_pos - gt_pos)
                        ate += dist_error
                        ate_x += np.abs(pred_pos[0] - gt_pos[0])
                        ate_y += np.abs(pred_pos[1] - gt_pos[1])
                        count += 1

            # 统计当前距离范围的ATE结果
            if count != 0:
                ate_per_range[f"{dist}-{dist+step}m"] = {
                    "ate": ate / count,
                    "ate_x": ate_x / count,
                    "ate_y": ate_y / count,
                    'matching_bbox': count
                }
            else:
                ate_per_range[f"{dist}-{dist+step}m"] = {
                    "ate": 0,
                    "ate_x": 0,
                    "ate_y": 0,
                    'matching_bbox': 0
                }

            total_matched_boxes += count
            matched_boxes_per_range[f"{dist}-{dist+step}m"] = count

        return ate_per_range, total_matched_boxes, matched_boxes_per_range