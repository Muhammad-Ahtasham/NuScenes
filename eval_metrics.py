import numpy as np
import torch
from mmengine import print_log
from terminaltables import AsciiTable
from mmcv.ops import box_iou_rotated
from mmdet3d.core.bbox import CameraInstance3DBoxes

def average_precision(recalls, precisions, mode='area'):
    if recalls.ndim == 1:
        recalls = recalls[np.newaxis, :]
        precisions = precisions[np.newaxis, :]
    assert recalls.shape == precisions.shape
    assert recalls.ndim == 2
    num_scales = recalls.shape[0]
    ap = np.zeros(num_scales, dtype=np.float32)
    if mode == 'area':
        zeros = np.zeros((num_scales, 1), dtype=recalls.dtype)
        ones = np.ones((num_scales, 1), dtype=recalls.dtype)
        mrec = np.hstack((zeros, recalls, ones))
        mpre = np.hstack((zeros, precisions, zeros))
        for i in range(mpre.shape[1] - 1, 0, -1):
            mpre[:, i - 1] = np.maximum(mpre[:, i - 1], mpre[:, i])
        for i in range(num_scales):
            ind = np.where(mrec[i, 1:] != mrec[i, :-1])[0]
            ap[i] = np.sum((mrec[i, ind + 1] - mrec[i, ind]) * mpre[i, ind + 1])
    elif mode == '11points':
        for i in range(num_scales):
            for thr in np.arange(0, 1 + 1e-3, 0.1):
                precs = precisions[i, recalls[i, :] >= thr]
                prec = precs.max() if precs.size > 0 else 0
                ap[i] += prec
            ap /= 11
    else:
        raise ValueError('Unrecognized mode, only "area" and "11points" are supported')
    return ap

def compute_f1(precision, recall):
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0


def box_iou_2d(pred_boxes, gt_boxes):
    """
    Compute the Intersection over Union (IoU) between each prediction box and ground truth boxes.
    
    Parameters:
    - pred_boxes: numpy array of shape (N, 4), representing N prediction boxes where each box is (x_min, y_min, x_max, y_max)
    - gt_boxes: numpy array of shape (M, 4), representing M ground truth boxes where each box is (x_min, y_min, x_max, y_max)
    
    Returns:
    - ious: list of numpy arrays, where each array contains the IoU between one prediction box and all ground truth boxes
    """
    
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    
    N = pred_boxes.shape[0]
    M = gt_boxes.shape[0]
    
    ious = []
    
    for i in range(N):
        pred_box = pred_boxes[i]
        iou_with_gt = np.zeros(M, dtype=np.float32)
        
        for j in range(M):
            gt_box = gt_boxes[j]
            
            xA = max(pred_box[0], gt_box[0])
            yA = max(pred_box[1], gt_box[1])
            xB = min(pred_box[2], gt_box[2])
            yB = min(pred_box[3], gt_box[3])
            
            inter_area = max(0, xB - xA) * max(0, yB - yA)
            pred_box_area = area(pred_box)
            gt_box_area = area(gt_box)
            
            iou = inter_area / float(pred_box_area + gt_box_area - inter_area)
            iou_with_gt[j] = iou
        
        ious.append(iou_with_gt)
    
    return ious


def eval_det_cls(pred, gt, iou_thr=None, mode="3d"):
    class_recs = {}
    npos = 0
    for img_id in gt.keys():
        if mode == "3d":
            cur_gt_num = len(gt[img_id])
            if cur_gt_num != 0:
                gt_cur = torch.zeros([cur_gt_num, 7], dtype=torch.float32)
                for i in range(cur_gt_num):
                    gt_cur[i] = gt[img_id][i].tensor
                bbox = gt[img_id][0].new_box(gt_cur)
            else:
                bbox = gt[img_id]
        else:  # mode == "2d"
            bbox = np.array(gt[img_id])
        
        det = [[False] * len(bbox) for _ in iou_thr]
        npos += len(bbox)
        class_recs[img_id] = {'bbox': bbox, 'det': det}

    image_ids = []
    confidence = []
    ious = []
    for img_id in pred.keys():
        if img_id not in gt:
            continue
        cur_num = len(pred[img_id])
        if cur_num == 0:
            continue
        if mode == "3d":
            pred_cur = torch.zeros((cur_num, 7), dtype=torch.float32)
        else:  # mode == "2d"
            pred_cur = np.zeros((cur_num, 4), dtype=np.float32)
        
        box_idx = 0
        for box, score in pred[img_id]:
            image_ids.append(img_id)
            confidence.append(score)
            if mode == "3d":
                pred_cur[box_idx] = box.tensor
            else:  # mode == "2d"
                pred_cur[box_idx] = box
            box_idx += 1
        
        if mode == "3d":
            pred_cur = box.new_box(pred_cur)
            gt_cur = class_recs[img_id]['bbox']
            if len(gt_cur) > 0:
                iou_cur = pred_cur.overlaps(pred_cur, gt_cur) if mode == "3d" else box_iou_rotated(pred_cur, gt_cur)
                for i in range(cur_num):
                    ious.append(iou_cur[i])
            else:
                for i in range(cur_num):
                    ious.append(np.zeros(1))
        else:  # mode == "2d"
            gt_cur = class_recs[img_id]['bbox']
            if len(gt_cur) > 0:
                iou_cur = box_iou_2d(pred_cur, gt_cur)  # you need to implement this function for 2D IoU
                for i in range(cur_num):
                    ious.append(iou_cur[i])
            else:
                for i in range(cur_num):
                    ious.append(np.zeros(1))

    if not confidence:
        return np.array([]), np.array([]), 0.0, 0

    confidence = np.array(confidence)
    sorted_ind = np.argsort(-confidence)
    image_ids = [image_ids[x] for x in sorted_ind]
    ious = [ious[x] for x in sorted_ind]

    nd = len(image_ids)
    tp_thr = [np.zeros(nd) for _ in iou_thr]
    fp_thr = [np.zeros(nd) for _ in iou_thr]
    match_count = np.zeros(len(iou_thr), dtype=int)

    for d in range(nd):
        R = class_recs[image_ids[d]]
        iou_max = -np.inf
        BBGT = R['bbox']
        cur_iou = ious[d]
        if len(BBGT) > 0:
            for j in range(len(BBGT)):
                iou = cur_iou[j]
                if iou > iou_max:
                    iou_max = iou
                    jmax = j
        for iou_idx, thresh in enumerate(iou_thr):
            if iou_max > thresh:
                if not R['det'][iou_idx][jmax]:
                    tp_thr[iou_idx][d] = 1.
                    R['det'][iou_idx][jmax] = 1
                    match_count[iou_idx] += 1
                else:
                    fp_thr[iou_idx][d] = 1.
            else:
                fp_thr[iou_idx][d] = 1.

    ret = []
    for iou_idx, thresh in enumerate(iou_thr):
        fp = np.cumsum(fp_thr[iou_idx])
        tp = np.cumsum(tp_thr[iou_idx])
        recall = tp / float(npos)
        precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        ap = average_precision(recall, precision)
        ret.append((recall, precision, ap, match_count[iou_idx]))

    return ret



def eval_map_recall(pred, gt, ovthresh=None, mode="3d"):
    ret_values = {}
    for classname in gt.keys():
        if classname in pred:
            ret_values[classname] = eval_det_cls(pred[classname], gt[classname], ovthresh, mode=mode)

    recall = [{} for _ in ovthresh]
    precision = [{} for _ in ovthresh]
    ap = [{} for _ in ovthresh]
    f1 = [{} for _ in ovthresh]
    matching_bbox = [{} for _ in ovthresh]

    for label in gt.keys():
        for iou_idx, thresh in enumerate(ovthresh):
            if label in pred:
                recall[iou_idx][label], precision[iou_idx][label], ap[iou_idx][label], matching_bbox[iou_idx][label] = ret_values[label][iou_idx]
                f1[iou_idx][label] = compute_f1(precision[iou_idx][label][-1], recall[iou_idx][label][-1])
            else:
                recall[iou_idx][label] = np.zeros(1)
                precision[iou_idx][label] = np.zeros(1)
                ap[iou_idx][label] = np.zeros(1)
                f1[iou_idx][label] = np.zeros(1)
                matching_bbox[iou_idx][label] = np.zeros(1)

    return recall, precision, ap, f1, matching_bbox
def eval_map_recall(pred, gt, ovthresh=None, mode="3d"):
    ret_values = {}
    for classname in gt.keys():
        if classname in pred:
            ret_values[classname] = eval_det_cls(pred[classname], gt[classname], ovthresh, mode=mode)

    recall = [{} for _ in ovthresh]
    precision = [{} for _ in ovthresh]
    ap = [{} for _ in ovthresh]
    f1 = [{} for _ in ovthresh]
    matching_bbox = [{} for _ in ovthresh]

    for label in gt.keys():
        for iou_idx, thresh in enumerate(ovthresh):
            if label in pred:
                recall[iou_idx][label], precision[iou_idx][label], ap[iou_idx][label], matching_bbox[iou_idx][label] = ret_values[label][iou_idx]
                f1[iou_idx][label] = compute_f1(precision[iou_idx][label][-1], recall[iou_idx][label][-1])
            else:
                recall[iou_idx][label] = np.zeros(1)
                precision[iou_idx][label] = np.zeros(1)
                ap[iou_idx][label] = np.zeros(1)
                f1[iou_idx][label] = np.zeros(1)
                matching_bbox[iou_idx][label] = np.zeros(1)

    return recall, precision, ap, f1, matching_bbox

def indoor_eval(gt_annos, dt_annos, metric, label2cat, logger=None, mode="3d"):
    assert len(dt_annos) == len(gt_annos)


    pred_3d = {}
    pred_2d = {}
    gt_3d = {}
    gt_2d = {}
    gt_bbox_count = {}  # Dictionary to store the count of ground truth bboxes for each category
    match_count = {}  # Dictionary to store the match count for each category

    # # Ensure all categories have entries in gt map
    gt_labels = [0,1,2]
    for label in gt_labels:
        if label not in gt_3d:
            gt_3d[label] = {}
        if label not in gt_2d:
            gt_2d[label] = {}
        if label not in gt_bbox_count:
            gt_bbox_count[label] = 0
        if label not in match_count:
            match_count[label] = 0

    for img_id in range(len(dt_annos)):
        det_anno = dt_annos[img_id]
        bboxes_3d = det_anno['bboxes_3d']
        original_bboxes_2d = det_anno['bboxes_2d']
        detected_bboxes_2d = original_bboxes_2d
        
        for i in range(len(det_anno['labels_3d'])):
            label = int(det_anno['labels_3d'][i])
            bbox_3d = bboxes_3d[i]
            bbox_2d = detected_bboxes_2d[i]
            score = det_anno['scores_3d'][i]
            if label not in pred_3d:
                pred_3d[label] = {}
            if img_id not in pred_3d[label]:
                pred_3d[label][img_id] = []
            if label not in pred_2d:
                pred_2d[label] = {}
            if img_id not in pred_2d[label]:
                pred_2d[label][img_id] = []
            pred_3d[label][img_id].append((bbox_3d, score))
            pred_2d[label][img_id].append((bbox_2d, score))

        gt_anno = gt_annos[img_id]
        gt_boxes_3d = gt_anno['gt_bboxes_3d']
        gt_boxes_2d = gt_anno['gt_bboxes_2d']
        labels_3d = gt_anno['gt_labels_3d']
        for i in range(len(labels_3d)):
            label = int(labels_3d[i])
            bbox_3d = gt_boxes_3d[i]
            bbox_2d = gt_boxes_2d[i]

            if img_id not in gt_3d[label]:
                gt_3d[label][img_id] = []
            if img_id not in gt_2d[label]:
                gt_2d[label][img_id] = []
            gt_3d[label][img_id].append(bbox_3d)
            gt_2d[label][img_id].append(bbox_2d)
            gt_bbox_count[label] += 1  # Increment the count for this category

    iou_thrs = np.arange(0.05, 0.35 + 1e-3, 0.05)
    recall, precision, ap, f1, match_count_per_iou = eval_map_recall(pred_3d, gt_3d, ovthresh=iou_thrs, mode="3d")

    results = {
        'recall': recall,
        'precision': precision,
        'ap': ap,
        'f1': f1,
        'gt_bbox_count': gt_bbox_count,  # Include the ground truth bbox counts in the results
        'match_count': match_count,  # Include the match count in the results
        'tables':{}
    }

    for iou_idx, iou_thr in enumerate(iou_thrs):
        result_table_data = [["Category", "mAP (3D)", "Recall (3D)", "Precision (3D)", "F1 (3D)", "GT BBox Count", "Match Count"]]
        for label in label2cat.keys():
            if label in ap[iou_idx]:
                result_table_data.append([
                    label2cat[label],
                    ap[iou_idx][label][-1],
                    recall[iou_idx][label][-1],
                    precision[iou_idx][label][-1],
                    f1[iou_idx][label],
                    gt_bbox_count.get(label, 0),  # Add the count of ground truth bboxes for this category
                    match_count_per_iou[iou_idx].get(label, 0)  # Add the match count for this category
                ])
            else:
                result_table_data.append([
                    label2cat[label],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    gt_bbox_count.get(label, 0),  # Add the count of ground truth bboxes for this category
                    0  # Add the match count for this category
                ])
        final_map = 0.7 * ap[iou_idx].get(0, [0.0])[-1] + 0.1 * ap[iou_idx].get(1, [0.0])[-1] + 0.2 * ap[iou_idx].get(2, [0.0])[-1]
        result_table_data.append([
            "final_map",
            final_map,
            "-",
            "-",
            "-",
            "-",
            "-"
        ])

        table = AsciiTable(result_table_data)
        table_title = f'IoU Threshold: {iou_thr:.2f} (3D)'
        table.title = table_title
        table_str = table.table
        results['tables'][iou_thr] = table_str
        if logger:
            logger.info(table_str)
        else:
            print_log(table_str)

    # Repeat for 2D bboxes
    recall_2d, precision_2d, ap_2d, f1_2d, match_count_per_iou_2d = eval_map_recall(pred_2d, gt_2d, ovthresh=iou_thrs, mode="2d")

    for iou_idx, iou_thr in enumerate(iou_thrs):
        result_table_data = [["Category", "mAP (2D)", "Recall (2D)", "Precision (2D)", "F1 (2D)", "GT BBox Count", "Match Count"]]
        for label in label2cat.keys():
            if label in ap_2d[iou_idx]:
                result_table_data.append([
                    label2cat[label],
                    ap_2d[iou_idx][label][-1],
                    recall_2d[iou_idx][label][-1],
                    precision_2d[iou_idx][label][-1],
                    f1_2d[iou_idx][label],
                    gt_bbox_count.get(label, 0),  # Add the count of ground truth bboxes for this category
                    match_count_per_iou_2d[iou_idx].get(label, 0)  # Add the match count for this category
                ])
            else:
                result_table_data.append([
                    label2cat[label],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    gt_bbox_count.get(label, 0),  # Add the count of ground truth bboxes for this category
                    0  # Add the match count for this category
                ])
        final_map = 0.625 * ap[iou_idx].get(0, [0.0])[-1] + 0.25 * ap[iou_idx].get(1, [0.0])[-1] + 0.125 * ap[iou_idx].get(2, [0.0])[-1]
        result_table_data.append([
            "final_map",
            final_map,
            "-",
            "-",
            "-",
            "-",
            "-"
        ])
        table = AsciiTable(result_table_data)
        table_title = f'IoU Threshold: {iou_thr:.2f} (2D)'
        table.title = table_title
        table_str = table.table
        results['tables'][iou_thr+0.00001 ] = table_str  # Use different key for 2D results
        if logger:
            logger.info(table_str)
        else:
            print_log(table_str)

    return results

