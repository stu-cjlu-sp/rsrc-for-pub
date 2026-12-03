import numpy as np
import torch


def calc_acc(cate_pred, true_cate_labels):
    assert cate_pred.shape == true_cate_labels.shape, "预测值和真实值的形状不一致"
    valid_mask = true_cate_labels != 0
    valid_pred = cate_pred[valid_mask]
    valid_gt = true_cate_labels[valid_mask]
    if len(valid_gt) == 0:
        return torch.tensor(0.0)
    correct = (valid_pred == valid_gt).sum().float()
    total_valid = len(valid_gt)
    overall_accuracy = correct / total_valid
    return overall_accuracy


def calc_iou(pred_range, true_range):
    start_pred, end_pred = pred_range
    start_true, end_true = true_range
    intersection_start = max(start_pred, start_true)
    intersection_end = min(end_pred, end_true)
    intersection = max(0, intersection_end - intersection_start)
    union_start = min(start_pred, start_true)
    union_end = max(end_pred, end_true)
    union = union_end - union_start
    iou = intersection / union if union > 0 else 0
    return iou

def calc_pd(predictions, true_labels, max_len, iou_threshold=0.7):
    true_positives = 0
    actual_positives = 0
    for pred, true in zip(predictions, true_labels):
        for p, t in zip(pred, true):
            if np.any(t != 0):
                actual_positives += 1
                iou = calc_iou(p, t)
                if iou >= iou_threshold:
                    true_positives += 1
    pd = true_positives / actual_positives if actual_positives > 0 else 0
    return pd

def calc_pfa(predictions, true_labels, max_len):
    false_positives = 0
    actual_negatives = 0
    for pred, true in zip(predictions, true_labels):
        for p, t in zip(pred, true):
            if np.all(t == 0):
                actual_negatives += 1
                if np.any(p != 0):
                    false_positives += 1
    pfa = false_positives / actual_negatives if actual_negatives > 0 else 0
    return pfa