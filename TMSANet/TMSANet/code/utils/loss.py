import torch

def iou_loss(pred_boxes, true_boxes, eps=1e-7):
    inter_start = torch.max(pred_boxes[..., 0], true_boxes[..., 0])
    inter_end = torch.min(pred_boxes[..., 1], true_boxes[..., 1])
    inter_len = torch.clamp(inter_end - inter_start, min=0.0)

    union_start = torch.min(pred_boxes[..., 0], true_boxes[..., 0])
    union_end = torch.max(pred_boxes[..., 1], true_boxes[..., 1])
    union_len = union_end - union_start + eps

    iou = inter_len / union_len
    loss = 1 - iou
    return loss

def calc_loss(cls_true, box_true, cls_pred, box_pred, cls_loss_fn, reg_loss_fn):
    seq_len = cls_true.size(1)
    cls_pred = cls_pred.transpose(1, 2)
    cls_loss = cls_loss_fn(cls_pred, cls_true).sum() / seq_len

    reg_loss_mse = reg_loss_fn(box_pred, box_true)

    pos_mask = (box_true[..., 0] != 0) | (box_true[..., 1] != 0)
    if pos_mask.sum() > 0:
        iou_loss_val = iou_loss(box_pred, box_true)
        pos_iou_loss = (iou_loss_val * pos_mask.float()).sum() / pos_mask.sum()
    else:
        pos_iou_loss = torch.tensor(0.0, device=box_pred.device)

    alpha = 0.5
    reg_loss = reg_loss_mse + alpha * pos_iou_loss

    return cls_loss, reg_loss