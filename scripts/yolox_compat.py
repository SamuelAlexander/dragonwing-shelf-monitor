"""Make YOLOX (Megvii, Apache-2.0, v0.3.0) run on Apple's MPS backend.

YOLOX passes tensor types around as strings (`x.type()` -> 'torch.mps.FloatTensor') and
casts with `.type(<str>)`, which MPS rejects. These replacements cast by dtype instead.
Importing this module patches the three affected functions in place; on CUDA they behave
exactly as before.
"""
import torch
from yolox.models import losses, yolo_head
from yolox.utils import boxes


def bboxes_iou(bboxes_a, bboxes_b, xyxy=True):
    if bboxes_a.shape[1] != 4 or bboxes_b.shape[1] != 4:
        raise IndexError
    if xyxy:
        tl = torch.max(bboxes_a[:, None, :2], bboxes_b[:, :2])
        br = torch.min(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
        area_a = torch.prod(bboxes_a[:, 2:] - bboxes_a[:, :2], 1)
        area_b = torch.prod(bboxes_b[:, 2:] - bboxes_b[:, :2], 1)
    else:
        tl = torch.max(bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2, bboxes_b[:, :2] - bboxes_b[:, 2:] / 2)
        br = torch.min(bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2, bboxes_b[:, :2] + bboxes_b[:, 2:] / 2)
        area_a = torch.prod(bboxes_a[:, 2:], 1)
        area_b = torch.prod(bboxes_b[:, 2:], 1)
    en = (tl < br).to(tl.dtype).prod(dim=2)
    area_i = torch.prod(br - tl, 2) * en
    return area_i / (area_a[:, None] + area_b - area_i)


boxes.bboxes_iou = bboxes_iou
yolo_head.bboxes_iou = bboxes_iou


class IOUloss(torch.nn.Module):
    def __init__(self, reduction="none", loss_type="iou"):
        super().__init__()
        self.reduction = reduction
        self.loss_type = loss_type

    def forward(self, pred, target):
        assert pred.shape[0] == target.shape[0]
        pred = pred.view(-1, 4)
        target = target.view(-1, 4)
        tl = torch.max(pred[:, :2] - pred[:, 2:] / 2, target[:, :2] - target[:, 2:] / 2)
        br = torch.min(pred[:, :2] + pred[:, 2:] / 2, target[:, :2] + target[:, 2:] / 2)
        area_p = torch.prod(pred[:, 2:], 1)
        area_g = torch.prod(target[:, 2:], 1)
        en = (tl < br).to(tl.dtype).prod(dim=1)
        area_i = torch.prod(br - tl, 1) * en
        area_u = area_p + area_g - area_i
        iou = area_i / (area_u + 1e-16)
        if self.loss_type == "iou":
            loss = 1 - iou ** 2
        else:
            c_tl = torch.min(pred[:, :2] - pred[:, 2:] / 2, target[:, :2] - target[:, 2:] / 2)
            c_br = torch.max(pred[:, :2] + pred[:, 2:] / 2, target[:, :2] + target[:, 2:] / 2)
            area_c = torch.prod(c_br - c_tl, 1)
            giou = iou - (area_c - area_u) / area_c.clamp(1e-16)
            loss = 1 - giou.clamp(min=-1.0, max=1.0)
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss


losses.IOUloss = IOUloss
yolo_head.IOUloss = IOUloss

_orig_grid = yolo_head.YOLOXHead.get_output_and_grid
_orig_decode = yolo_head.YOLOXHead.decode_outputs


def _as_tensor_ref(dtype, ref):
    return ref if isinstance(dtype, str) else dtype


def get_output_and_grid(self, output, k, stride, dtype):
    grid = self.grids[k]
    batch_size = output.shape[0]
    n_ch = 5 + self.num_classes
    hsize, wsize = output.shape[-2:]
    if grid.shape[2:4] != output.shape[2:4] or grid.device != output.device:
        yv, xv = torch.meshgrid(torch.arange(hsize, device=output.device), torch.arange(wsize, device=output.device), indexing="ij")
        grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).to(output.dtype)
        self.grids[k] = grid
    output = output.view(batch_size, 1, n_ch, hsize, wsize)
    output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, hsize * wsize, -1)
    grid = grid.view(1, -1, 2)
    output[..., :2] = (output[..., :2] + grid) * stride
    output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
    return output, grid


def decode_outputs(self, outputs, dtype):
    grids, strides = [], []
    for (hsize, wsize), stride in zip(self.hw, self.strides):
        yv, xv = torch.meshgrid(torch.arange(hsize, device=outputs.device), torch.arange(wsize, device=outputs.device), indexing="ij")
        grid = torch.stack((xv, yv), 2).view(1, -1, 2)
        grids.append(grid)
        strides.append(torch.full((*grid.shape[:2], 1), stride, device=outputs.device))
    grids = torch.cat(grids, dim=1).to(outputs.dtype)
    strides = torch.cat(strides, dim=1).to(outputs.dtype)
    outputs = torch.cat([(outputs[..., 0:2] + grids) * strides, torch.exp(outputs[..., 2:4]) * strides, outputs[..., 4:]], dim=-1)
    return outputs


yolo_head.YOLOXHead.get_output_and_grid = get_output_and_grid
yolo_head.YOLOXHead.decode_outputs = decode_outputs
