from __future__ import annotations

import numpy as np
import torch


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(dim=1).detach().view(-1).cpu()
        tgt = target.detach().view(-1).cpu()
        valid = (tgt != self.ignore_index) & (tgt >= 0) & (tgt < self.num_classes)
        idx = tgt[valid] * self.num_classes + pred[valid]
        hist = torch.bincount(idx, minlength=self.num_classes ** 2)
        self.matrix += hist.reshape(self.num_classes, self.num_classes).double()

    def compute(self, foreground_from: int | None = None) -> dict:
        cm = self.matrix.numpy()
        tp = np.diag(cm)
        gt = cm.sum(axis=1)
        pred = cm.sum(axis=0)
        union = gt + pred - tp
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        acc_cls = np.divide(tp, gt, out=np.full_like(tp, np.nan), where=gt > 0)
        pixel_acc = float(tp.sum() / max(cm.sum(), 1.0))
        out = {
            "pixel_acc": pixel_acc,
            "miou": float(np.nanmean(iou)),
            "mean_acc": float(np.nanmean(acc_cls)),
            "iou_per_class": iou.tolist(),
        }
        if foreground_from is not None:
            out["miou_fg"] = float(np.nanmean(iou[foreground_from:]))
        return out
