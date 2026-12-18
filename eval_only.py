import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def cv_imread_cn(path, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(path):
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


# 1. 读取原图、V1、V2 和你手工标好的 gt_manual.png
img = cv_imread_cn("小组项目作业4-气泡图片.jpg", cv2.IMREAD_COLOR)[4:-4, 4:-4]
mask_v1 = cv_imread_cn("mask_v1.png", cv2.IMREAD_GRAYSCALE)
mask_v2 = cv_imread_cn("mask_v2.png", cv2.IMREAD_GRAYSCALE)
gt_mask = cv_imread_cn("mask_v2 拷贝.png", cv2.IMREAD_GRAYSCALE)

# 二值化
_, mask_v1 = cv2.threshold(mask_v1, 127, 255, cv2.THRESH_BINARY)
_, mask_v2 = cv2.threshold(mask_v2, 127, 255, cv2.THRESH_BINARY)
_, gt_mask = cv2.threshold(gt_mask, 127, 255, cv2.THRESH_BINARY)


# 2. 计算整体 IoU
def calc_iou(pred, gt):
    intersection = np.logical_and(pred > 0, gt > 0).sum()
    union = np.logical_or(pred > 0, gt > 0).sum()
    return intersection / union if union > 0 else 0.0


iou_v1 = calc_iou(mask_v1, gt_mask)
iou_v2 = calc_iou(mask_v2, gt_mask)


# 3. 【修正】计算单个气泡的 IoU 和正确分割比率 (匹配对应的预测连通域)
def eval_per_bubble(pred_mask, gt_mask, iou_thresh=0.7):
    num_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt_mask, connectivity=8)
    num_pred, labels_pred, _, _ = cv2.connectedComponentsWithStats(pred_mask, connectivity=8)

    good_count = 0
    total_gt = 0
    ious = []

    for i in range(1, num_gt):
        if stats_gt[i, cv2.CC_STAT_AREA] < 20:
            continue
        total_gt += 1
        single_gt = (labels_gt == i)

        # 找到与当前 GT 气泡重叠的预测连通域，取最大 IoU
        overlapping_labels = np.unique(labels_pred[single_gt])
        best_iou = 0.0
        for p_label in overlapping_labels:
            if p_label == 0:  # 跳过背景
                continue
            single_pred = (labels_pred == p_label)
            iou = calc_iou(single_pred, single_gt)
            if iou > best_iou:
                best_iou = iou
        ious.append(best_iou)
        if best_iou >= iou_thresh:
            good_count += 1

    avg_iou = np.mean(ious) if ious else 0.0
    return good_count, total_gt, avg_iou


iou_thresh = 0.7
good_v1, total_gt, avg_iou_v1 = eval_per_bubble(mask_v1, gt_mask, iou_thresh)
good_v2, _, avg_iou_v2 = eval_per_bubble(mask_v2, gt_mask, iou_thresh)

print(f"【整体 IoU】V1: {iou_v1:.4f} | V2: {iou_v2:.4f} (提升了 {(iou_v2 - iou_v1) * 100:.2f}%)")
print(f"【单气泡平均 IoU】V1: {avg_iou_v1:.4f} | V2: {avg_iou_v2:.4f}")
print(
    f"【正确分割比率 (IoU>={iou_thresh})】V1: {good_v1}/{total_gt} ({good_v1 / total_gt * 100:.1f}%) | V2: {good_v2}/{total_gt} ({good_v2 / total_gt * 100:.1f}%)")

# 4. 可视化对比：绿线为人工标注 GT，红线为 V2 算法边界
vis_compare = img.copy()
gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
v2_contours, _ = cv2.findContours(mask_v2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

cv2.drawContours(vis_compare, gt_contours, -1, (0, 255, 0), 2)
cv2.drawContours(vis_compare, v2_contours, -1, (0, 0, 255), 1)

plt.figure(figsize=(8, 8))
plt.title(f"GT (Green) vs V2 Algorithm (Red)\nOverall IoU: {iou_v2:.4f} | Good Rate: {good_v2}/{total_gt}")
plt.imshow(cv2.cvtColor(vis_compare, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.tight_layout()
plt.savefig("gt_vs_v2_compare.png", dpi=200)
plt.show()