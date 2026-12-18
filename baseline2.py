import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取图片并转为灰度图
img_path = "小组项目作业4-气泡图片.jpg"
img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError("找不到图片，请确认文件名和路径是否正确！")

# 【修复1】裁掉原图四周自带的极窄白边（各裁 4 像素），避免最外圈被误识别为大红框
img = img[4:-4, 4:-4]

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
H, W = gray.shape
total_pixels = H * W

# ==========================================
# V1 基础版：全局阈值分割 (mean + 2 * std)
# ==========================================
mean_val = np.mean(gray)
std_val = np.std(gray)
thresh_v1 = mean_val + 2 * std_val
_, mask_v1 = cv2.threshold(gray, thresh_v1, 255, cv2.THRESH_BINARY)

num_labels_v1, labels_v1, stats_v1, _ = cv2.connectedComponentsWithStats(mask_v1, connectivity=8)
bubble_pixels_v1 = np.sum(mask_v1 > 0)
area_ratio_v1 = bubble_pixels_v1 / total_pixels
count_v1 = num_labels_v1 - 1

print(f"【V1 基础版】阈值: {thresh_v1:.1f} | 气泡数量: {count_v1} | 面积占比: {area_ratio_v1*100:.2f}%")

# ==========================================
# V2 改进版：闭运算 + 孔洞填充 + 去噪 + 形状分类 + 簇计数估算
# ==========================================
# 【修复3】稍微加大闭运算的核 (5,5) -> (7,7)，把单个气泡上下断开的反光亮点连成一个整体
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
closed = cv2.morphologyEx(mask_v1, cv2.MORPH_CLOSE, kernel)

# 孔洞填充
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
mask_v2 = np.zeros_like(closed)
cv2.drawContours(mask_v2, contours, -1, 255, thickness=cv2.FILLED)

# 连通域分析
num_labels_v2, labels_v2, stats_v2, _ = cv2.connectedComponentsWithStats(mask_v2, connectivity=8)

min_area = 20  # 过滤极小噪点
single_areas = []
cluster_areas = []
valid_regions = []

for i in range(1, num_labels_v2):
    area = stats_v2[i, cv2.CC_STAT_AREA]
    if area < min_area:
        continue

    ys, xs = np.where(labels_v2 == i)
    coords = np.vstack((xs, ys))

    # 【修复2】改用 eigvalsh 计算实对称矩阵的特征值，彻底去掉 +0.0j
    cov = np.cov(coords)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    ratio = eigvals[1] / eigvals[0]

    x = stats_v2[i, cv2.CC_STAT_LEFT]
    y = stats_v2[i, cv2.CC_STAT_TOP]
    w = stats_v2[i, cv2.CC_STAT_WIDTH]
    h = stats_v2[i, cv2.CC_STAT_HEIGHT]

    # 比例阈值设为 1.8：大于 1.8 判定为粘连簇，否则为单气泡
    is_cluster = ratio > 1.8
    if is_cluster:
        cluster_areas.append(area)
    else:
        single_areas.append(area)

    valid_regions.append((area, ratio, is_cluster, x, y, w, h))

# 利用单气泡面积中位数估算簇内气泡数
median_single_area = np.median(single_areas) if single_areas else 1
estimated_cluster_bubbles = 0
vis_img = img.copy()

for area, ratio, is_cluster, x, y, w, h in valid_regions:
    if is_cluster:
        est_n = max(2, int(round(area / median_single_area)))
        estimated_cluster_bubbles += est_n
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 0, 255), 2)  # 红框：粘连簇
        cv2.putText(vis_img, f"C~{est_n}({ratio:.1f})", (x, max(y-5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    else:
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)  # 绿框：单气泡
        cv2.putText(vis_img, f"S({ratio:.1f})", (x, max(y-5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

single_count = len(single_areas)
cluster_count = len(cluster_areas)
total_est_bubbles = single_count + estimated_cluster_bubbles
valid_pixels_v2 = sum(single_areas) + sum(cluster_areas)
area_ratio_v2 = valid_pixels_v2 / total_pixels

print(f"【V2 改进版】单气泡: {single_count} | 粘连簇: {cluster_count} (估算含 {estimated_cluster_bubbles} 个气泡)")
print(f"【V2 汇总】估算总气泡数: {total_est_bubbles} | 面积占比: {area_ratio_v2*100:.2f}% | 单气泡中位面积: {median_single_area:.1f} px")

# 保存掩膜
cv2.imwrite("mask_v1.png", mask_v1)
cv2.imwrite("mask_v2.png", mask_v2)

# 可视化展示
plt.figure(figsize=(13, 4.5))
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title(f"V1: Raw Threshold\n(Ratio: {area_ratio_v1*100:.2f}%)")
plt.imshow(mask_v1, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"V2: Filled + Classified\n(Single:{single_count}, Cluster:{cluster_count}, Est:{total_est_bubbles})")
plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.savefig("bubble_result_fixed.png", dpi=200)
plt.show()