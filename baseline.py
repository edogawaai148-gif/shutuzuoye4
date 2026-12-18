import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取图片（转为灰度图）
img_path = r"D:\气泡检测\小组项目作业4-气泡图片.jpg"
img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)

if img is None:
    raise FileNotFoundError("找不到图片，请确认文件名和路径是否正确！")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
H, W = gray.shape
total_pixels = H * W

# ==========================================
# 基础版 V1：全局阈值分割 (mean + 2 * std)
# ==========================================
mean_val = np.mean(gray)
std_val = np.std(gray)
thresh_v1 = mean_val + 2 * std_val
_, mask_v1 = cv2.threshold(gray, thresh_v1, 255, cv2.THRESH_BINARY)

# 统计 V1 连通域
num_labels_v1, labels_v1, stats_v1, centroids_v1 = cv2.connectedComponentsWithStats(mask_v1, connectivity=8)
# 去掉背景(标签0)
bubble_pixels_v1 = np.sum(mask_v1 > 0)
area_ratio_v1 = bubble_pixels_v1 / total_pixels
count_v1 = num_labels_v1 - 1

print(f"【V1 基础版】阈值: {thresh_v1:.1f} | 气泡数量: {count_v1} | 面积占比: {area_ratio_v1 * 100:.2f}%")

# ==========================================
# 改进版 V2：形态学闭运算 + 孔洞填充 + 去噪 + 形状分析
# ==========================================
# 1) 轻微高斯滤波去噪，防止灰白杂点被当成小气泡
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 2) 闭运算：连接气泡断裂的亮边缘
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
closed = cv2.morphologyEx(mask_v1, cv2.MORPH_CLOSE, kernel)

# 3) 孔洞填充：把气泡内部的黑色反光区域填成白色
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
mask_v2 = np.zeros_like(closed)
cv2.drawContours(mask_v2, contours, -1, 255, thickness=cv2.FILLED)

# 4) 过滤极小噪点，并利用协方差矩阵/长短轴区分“单气泡”和“粘连气泡簇”
num_labels_v2, labels_v2, stats_v2, _ = cv2.connectedComponentsWithStats(mask_v2, connectivity=8)

min_area = 15  # 过滤掉小于15像素的微小噪点（可在报告中作为假设说明）
single_count = 0
cluster_count = 0
valid_pixels_v2 = 0

vis_img = img.copy()

for i in range(1, num_labels_v2):
    area = stats_v2[i, cv2.CC_STAT_AREA]
    if area < min_area:
        continue

    valid_pixels_v2 += area
    # 提取当前连通域的所有像素坐标
    ys, xs = np.where(labels_v2 == i)
    coords = np.vstack((xs, ys))

    # 计算协方差矩阵特征值（长轴方差 / 短轴方差）
    cov = np.cov(coords)
    eigvals, _ = np.linalg.eig(cov)
    eigvals = np.sort(np.maximum(eigvals, 1e-6))  # 避免除0
    ratio = eigvals[1] / eigvals[0]

    # 画出边界框与类别（绿框：单气泡；红框：粘连气泡簇）
    x, y, w, h = stats_v2[i, cv2.CC_STAT_LEFT], stats_v2[i, cv2.CC_STAT_TOP], stats_v2[i, cv2.CC_STAT_WIDTH], stats_v2[
        i, cv2.CC_STAT_HEIGHT]

    if ratio > 1.8:  # 比例阈值，偏离1较多说明是椭圆形的气泡簇
        cluster_count += 1
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 0, 255), 2)  # 红框
        cv2.putText(vis_img, f"C({ratio:.1f})", (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    else:
        single_count += 1
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)  # 绿框
        cv2.putText(vis_img, f"S({ratio:.1f})", (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

area_ratio_v2 = valid_pixels_v2 / total_pixels
print(f"【V2 改进版】单气泡: {single_count} | 气泡簇: {cluster_count} | 面积占比: {area_ratio_v2 * 100:.2f}%")

# 可视化展示
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title(f"V1: Raw Threshold\n(Ratio: {area_ratio_v1 * 100:.2f}%)")
plt.imshow(mask_v1, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"V2: Filled + Classified\n(Single:{single_count}, Cluster:{cluster_count})")
plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.savefig("bubble_result.png", dpi=200)
plt.show()