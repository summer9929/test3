import cv2, numpy as np
from PIL import Image

d = cv2.imread("results/testing/810693527685.png", cv2.IMREAD_UNCHANGED)
print("depth :", d.shape, d.dtype, "max=", d.max(), "0占比=%.2f" % (d == 0).mean())
# 期望 (1296,1600) uint16, max≈6500, 0 占比约 40%~55%

img = cv2.imread("results/testing/810693527685_image.png")
print("image :", img.shape)          # 期望 (1088,1280,3)

im = Image.open("results/testing/810693527685_pred_id.png")
print("mask  :", im.mode, im.size)   # 期望 P  (1280,1088)
ids = np.array(im)                   # 直接 np.array，拿到的是调色板索引
print("mask 取值:", np.unique(ids, return_counts=True))   # 期望 {0,1}
