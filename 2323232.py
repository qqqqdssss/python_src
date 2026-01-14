import cv2
import numpy as np

def undistort_infrared_image(image_path, output_path):
    # ================= 配置区域 (你的MATLAB数据) =================
    # 1. 图像分辨率
    w, h = 1920, 1080

    # 2. 内参矩阵 K [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    fx = 2693.032736
    fy = 1897.681235
    cx = 1001.535609
    cy = 542.604099

    K = np.array([[fx,  0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)

    # 3. 畸变系数 D [k1, k2, p1, p2, k3]
    # 注意: OpenCV顺序是 k1, k2, p1, p2, k3
    k1 = -0.495753
    k2 = 0.322402
    p1 = 0.000000
    p2 = 0.000000
    k3 = 0.000000

    D = np.array([k1, k2, p1, p2, k3], dtype=np.float32)
    # ==========================================================

    # 读取图片
    #img = cv2.imread(image_path)
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
    if img is None:
        print(f"Error: 无法读取图片 {image_path}")
        return

    print(f"正在处理图片: {image_path} ({w}x{h})...")

    # --- 方法 A: 简单去畸变 (Simple Undistort) ---
    # 这种方法最直接，但可能会丢失边缘信息或产生黑色边框
    dst = cv2.undistort(img, K, D)

    # --- 方法 B: 优化视场 (Optimal New Camera Matrix) ---
    # alpha=1: 保留所有有效像素（会有黑边）
    # alpha=0: 裁剪掉黑边（视场会变小）
    alpha = 1
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha, (w, h))
    dst_opt = cv2.undistort(img, K, D, None, new_K)

    # 显示结果对比
    # 如果图片太大屏幕放不下，可以缩放一下再显示
    display_scale = 0.5
    img_show = cv2.resize(img, (int(w*display_scale), int(h*display_scale)))
    dst_show = cv2.resize(dst_opt, (int(w*display_scale), int(h*display_scale)))

    cv2.imshow('Original Raw', img_show)
    cv2.imshow('Rectified (Undistorted)', dst_show)

    # 保存结果
    cv2.imwrite(output_path, dst_opt)
    print(f"处理完成! 已保存为: {output_path}")
    print("按任意键退出窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # 加上 .jpg 后缀
    input_path = r'C:\Users\Administrator\Desktop\红外标定\total\image_1766388852_454689738.jpg'
    output_path = r'C:\Users\Administrator\Desktop\test_ir_rectified.jpg'

    undistort_infrared_image(input_path, output_path)