# YAML 使用约定

`camera_to_reference.matrix_4x4` 是主交付矩阵，方向：

```text
p_waist_yaw_link = T_reference_camera × p_chest_camera_color_optical_frame
```

使用列向量、米。四元数为 x,y,z,w。逆矩阵已单独给出，不能把主矩阵再反一次。

`waist_yaw_link` 不是 `base_link`。如果抓取程序需要机器人基座坐标，应获取当时的 T_base_reference，再计算 T_base_camera=T_base_reference·T_reference_camera。腰部与基座关系变化时，不能把它缓存为永久常量。

`board_to_end_effector` 是本轮板的装夹变换，不是夹爪抓取 TCP。重新夹板可以改变它。

文件还包含相机内参、板规格、验证统计、训练/验证数量、冻结文件校验和，以及 physical_accuracy_verified=false。验证未通过也允许导出，但不会改写为通过。

读取示例：

```bash
python examples/use_calibration.py calibration.yaml --point 0.10 0.02 0.50
```

该点必须已经是胸部相机光学坐标系中的三维点，单位米。像素坐标不能直接代入4×4矩阵；深度还需与对应彩色图像正确对齐。

该 YAML 是独立应用格式，不是 ROS 参数文件或 OpenCV FileStorage 文件。
