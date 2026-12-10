# 采集与求解

设 A_i=T_reference_ee、C_i=T_camera_board。未知量 X=T_reference_camera、Y=T_ee_board，满足：

```text
A_i · Y = X · C_i
Y = inverse(A_i) · X · C_i
```

PnP 从已知棋盘尺寸、相机内参和角点求出 C_i；机器人实际反馈经 FK 得到 A_i。多组含至少两个独立旋转方向的姿态用于联合求解固定的 X 和 Y。实现中向 OpenCV calibrateHandEye 提供 inverse(A_i)，采用 PARK 方法，并保留 TSAI 的训练集比较信息。方法选择在验证前固定。[OpenCV 官方接口与变换约定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

板位姿使用平面 IPPE 候选，检查正深度与歧义后做 LM 优化。完整 88 个角点以及黑白格方向都要通过检测，不能把缩小的预览帧当成原始标定观测。

## 停稳与多帧

- 控制器确认成功后至少等待4秒。
- 连续1.5秒：实际关节速度低于0.003rad/s，每关节位置全窗口范围低于0.0005rad。
- 拍摄全过程采集关节反馈；最大采样间隙0.15秒。
- 7张独立源图像，源时间戳间隔至少0.2秒，首帧晚于稳定等待结束。
- 每帧匹配源时间差不超过40ms的实际关节反馈。
- 所有对应角点相对中位位置的逐帧RMS≤0.25px，最大角点变化≤0.75px，首尾漂移RMS≤0.25px。
- 接受后对7帧对应角点取均值再求PnP；各帧FK的平移取均值、旋转取SO(3)均值。
- 七帧只产生一个样本。不稳定最多重试3次，拒绝原因和已拍原图仍保存。

samples 中的 PNG 和 joints 是中间第4帧的代表显示。真正求解使用有效平均 T_reference_ee 和 observation；不能把代表 joints 再算出的 FK 当作有效平均 FK。

## 运动

先检查所有转场，再按小段提交。每段使用零端点速度/加速度的轨迹点，通过已运行的厂家 FollowJointTrajectory 控制器执行。程序验证控制器使用实际反馈起点和 splines 插值，时长依据速度、加速度与 jerk 上限计算。[ROS 2 控制器官方说明](https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html)

路径按不超过0.004rad的关节采样间隔检查，不是数学上的连续碰撞证明；同时限制单段关节变化、工具角点扫掠和转动。几何必须覆盖实物，并保留裕量。

每段必须有属于本次请求的新动作UUID及成功终态，实际关节也需到位、停稳。完整有序角点与规划图像明显不一致时停止。未知动作结果不会自动重发。

## 验证

30个训练姿态完成后生成 frozen_training.json。10个事先划分的验证姿态只计算一致性误差，不参与拟合、重选算法或事后剔除数据。

每个验证姿态计算 inverse(A_i)·X·C_i 与训练固定 Y 的平移及旋转差，并报告对应角点预测误差。默认门槛是平移RMS<2mm、旋转RMS<0.5°且有完整10个验证姿态。

这些结果包含 PnP、时间配对、FK 和装夹误差，不等于外部测量的绝对定位精度。真实抓取仍需独立目标、深度测量和 TCP 的端到端验证。
