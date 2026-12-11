# 眼在手外自动标定（Eye-to-Hand）

让固定相机观察机器人末端上的标定板，自动采集不同姿态，求解**相机坐标系到机器人参考坐标系的变换**，并导出 YAML。

标定方法不限定左臂或右臂，也不限定头部、胸部等相机安装位置。机器人和相机通过配置及适配器接入；当前附带 Ling Robotics / Anyverse ROS 2 适配器，其他平台需要实现对应接口。

**使用流程：配置设备 → 固定标定板并移入视野中央 → 网页确认 → 自动采集与验证 → 下载结果。**

## 先看采样过程

下面将一轮标定的 40 个采样姿态压缩为约 20 秒回放，帮助理解标定板的位置和角度如何变化。素材是到位后保存的图像，**不是连续运动录像，也不代表姿态之间的实际运动路径或耗时**。

![标定采样姿态快速回放，非连续运动录像](docs/media/calibration-sampling-preview.gif)

[观看或下载 MP4](docs/media/calibration-sampling-preview.mp4)

## 网页预览

![眼在手外标定工作台：装夹界面示意，回放模式下按钮禁用](docs/screenshots/01-mount.png)

## 1. 安装并配置设备

在机器人上加载已有的 ROS 2 与厂商环境，再执行：

```bash
git clone https://github.com/ycx-max/chest-eye-to-hand.git
cd chest-eye-to-hand
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e .
```

首次使用需要核对三项配置：

| 配置文件 | 需要填写什么 |
| --- | --- |
| `config/robots/example_head.yaml` | 主机名、ROS 域、关节与控制接口、相机话题和参考坐标系 |
| `config/boards/checkerboard_dfoptix.yaml` | 实际标定板的格子数量与格长 |
| `config/tools/default_held_object.yaml` | 标定板、支架和夹持块的实际尺寸及装夹位置；确认后设置 `geometry_confirmed: true` |

模板文件名中的 head 只是示例。更换相机或机器人时，按[配置说明](docs/configuration.md)修改对应接口与坐标系。

## 2. 打开标定网页

以下命令以附带适配器的右臂配置为例；使用左臂时将 `right` 改为 `left`。

```bash
autocalib ui --robot config/robots/example_head.yaml --arm right --port 8772 --execute
```

在运行程序的电脑打开 **http://127.0.0.1:8772/**。通过 VS Code 远程连接时，先在“端口”面板转发 8772；普通 SSH 可在自己电脑上运行：

```bash
ssh -L 8772:127.0.0.1:8772 ROBOT_USER@ROBOT_HOST
```

启动后不会自动运动。去掉 `--execute` 可进入只读模式。

## 3. 准备标定板并开始采集

1. **选择本轮使用的机械臂，牢固固定标定板。** 可用网页夹爪按钮夹持，也可使用可靠工装。板与末端之间在整轮采集中不能松动或改变位置；按物体情况设置夹持力。
2. **开始标定前，请主动控制持板末端，将标定板移到相机视野中央附近，并确认固定牢靠。** 完整图案应清晰可见、位于画面红框内。若板完全不在视野中，先退出本工作台，使用厂商手动控制完成初始定位；结束厂商控制后再启动工作台。网页键盘用于识别到板后的微调。
3. **确认本轮装夹。** 检查实物处于已配置的碰撞包络内、运动范围已清空，勾选确认项并点击“确认本轮装夹”，再点“检查准备状态”。标定期间保持相机相对参考坐标系固定。
4. **点击“自动采集”。** 程序自动规划并检查姿态、移动机械臂、等待停稳、识别标定板和记录数据；默认采集 30 组训练姿态及 10 组独立验证姿态。
5. **完成后下载 YAML。** 需要暂停时点击“暂停运动”或按 Space；重新装夹后应新建一轮。

## 4. 使用标定结果

在网页点击“下载本轮 YAML”。其中 `T_reference_camera` 将相机光学坐标转换到配置中的机器人参考坐标系，平移单位为**米**：

```text
参考系中的点 = T_reference_camera × 相机系中的点（齐次坐标）
```

结果默认保存在 `.autocalib/results/<会话编号>/`。使用前核对 YAML 中的坐标系名称；参考系不一定是机器人底盘。网页报告的是标定一致性误差，实际抓取效果还需独立验证。

[详细配置](docs/configuration.md) · [标定原理](docs/method.md) · [MIT 许可](LICENSE)
