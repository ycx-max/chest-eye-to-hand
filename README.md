# chest-eye-to-hand

固定相机观察夹爪上的标定板，自动求解相机到机器人参考坐标系的变换。当前工作台支持**头部/胸部相机配置、左/右臂选择、网页夹爪装夹、笛卡尔键盘微调、自动采集与 YAML 下载**。

本版本替换仓库原有程序，保留 Git 历史；Python 包入口改为 `autocalib`。默认配置是**头部相机＋右臂**，项目名称沿用 chest-eye-to-hand。旧版命令和会话格式不保证兼容。

## 网页预览

以下截图由本项目网页渲染。相机图像和完成指标来自 **2026-12-11 的真实右臂标定记录**；训练/验证阶段为保存记录的回放，不是新的现场运行。装夹页是操作界面示意，背景使用首个真实采样图像。为截屏没有驱动机器人。

### 1. 网页装夹

选择机械臂，设置夹持力，夹牢标定板后确认本轮装夹。预览中的按钮被禁用。

![网页装夹界面示意，使用真实首帧](docs/screenshots/01-mount.png)

### 2. 自动训练采集

真实训练记录第 18/30 组，背景是对应采样时保存的图像。

![真实训练记录回放，第18组](docs/screenshots/02-training.png)

### 3. 独立验证

训练冻结后再采集独立验证姿态，验证数据不参与参数拟合。

![真实独立验证记录回放，第5组](docs/screenshots/03-validation.png)

### 4. 标定结果与下载

![真实完成记录回放及结果](docs/screenshots/04-results.png)

该次运行完成 30 组训练和 10 组验证，选择 PARK 方法：

| 指标 | 训练 | 独立验证 |
| --- | ---: | ---: |
| 位置一致性 RMS | 3.85 mm | 3.34 mm |
| 位置最大偏差 | 6.82 mm | 4.72 mm |
| 角度一致性 RMS | 0.68° | 0.80° |
| 角度最大偏差 | 1.28° | 1.84° |

这些数值描述标定板位姿的一致性，**不等于机器人实际抓取绝对精度**。目前有右臂完整实机运行记录；左臂已完成接口、侧别切换和只读流程验证，尚未完成同等规模实机标定。发布前的可移植性改动仅做离线测试，未再次驱动机器人。

## 先在普通电脑查看

推荐 Linux、Python 3.10–3.12。网页回放无需 ROS、机器人或相机：

```bash
git clone https://github.com/ycx-max/chest-eye-to-hand.git
cd chest-eye-to-hand
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
autocalib demo --port 8772
```

在运行它的电脑打开 **http://127.0.0.1:8772/**。可切换装夹、训练、验证和完成阶段。回放下载的是“仅指标预览 YAML”，有明确标识且不含外参，不能用于控制机器人。

依赖采用 headless OpenCV，不需要桌面显示。ARM64 机器人若缺少相应 Python/FCL wheel，须按其已有 ROS 与厂商环境安装依赖，见[安装与配置](docs/configuration.md)。

## 在机器人上运行

当前包含 Ling Robotics / Anyverse ROS 2 接口适配器；它不是任意机械臂的即插即用驱动。新型号需要适配控制、反馈、URDF 和相机接口。厂商 SDK、URDF、网格、相机内参和现场外参不随本仓库分发。

1. 在机器人终端加载其现有 ROS 2 和厂商工作空间环境。
2. 复制并修改 `config/robots/example_head.yaml`：真实主机名、ROS 域、关节名、控制器、参考系、相机话题。
3. 核对标定板格长；测量夹持物尺寸和装夹位置，修改 `config/tools/default_held_object.yaml` 后才设 `geometry_confirmed: true`。公开模板默认未确认，接触例外默认关闭。
4. 先做只读检查：

```bash
autocalib doctor --robot config/robots/example_head.yaml --arm right
autocalib ui --robot config/robots/example_head.yaml --arm right --port 8772
```

确认配置后退出只读程序，再启动允许网页操作的工作台：

```bash
autocalib ui --robot config/robots/example_head.yaml --arm right --port 8772 --execute
```

源码目录也可用 `bash run.sh ui --execute ...`。**公开版无参数 `bash run.sh` 默认为只读**，与原现场启动脚本不同。即使指定 `--execute`，启动本身也不会移动机器人；由操作者完成装夹并在网页点击“自动采集”后开始。

远程访问需要在自己电脑的终端建立转发，或使用 VS Code 的“端口”面板转发 8772：

```bash
ssh -L 8772:127.0.0.1:8772 ROBOT_USER@ROBOT_HOST
```

服务绑定机器人本机回环地址；自己电脑的 `127.0.0.1` 只有在转发建立后才能访问。若使用其他端口（如 8872），启动参数和转发两端需一致。

## 每轮标定操作

1. 选择左臂或右臂。托住标定板，用对应夹爪按钮夹住夹持块；默认指令限力 **80 N**，后端仍检查实际硬件能力。显示的是设定值，不是测得的接触力。
2. 检查夹持稳定、物体位于已配置包络内、工作区已清空；勾选并点击“确认本轮装夹”。每轮都需要重新确认。
3. 保持头部、腰部、底盘与另一臂不动，完整图案进入相机红框。程序识别到板后，才可启用键盘微调。
4. 点击“自动采集”：默认 **30 组训练＋10 组独立验证**。候选姿态由可见性、逆运动学、限位、碰撞和可辨识性条件筛选，不机械复用其他机器人的关节角。
5. 完成后查看误差和外参，下载本轮 YAML。开合夹爪或改变装夹后需新建一轮。

| 键盘 | 末端动作 |
| --- | --- |
| W / S、A / D、Q / E | 参考系下 ±X、±Y、±Z |
| I / K、J / L、U / O | 绕 X、Y、Z 转动 |
| Space | 暂停 |
| Esc | 停稳、保存、计算并退出 |

手动运动松键、窗口失焦时停止；自动采集不依赖浏览器焦点。运动终态未知时程序拒绝新动作，应查明原动作状态，不能删掉未决记录强行继续。碰撞检查覆盖模型中的机器人和夹持物，**不会自动感知桌子或人员等外部障碍物**。

## 结果与原理

默认运行数据目录为当前目录下的 `.autocalib/`，可用 `--data-dir PATH` 或 `AUTOCALIB_DATA_DIR` 指定：

- `sessions/<robot>/eye_to_hand/<arm>/<session>/`：配置、图像、配对观测。
- `results/<session>/handeye.yaml`、`handeye.json`、`report.html`：独立轮次的最终结果。
- 会话的 `results` 为集中结果目录的相对链接，迁移时应一起保留。

`T_reference_camera` 将相机光学坐标转换到机器人参考坐标，平移单位米。头部示例参考系是 `head_pitch_link`，并非底盘；若要变换到底盘，还需当前机器人运动学。程序不会自动发布 TF 或修改机器人出厂参数。

详见[方法与坐标约定](docs/method.md)、[安装与配置](docs/configuration.md)、[验证与截图来源](docs/validation.md)。

## 开发检查

```bash
python -m pytest -q
node --test tests/browser_focus.test.cjs
autocalib simulate --data-dir .autocalib
python scripts/check_release.py
python -m build
```

单元测试使用合成观测和控制接口替身，不会驱动机器人。`tests/live*_smoke.py` 是需人工显式调用的现场只读检查，不由 pytest 默认收集。

## 许可与来源

代码沿用 [MIT License](LICENSE)。本版本基于用户提供的自动化标定流程与夹爪适配实现演进，并增加眼在手外求解、夹持板包络、网页装夹、双臂选择及结果管理；不是复用某一台机器人的旧外参。依赖和来源说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
