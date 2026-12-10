# Chest Eye-to-Hand · 胸部相机眼在手外标定

将固定胸部相机与左臂末端的观测配对，自动完成 **30 个训练姿态 + 10 个独立验证姿态**，导出视觉抓取可读取的 YAML。采用 MIT 许可证。

每次从当前装夹重新观测、规划和检查路径。复用的是程序与相对采样策略，不是某台机器人的绝对关节轨迹。

## v0.1 支持范围

| 项目 | 支持条件 |
| --- | --- |
| 机器人 | K15 Air 系列、七关节左臂、厂家 Anyverse ROS 2 接口 |
| 软件栈 | Ubuntu 24.04 / ROS 2 Jazzy；原型所用 `anyverse_robot_msgs` 为 0.66.8 |
| 相机 | 固定胸部彩色相机，原始图像和匹配 CameraInfo |
| 标定板 | DFOptix Q12-150-10，12×9 方格、11×8 内角点、10 mm 格长、150 mm 方板 |
| 坐标系 | `chest_camera_color_optical_frame → waist_yaw_link`；左末端 `left_arm_ee` |
| 运动接口 | 厂家已经运行的 `left_arm_trajectory_controller/follow_joint_trajectory` |
| 工位 | 标定板与左夹爪刚性固定；右夹爪空载；腰部、头部、其他关节保持固定 |

同规格机器人仍需填写本机 hostname、ROS domain，并核对真实 URDF、夹爪安装、夹具尺寸、相机规划初值和工位。软件拒绝使用占位夹爪模型；精细 CAD 也可以由经过核对、覆盖实物的保守模型替代，但本程序不会自动猜测安装坐标。

**验证边界：** 采集策略来源于已完成的左臂实机流程；这个独立发行版经过合成数据、模拟规划和故障测试，尚未重新执行一轮实机 40 点，也未在其他机器上验证。详见 [验证说明](docs/validation.md)。

## 无机器人先体验

在 Linux、Python 3.10 或更高版本环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
handeye demo --workdir runs/demo
```

它生成独立的 30＋10 合成数据、冻结结果和 `runs/demo/synthetic_session/calibration.yaml`，不导入 ROS、不连接机器人、不发运动。再次运行请换一个输出目录，防止覆盖数据。

## 在机器人上使用

### 1. 准备依赖

首先确保厂家 ROS、驱动、控制器、相机和机器人描述已正常启动。厂家 SDK、消息包、URDF 和 STL **不包含在本仓库中**，需要用户已有的合法安装。

可用系统已有科学计算库建立环境：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -e .
```

运行时需要 NumPy、SciPy、PyYAML、带相应功能的 OpenCV、python-fcl，以及厂家 ROS 消息。依赖说明与环境脚本见 [安装说明](docs/installation.md)。不要为了安装本项目升级机器人整套系统或厂家软件。

### 2. 生成并填写本机配置

```bash
handeye init --output robot.local.yaml
```

编辑 `robot.local.yaml`：

- 填写 `robot.hostname`（机器人终端运行 `hostname` 获取）和厂家配置的 `robot.domain`。
- 检查左右夹爪安装、机器人碰撞模型、胸相机与参考系的刚性连接后，设置 `robot.geometry_verified: true`。
- 在 `fixture.boxes_board` 中添加**标定板、盒子、小方块和突出的附件**，测量核对后设置 `fixture.verified: true`。
- 确认右夹爪空载与工位清空后设置 `environment.other_gripper_empty_confirmed` 和 `environment.confirmed_clear`。
- 核对相机的规划初值。默认读取已核对的 URDF；也可以显式填写独立获得的 `T_reference_camera` 初值。这个初值只参与规划，不作为新一轮的标定结果。

配置模板默认只有板实体的示例尺寸，不能替代实际夹具测量。板坐标系、包络示例和参数表见 [配置说明](docs/configuration.md)。

### 3. 只读检查与预览

```bash
bash scripts/robot_env.sh doctor --config robot.local.yaml
bash scripts/robot_env.sh preview --config robot.local.yaml --port 8780
```

`doctor` 不清错、不松闸、不同步控制目标。任一检查失败时，先按报告修正对应问题。

预览只提供相机和状态。远程浏览时，将电脑的 8780 转发到机器人 `127.0.0.1:8780`，再在电脑打开 `http://127.0.0.1:8780/`；本地与远端端口保持相同。

用厂家工具把已夹稳的板放到胸部相机中央附近，保证整板清晰入画。完成后退出其他运动控制源，保持当前装夹，操作员在场并可使用实体急停。

### 4. 生成当前装夹的新计划

```bash
bash scripts/robot_env.sh plan --config robot.local.yaml --workdir runs
```

这一步**不移动机器人**。程序筛选多轴旋转、三层深度的候选，并检查每次转场的限位、全路径碰撞、完整板视野和工具扫掠。成功后输出实际的 `runs/plans/.../plan.json` 路径以及规划用的 `anchor.png`。

规划找不到足够的 40 个姿态时会退出，不会自动降低检查标准。新机器人、重新夹板、换相机/内参、改变身体姿态或工位后，都要重新规划。

### 5. 明确启动自动采集

把下列路径替换成上一步输出的真实路径：

```bash
bash scripts/robot_env.sh run --config robot.local.yaml --workdir runs \
  --plan runs/plans/实际目录/plan.json --execute
```

`--execute` 表示操作者已核对当前装夹和工位未变化、现场可监督，允许左臂运动。执行前再次核验计划、起点、完整角点、配置、URDF 以及碰撞网格内容。计划有效期最多 30 分钟。

每个姿态执行成功后至少等待 4 秒，检查持续关节稳定性，再记录 7 张不同时间戳的图像。拍摄期间仍监测关节与角点晃动；7 张图只算一个姿态。详见 [采集与算法](docs/method.md)。

前 30 个姿态完成后冻结 PARK 结果，之后 10 个验证姿态不参与拟合、算法选择或姿态挑选。完成后保持最后姿态，不自动回原位，也不打开夹爪。

### 6. 查看、停止和导出

另一个终端可运行：

```bash
handeye status --workdir runs
handeye stop --workdir runs
```

`status` 显示最近保存的运行状态。`stop` 请求取消本程序的动作，不是实体急停。中途失败保留全部已有数据，v0.1 不自动续跑或重发动作。动作终态未知时会保留跨目录的阻塞标记；见 [故障处理](docs/troubleshooting.md)。

正常完成会话写入 `runs/sessions/left/实际会话目录/`：

| 文件/目录 | 用途 |
| --- | --- |
| `calibration.yaml` | 给视觉抓取程序的最终交付 |
| `frozen_training.json` | 仅 30 个训练姿态求解的冻结结果 |
| `validation.json`、`result.json` | 独立验证统计与汇总 |
| `samples/train`、`samples/validation` | 每姿态的代表图像和有效测量 |
| `capture_bursts` | 每组 7 帧、关节、角点、时间戳与拒绝原因 |
| `executed_plan.json`、`motion_receipts.json` | 计划和每段实际控制器回执 |
| `recorded_poses.json` | 实际采集位姿记录，仅供审计 |

也可离线重新核验、导出：

```bash
handeye evaluate --session runs/sessions/left/实际会话目录
handeye export --session runs/sessions/left/实际会话目录 --output calibration.yaml
```

验证未达到默认 2 mm / 0.5° 一致性门槛时仍可导出，YAML 会明确标记失败。该指标不是外部测量的绝对抓取精度。使用方法见 [结果格式](docs/output.md) 和 [读取示例](examples/use_calibration.py)。

## 开发与发布

```bash
python -m pip install -e '.[dev,robot]'
python -m pytest -q
python -m build
python scripts/release.py
```

自动测试均使用合成图像、数学模型或模拟对象，不控制真实机器人。CI 配置在 [.github/workflows/ci.yml](.github/workflows/ci.yml)。

`scripts/release.py` 使用文件允许清单生成源码 ZIP，并扫描 ZIP、sdist、wheel 中的现场身份串和运行数据。不要提交自己的 `robot.local.yaml`、相机图片、会话数据、厂商 SDK 或机器人模型。

MIT 授权只覆盖本项目代码；[第三方依赖说明](THIRD_PARTY_NOTICES.md)中的厂商及开源依赖各自适用其许可证。
