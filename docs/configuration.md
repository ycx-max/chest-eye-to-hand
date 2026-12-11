# 安装与配置

## 环境边界

离线回放、解算和单元测试不需要 ROS。实机运行需要已有 ROS 2 环境中的 rclpy、ament_index_python，以及 sensor_msgs、std_msgs、action_msgs、tf2_msgs、control_msgs、trajectory_msgs、unique_identifier_msgs、std_srvs、rcl_interfaces 和厂商 anyverse_robot_msgs。

在已加载厂商环境的终端里，可创建 `python3 -m venv --system-site-packages .venv`，再安装本项目。ROS Python 的 ABI 必须与所用 Python 一致。系统已装 OpenCV 时不要混装多个提供 cv2 的 pip 发行包；由机器人维护者统一环境。无需为本项目升级机器人操作系统。

`python-fcl==0.7.0.11` 是碰撞检查依赖。没有适配平台的 wheel 时需具备 FCL、OctoMap、Eigen 和编译环境，或使用厂商兼容环境；不能通过跳过碰撞检测代替依赖安装。

## 机器人 YAML

从 `config/robots/example_head.yaml` 复制一个配置，并逐项核对：

| 配置 | 含义 |
| --- | --- |
| id | 本地会话命名标识，只允许字母、数字、横线和下划线 |
| expected_hostname | 实际机器人主机名；占位值会被拒绝 |
| ros_domain_id | 必须与终端 ROS_DOMAIN_ID 一致 |
| joint_state_topic / monitored_groups | 实测关节状态与故障反馈 |
| arms | 左右关节名、末端、参考系、轨迹控制器和夹爪 |
| cameras | RGB 图像、CameraInfo、光学坐标系 |
| camera_by_mode.eye_to_hand | 当前控制组使用的相机配置键，与 cameras 中对应条目一致 |
| fixed_joints | 标定中必须保持不变的头部、腰部和另一臂关节 |
| board_file / tool_file | 标定板与夹持物配置路径 |
| calibration | 训练、验证数量和候选姿态范围 |

相机可安装在机器人本体或外部支架上，关键是采集期间与所选参考系保持固定关系；头部、胸部只是附带示例。当前驱动使用 left/right 两个控制组，其他机器人或控制组命名需适配接口。

例如用胸部相机时，将两侧 `camera_by_mode.eye_to_hand` 改为 `chest`，并选一个与胸部相机刚性固定的参考系。不能只更改网页显示名称。代码从运行中的 `/robot_description` 读取模型，使用已安装 ROS 包解析 mesh 路径。

相对配置引用按当前配置所在目录、当前工作目录、源码根目录、包内资源查找。自定义配置建议把引用文件放在其旁边或使用绝对路径，避免误加载其他同名模板。发布包内保留一份模板，以支持离开源码目录后运行。

## 标定板和装夹包络

默认 DFOptix Q12-150-10：12×9 个格子、11×8 个内角点、名义格长 10 mm、外形边长 150 mm。注意 OpenCV 内角点数量与格子数量不同。实测格长后更新 `square_length_m` 和 `dimensions_measured`，不能凭外形尺寸代替格长。

ChArUco 和 AprilGrid 的板配置也保留在 config/boards 中；需要相符的真实图案、字典、尺寸和检测阈值。

`default_held_object.yaml` 提供三个有方向的示例长方体。它来自原夹持物包络，**不是新装夹通用的默认尺寸**。所有 size_m、center_m、rpy_rad 都相对于所选机械臂末端坐标系；尺寸单位米、角度弧度。测量并覆盖实际盒子、板、夹持块等之后，才将 geometry_confirmed 设为 true。左右安装坐标或夹取方向不同，需分别提供几何文件；可使用 `--tool-geometry PATH`。

contact_profile 默认禁用：除了配置明确列出的夹指接触，附着物仍参与碰撞检测。只有确认“保守包络在模型里重叠，但实物没有干涉”的具体接触对，才可配置精确的 box index/link 配对并启用。程序会记录当前夹宽、连杆相对末端、固定关节和工作区锚点，持续检查变化；不是关闭整体碰撞检查。

默认确认装夹后的带载上限为 0.025 rad/s、0.08 rad/s²、0.3 rad/s³；任一包络角点相对锚点位移上限 80 mm。这是原适配器的保守工作区约束，不是新机器人全工作区保证。路径还需通过 URDF 限位、腕部约束和碰撞检查。

## 控制与并发

手臂通过厂商 ROS 2 FollowJointTrajectory 接口；适配器检查控制器插值能力，发送含时间和导数的轨迹。夹爪夹紧调用 Grasp、张开调用 GripperCommand，因此时序和反馈语义不同。设定夹持力以硬件能力为界；80 N 不是所有夹持物都适用的建议值。

同一操作系统用户、主机与 ROS 域共享占用锁和未决动作记录，不因换目录或更改显示 id 而创建另一套。不同用户、不同控制软件之间仍需统一管理；共享锁只能约束配合该锁的程序。可在 motion.lock_paths / external_pending_paths 添加其他项目的协作锁和未决记录路径。

未决记录位于系统临时目录下 `autocalib-<uid>-<identity>/`，包含机械臂和夹爪各自的目标状态。正常结束会按动作终态清理；异常时须核对控制器结果与反馈，不能删除文件绕过检查。

## 端口与启动

默认端口 8772，回环绑定；`--port 8872` 可改为 8872。机器人终端运行程序，自己电脑建立 SSH 端口转发并打开 localhost。单纯登录 SSH 不等于转发已经建立。“拒绝跨站请求”应检查访问域名、端口和转发是否一致，不要关闭服务端来源校验。

`--execute` 允许网页发起动作；`--dry-run` 或未指定 execute 均为只读。两者不能同时使用。网页可以切换左右臂，但采集期间不能切换；另一臂须空载并保持固定。

`--resume-session PATH` 仅用于本版本兼容且装夹、配置保持一致的未完成训练会话；恢复后先暂停，不会立即运动。旧项目会话不应直接混入新一轮。
