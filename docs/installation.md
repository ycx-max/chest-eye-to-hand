# 安装

## 机器人端

需要厂家已安装并启动 ROS 2 Jazzy、Anyverse 驱动和消息包、joint_trajectory_controller、相机发布器、robot_description/TF。

原型检查到的 `anyverse_robot_msgs` 版本为 0.66.8，其包声明为 Proprietary。本项目仅调用其接口，不复制消息定义、SDK、URDF 或 STL。其他版本需要用户对照接口并运行 doctor，不承诺二进制兼容。

`scripts/robot_env.sh` 默认读取：

- `/opt/ros/jazzy/setup.bash`
- `/opt/anyverse-robot/ros2/setup.bash`
- 已存在时读取 `/usr/share/anyverse-robot-ros2/dds-client-env.sh`

非默认安装路径可以设置 `HANDEYE_ROS_SETUP`、`HANDEYE_VENDOR_SETUP`、`HANDEYE_DDS_SETUP`。这些只选择已安装环境，不安装或修改驱动。

如果机器人已有 NumPy、SciPy、OpenCV、PyYAML、python-fcl，可直接使用环境脚本。它优先使用本仓库的 .venv，否则使用 /usr/bin/python3，并把 src 加入模块搜索路径。

若需要隔离安装：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -e .
```

先检查现有依赖，缺失时只在这个虚拟环境中安装对应软件包。不要覆盖厂家全局 Python，也不要执行机器人系统 upgrade。不要同时安装多个提供 cv2 的 pip 包。

## 纯软件测试环境

纯软件演示不需要 ROS 或 python-fcl：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
handeye demo --workdir runs/demo
```

完整测试包含 FCL 碰撞边界测试：

```bash
python -m pip install -e '.[dev,robot]'
python -m pytest -q
```

FCL 若没有匹配平台的 wheel，需按该项目的安装说明准备本机依赖。本仓库不重新分发第三方二进制。

## 网络

程序网页只监听 127.0.0.1。需要从电脑访问时建立 SSH 本地端口转发。使用相同的本地/远端端口，例如 8780；SSH 网关环境按自己的账号、网关和端口配置。浏览器与 SSH 都运行在电脑上，ROS 程序运行在机器人上。

不把网页暴露到公网，不需要修改同源检查。
