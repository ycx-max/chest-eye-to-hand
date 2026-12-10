# 第三方依赖

本项目代码采用 MIT。下面的软件需要用户另行安装，各自仍受其上游许可证约束；本发行包不包含它们的源码、二进制、SDK、URDF 或 STL。

- [NumPy](https://numpy.org/)：数组运算。
- [SciPy](https://scipy.org/)：旋转平均与数值逆解。
- [OpenCV](https://opencv.org/) / [opencv-python wheels](https://github.com/opencv/opencv-python)：棋盘检测、PnP、手眼求解、图像处理。
- [PyYAML](https://pyyaml.org/)：配置与结果格式。
- [python-fcl](https://github.com/BerkeleyAutomation/python-fcl) / [FCL](https://github.com/flexible-collision-library/fcl)：碰撞与距离计算。
- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) 与 [ros2_controllers](https://control.ros.org/jazzy/index.html)：通信和轨迹执行。
- 厂家 Anyverse ROS 包与驱动：需要用户已安装的厂商软件。原型环境的 anyverse_robot_msgs 0.66.8 的 package.xml 声明为 Proprietary。MIT 不授予该厂家软件或其模型的再分发权利。

运行时读取的模型和采集数据进入用户自己的 runs 目录，不属于本项目的公共发行内容。用户发布自己的数据集前应单独审核其中的画面、设备标识与厂商资源。
