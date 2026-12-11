# 验证范围与预览来源

## 实机记录

预览选自 2026-12-11 的右臂完成会话：训练 30 组、独立验证 10 组，PARK 方法，验证位置 RMS 3.3367845 mm，角度 RMS 0.8001858°。完整统计在包内 `src/autocalib/resources/demo/recording.json`。

四张精选原始相机 PNG 来自该会话的 train/001、train/018、validation/005、validation/010。该 JSON 记录其 SHA-256、样本类别和编号；未发布整套会话、关节角、相机内参或真实外参矩阵。

README 截图通过公开版网页的只读回放模式截取，不是合成相机图像。装夹阶段是界面示意；训练与验证阶段的计数按所选记录展示；完成页使用保存的真实报告。截图时未操作机器人。回放的装夹指示仅辅助说明工作流，不构成历史夹爪遥测重建。

`autocalib demo` 仅提供本地 GET 预览、静态资源及指标 YAML 下载，所有 POST 被拒绝。其运行不构造机器人适配器。若下载 YAML，文件名和字段均标识 preview_only，不能替代现场标定参数。

## 已验证与未验证

- 右臂原现场程序有完整 30＋10 实机运行记录。
- 左侧已验证接口、侧别切换和只读流程，尚未完成完整带板自动标定。
- 公开化的路径、安装资源、未决状态共享和只读回放调整做离线测试；没有据此宣称重新完成实机验证。
- 测试覆盖眼在手外矩阵方向、合成外参恢复、独立验证、棋盘检测、碰撞包络、运动事务、网页控制和历史下载。
- ROS 消息单元测试使用最小接口替身；真实厂商消息 ABI、驱动和控制器行为仍需在部署机器人上核对。
- robot_self 碰撞域不包含未建模的桌面、人员、线缆等环境对象。

## 本地验证命令

```bash
python -m pytest -q
node --test tests/browser_focus.test.cjs
autocalib simulate --data-dir .autocalib
python scripts/check_release.py
python -m build
```

构建 wheel 后应在源码目录外验证 `autocalib demo` 和 `autocalib simulate`，确保静态页面、模板与精选预览资源确实包含在发行包里。完整会话、日志、控制锁和真实外参不得作为发布素材。

截图文件见 docs/screenshots；公开发布检查仅放行这些预览图和四张精选回放帧，不放行其他相机日志。
