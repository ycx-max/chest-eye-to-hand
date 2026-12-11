from dataclasses import dataclass
from copy import deepcopy
from .calibration.modes import create_mode
from .contracts import RobotState,Camera,MotionController,Gripper,RobotModel

@dataclass
class Hardware:
    state:RobotState
    camera:Camera
    motion:MotionController
    gripper:Gripper
    model:RobotModel
    resolve_mesh:object
    close:object

def resolve_config(config, arm, mode=None):
    config=deepcopy(config)
    selected_mode=mode or config["calibration"].get("mode","eye_in_hand")
    create_mode(selected_mode)  # Reserved modes fail before connecting any hardware.
    if arm not in config["arms"]:raise ValueError("未知机械臂："+arm)
    camera_key=config["arms"][arm]["camera_by_mode"].get(selected_mode)
    if camera_key not in config["cameras"]:raise ValueError("当前侧/模式缺少相机配置")
    config["calibration"]["mode"]=selected_mode
    config["selected_arm"]=arm
    config["camera_key"]=camera_key
    config["camera"]=deepcopy(config["cameras"][camera_key])
    return config

def create(config,arm,dry_run=True):
    if config.get("selected_arm")!=arm:raise ValueError("机械臂与已选相机配置不一致")
    if config["adapter"]!="kitt58":raise ValueError("尚未实现该本体适配器："+config["adapter"])
    from .adapters.kitt58 import Kitt58
    adapter=Kitt58(config,arm,dry_run=dry_run)
    return Hardware(adapter,adapter,adapter,adapter,adapter.model,adapter.resolve_mesh,adapter.close)

def arm_config(config,arm):
    """Bind the default envelope to the selected same-model gripper; runtime verifies the rigid mounting."""
    c=resolve_config(config,arm,"eye_to_hand")
    c.pop("run_grasp",None)
    tool=c["tool"]
    if tool.get("profile_id")=="example_held_board":
        tool.update(arm=arm,end_effector_frame=c["arms"][arm]["end_effector_frame"])
    elif tool.get("arm",arm)!=arm:
        raise ValueError("自定义包络属于另一机械臂，请先配置该侧包络")
    tool["mount_confirmed"]=False
    return c
