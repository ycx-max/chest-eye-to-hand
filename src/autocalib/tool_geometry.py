"""Physical envelope expressed in the selected URDF end-effector frame."""
import numpy as np
from .vision.geometry import board_outline
from scipy.spatial.transform import Rotation

def box_transform(box):
    center=np.asarray(box["center_m"],dtype=float)
    rpy=np.asarray(box.get("rpy_rad",[0.,0.,0.]),dtype=float)
    if center.shape!=(3,) or rpy.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(rpy).all():
        raise ValueError("实体包络中心和rpy_rad须为三个有限数值")
    pose=np.eye(4)
    pose[:3,:3]=Rotation.from_euler("xyz",rpy).as_matrix()
    pose[:3,3]=center
    return pose



def collision_boxes(tool):
    if not tool.get("geometry_confirmed"):
        raise ValueError("请先填写并确认标定板、背板及夹持柄实体包络 tool.ee_collision_boxes")
    if tool.get("attachment", "gripper") not in ("gripper", "bolted"):
        raise ValueError("tool.attachment 只能为 gripper 或 bolted")
    boxes = tool.get("ee_collision_boxes", [])
    if not boxes:
        raise ValueError("缺少实体包络 tool.ee_collision_boxes")
    for box in boxes:
        box_transform(box)
        size = np.asarray(box["size_m"], dtype=float)
        center = np.asarray(box["center_m"], dtype=float)
        if (size.shape != (3,) or center.shape != (3,)
                or not np.isfinite(size).all() or not np.isfinite(center).all()
                or np.any(size <= 0)):
            raise ValueError("实体包络尺寸须为三个正数，中心须为三个有限数，单位米")
    return boxes


def check_board_inside(T_ee_board, board_config, boxes):
    # Sample the planar target surface. The measured envelope must also cover
    # backing/handle/fasteners, which cannot be inferred from target pixels.
    corners = board_outline(board_config)
    surface = np.array([
        corners[0] + u * (corners[1] - corners[0]) + v * (corners[3] - corners[0])
        for u in np.linspace(0, 1, 9) for v in np.linspace(0, 1, 9)
    ])
    points = surface @ T_ee_board[:3, :3].T + T_ee_board[:3, 3]
    inside = np.zeros(len(points), dtype=bool)
    for box in boxes:
        half_size = np.asarray(box["size_m"]) / 2
        pose=box_transform(box)
        local=(points-pose[:3,3]) @ pose[:3,:3]
        inside |= np.all(np.abs(local) <= half_size + 1e-6, axis=1)
    if not inside.all():
        raise ValueError("估计的标定板超出已配置末端包络；请核对夹持方式、包络及名义相机安装位置")
