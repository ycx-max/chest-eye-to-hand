"""URDF kinematics and whole-path collision checks."""
from pathlib import Path
import struct
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

def vector(text, default):
    result = np.fromstring(text if text is not None else default, sep=" ")
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("URDF 向量无效")
    return result

def origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = vector(element.get("xyz"), "0 0 0")
        matrix[:3, :3] = Rotation.from_euler("xyz", vector(element.get("rpy"), "0 0 0")).as_matrix()
    return matrix

class Model:
    def __init__(self, xml):
        self.xml = xml
        tree = ET.fromstring(xml)
        self.links = {item.get("name"): item for item in tree.findall("link")}
        self.joints, self.parents = {}, {}
        for item in tree.findall("joint"):
            info = {
                "name": item.get("name"), "type": item.get("type"),
                "parent": item.find("parent").get("link"), "child": item.find("child").get("link"),
                "origin": origin(item.find("origin")),
                "axis": vector(item.find("axis").get("xyz") if item.find("axis") is not None else None, "1 0 0"),
                "limit": item.find("limit"), "mimic": item.find("mimic"),
            }
            self.joints[info["name"]] = info
            self.parents[info["child"]] = info
        roots = set(self.links) - set(self.parents)
        if len(roots) != 1:
            raise ValueError("URDF 必须为单根运动树")
        self.root = roots.pop()

    def transforms(self, positions, requested=None):
        cache = {self.root: np.eye(4)}
        def compute(link):
            if link in cache:
                return cache[link]
            joint = self.parents[link]
            movement = np.eye(4)
            if joint["type"] != "fixed":
                # /joint_states_tf publishes exact four-bar angles. As in the
                # vendor TF publisher, an explicit sample overrides the URDF fit.
                if joint["name"] in positions:
                    q = positions[joint["name"]]
                elif joint["mimic"] is not None:
                    mimic = joint["mimic"]
                    q = positions[mimic.get("joint")] * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))
                else:
                    q = positions[joint["name"]]
                if not np.isfinite(q):
                    raise ValueError("关节反馈无效")
                if joint["type"] in ("revolute", "continuous"):
                    movement[:3, :3] = Rotation.from_rotvec(joint["axis"] * q).as_matrix()
                elif joint["type"] == "prismatic":
                    movement[:3, 3] = joint["axis"] * q
                else:
                    raise ValueError("不支持的关节类型")
            cache[link] = compute(joint["parent"]) @ joint["origin"] @ movement
            return cache[link]
        for link in (self.links if requested is None else requested):
            compute(link)
        return cache

    def pose(self, positions, link, reference):
        transforms = self.transforms(positions, [link, reference])
        return np.linalg.inv(transforms[reference]) @ transforms[link]

    def bounds(self, names, margin):
        lower, upper, speeds = [], [], []
        for name in names:
            limit = self.joints[name]["limit"]
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError("缺少有限关节范围 " + name)
            lower.append(float(limit.get("lower")) + margin)
            upper.append(float(limit.get("upper")) - margin)
            speeds.append(float(limit.get("velocity")))
        return np.array(lower), np.array(upper), np.array(speeds)

    def rigid_root(self, link):
        while link in self.parents and self.parents[link]["type"] == "fixed":
            link = self.parents[link]["parent"]
        return link

    def rigidly_connected(self, a, b):
        return self.rigid_root(a) == self.rigid_root(b)

def mesh_vertices(path):
    data = Path(path).read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]:
        dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        return np.frombuffer(data, dtype=dtype, offset=84)["v"].reshape(-1, 3).astype(float)
    vertices = [[float(v) for v in line.split()[1:]] for line in data.decode().splitlines() if line.strip().startswith("vertex ")]
    array = np.array(vertices)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) % 3:
        raise ValueError("STL 格式无效")
    return array

def assembly_fingerprint(config, arm):
    return hashlib.sha256(json.dumps({'arm': arm, 'tool': config['tool'],
                                     'collision': config['collision']},
                                    sort_keys=True, allow_nan=False).encode()).hexdigest()


class Scene:
    def __init__(self, model, config, arm, reference, verified_assembly=None):
        import fcl
        from ament_index_python.packages import get_package_share_directory
        self.fcl, self.model, self.reference = fcl, model, reference
        self.entries = []
        self.local_bounds, self.world_bounds = {}, {}
        self.last_check = {'broadphase_skipped': 0, 'narrowphase_checks': 0}
        self.margin = config["collision"]["clearance_m"]
        for link, element in model.links.items():
            for collision in element.findall("collision"):
                shape = list(collision.find("geometry"))[0]
                if shape.tag == "mesh":
                    uri = shape.get("filename")
                    if uri.startswith("package://"):
                        package, relative = uri[10:].split("/", 1)
                        uri = str(Path(get_package_share_directory(package)) / relative)
                    vertices = mesh_vertices(uri.removeprefix("file://")) * vector(shape.get("scale"), "1 1 1")
                    if not len(vertices) or not np.isfinite(vertices).all():
                        raise ValueError('碰撞网格顶点无效')
                    geometry = fcl.BVHModel()
                    geometry.beginModel(len(vertices), len(vertices) // 3)
                    geometry.addSubModel(vertices, np.arange(len(vertices)).reshape(-1, 3))
                    geometry.endModel()
                    minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
                elif shape.tag == "box":
                    size = vector(shape.get("size"), "0 0 0")
                    geometry = fcl.Box(*size)
                    minimum, maximum = -size / 2, size / 2
                elif shape.tag == "sphere":
                    radius = float(shape.get("radius"))
                    geometry = fcl.Sphere(radius)
                    minimum, maximum = -np.full(3, radius), np.full(3, radius)
                elif shape.tag == "cylinder":
                    radius, length = float(shape.get("radius")), float(shape.get("length"))
                    geometry = fcl.Cylinder(radius, length)
                    half = np.array([radius, radius, length / 2])
                    minimum, maximum = -half, half
                else:
                    raise ValueError("不支持碰撞形状 " + shape.tag)
                if not np.isfinite(np.r_[minimum, maximum]).all() or np.any(minimum > maximum):
                    raise ValueError('碰撞包围盒无效')
                obj = fcl.CollisionObject(geometry)
                self.local_bounds[id(obj)] = ((minimum + maximum) / 2, (maximum - minimum) / 2)
                self.entries.append((link, origin(collision.find("origin")), obj))
        if not self.entries:
            raise ValueError("URDF 没有碰撞几何")
        self.pairs = []
        for i, (a, _, _) in enumerate(self.entries):
            for j, (b, _, _) in enumerate(self.entries[:i]):
                if not (a.startswith(arm + "_") or b.startswith(arm + "_")):
                    continue
                if not self.exempt(a, b):
                    self.pairs.append((i, j))
        self.tip = arm + "_arm_ee"
        self.touch = set(config["tool"]["touch_links"])
        self.tool = self.boxes(config["tool"]["boxes_ee"])
        self.obstacles = self.boxes(config["environment"]["boxes_reference"])
        self.assembly_config, self.assembly_arm = config, arm
        self.assembly_proof = verified_assembly
        self.assembly_pairs, self.assembly_baseline = set(), {}
        if verified_assembly is not None:
            allowed = {arm + '_gripper_left_parallel_bar_link', arm + '_gripper_right_parallel_bar_link'}
            block_bars = {arm + '_gripper_left_bar_link', arm + '_gripper_right_bar_link'}
            block_confirmation = config['tool'].get('fixed_block_linkage_confirmation')
            if block_confirmation and block_confirmation.get('operator_confirmed') is True:
                allowed |= block_bars
            if config['tool'].get('confirmation') != 'operator_visual' or config['tool']['attachment'] != 'gripper':
                raise ValueError('固定装配核对仅限人工视觉监测模式')
            if verified_assembly.get('config_sha256') != assembly_fingerprint(config, arm):
                raise ValueError('固定装配核对与配置不一致')
            for index, link in config['tool'].get('verified_fixed_pairs', []):
                if type(index) is not int or not 0 <= index < len(self.tool) or link not in allowed:
                    raise ValueError('固定装配核对不能扩展到其他部件')
                if link in block_bars and config['tool']['boxes_ee'][index].get('name') != 'gripping_block':
                    raise ValueError('活动连杆例外仅限已确认的小方块')
                self.assembly_pairs.add((index, link))

    def revoke_assembly(self):
        self.assembly_proof = None
        self.assembly_pairs.clear()
        self.assembly_baseline.clear()

    def validate_assembly(self, positions):
        if not self.assembly_pairs:
            return
        if self.assembly_proof is None or self.assembly_proof['config_sha256'] != assembly_fingerprint(self.assembly_config, self.assembly_arm):
            raise RuntimeError('固定装配核对已失效')
        links = {link for _, link in self.assembly_pairs}
        for link in links:
            joint = self.model.parents[link]
            if joint['name'] not in positions or not np.isfinite(positions[joint['name']]):
                raise RuntimeError('缺少夹爪连杆实际角度 ' + joint['name'])
        transforms = self.model.transforms(positions, [self.tip, *links])
        inverse_tip = np.linalg.inv(transforms[self.tip])
        for link in links:
            relative = inverse_tip @ transforms[link]
            baseline = self.assembly_baseline.get(link)
            if baseline is None:
                self.assembly_baseline[link] = relative.copy()
            else:
                gap = np.linalg.norm(relative[:3, 3] - baseline[:3, 3])
                angle = Rotation.from_matrix(baseline[:3, :3].T @ relative[:3, :3]).magnitude()
                if gap > .0002 or angle > np.deg2rad(.2):
                    raise RuntimeError('夹爪固定装配关系变化 ' + link)

    def exempt(self, a, b):
        ra, rb = self.model.rigid_root(a), self.model.rigid_root(b)
        if ra == rb:
            return True
        for child, parent in ((ra, rb), (rb, ra)):
            if child in self.model.parents and self.model.rigid_root(self.model.parents[child]["parent"]) == parent:
                return True
        # Intended internal contacts in the stationary gripper linkage.
        return any(a.startswith(side + "_gripper_") and b.startswith(side + "_gripper_") for side in ("left", "right"))

    def boxes(self, records):
        result = []
        for item in records:
            size, center = np.array(item["size_m"]), np.array(item["center_m"])
            if size.shape != (3,) or center.shape != (3,) or not np.isfinite(np.r_[size, center]).all() or np.any(size <= 0):
                raise ValueError("碰撞盒尺寸或中心无效")
            rpy = np.asarray(item.get("rpy_rad", [0., 0., 0.]), dtype=float)
            if rpy.shape != (3,) or not np.isfinite(rpy).all():
                raise ValueError("碰撞盒旋转无效")
            local = np.eye(4)
            local[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            local[:3, 3] = center
            obj = self.fcl.CollisionObject(self.fcl.Box(*size))
            self.local_bounds[id(obj)] = (np.zeros(3), size / 2)
            result.append((local, obj))
        return result

    def place(self, obj, matrix):
        obj.setTransform(self.fcl.Transform(matrix[:3, :3], matrix[:3, 3]))
        center, half = self.local_bounds[id(obj)]
        world_center = matrix[:3, :3] @ center + matrix[:3, 3]
        world_half = np.abs(matrix[:3, :3]) @ half
        if not np.isfinite(np.r_[world_center, world_half]).all() or np.any(world_half < 0):
            raise ValueError('世界坐标碰撞包围盒无效')
        self.world_bounds[id(obj)] = (world_center - world_half, world_center + world_half)

    def clear(self, a, b, label):
        # Distance between containing AABBs is a lower bound on the mesh distance.
        # Only skip pairs provably farther apart than the full clearance margin.
        low_a, high_a = self.world_bounds[id(a)]
        low_b, high_b = self.world_bounds[id(b)]
        separation = np.maximum(0., np.maximum(low_a - high_b, low_b - high_a))
        if float(separation @ separation) > (self.margin + 1e-9) ** 2:
            self.last_check['broadphase_skipped'] += 1
            return
        self.last_check['narrowphase_checks'] += 1
        if self.fcl.collide(a, b, self.fcl.CollisionRequest(), self.fcl.CollisionResult()) > 0:
            raise ValueError("预测碰撞 " + label)
        gap = self.fcl.distance(a, b, self.fcl.DistanceRequest(), self.fcl.DistanceResult())
        if not np.isfinite(gap) or gap < self.margin:
            raise ValueError("预测间隙不足 " + label)

    def check(self, positions):
        self.last_check = {'broadphase_skipped': 0, 'narrowphase_checks': 0}
        self.validate_assembly(positions)
        required = [link for link, _, _ in self.entries] + [self.tip, self.reference]
        transforms = self.model.transforms(positions, required)
        for link, local, obj in self.entries:
            self.place(obj, transforms[link] @ local)
        for i, j in self.pairs:
            self.clear(self.entries[i][2], self.entries[j][2], self.entries[i][0] + " / " + self.entries[j][0])
        for index, (local, obj) in enumerate(self.tool):
            self.place(obj, transforms[self.tip] @ local)
            for link, _, other in self.entries:
                if link not in self.touch and (index, link) not in self.assembly_pairs:
                    self.clear(obj, other, "持板包络 / " + link)
        for local, obj in self.obstacles:
            self.place(obj, transforms[self.reference] @ local)
            for link, _, other in self.entries:
                self.clear(obj, other, "工位障碍 / " + link)
            for _, tool in self.tool:
                self.clear(obj, tool, "工位障碍 / 持板包络")
