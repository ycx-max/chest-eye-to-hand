"""Metric target geometry shared by vision and view-aware motion planning."""
import math
import numpy as np


def positive(config, key, allow_zero=False):
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"标定板参数 {key} 必须是有限数值（单位米）")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"标定板参数 {key} 必须{'非负' if allow_zero else '大于零'}")
    return float(value)


def counts(config):
    values = [config.get(k) for k in ("cols", "rows")]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in values):
        raise ValueError("标定板行数和列数必须是至少为2的整数")
    return tuple(values)


def board_size(config):
    cols, rows = counts(config)
    family = config.get("family")
    if family == "checkerboard":
        square = positive(config, "square_length_m")
        if cols % 2 == rows % 2 or min(cols, rows) < 4:
            raise ValueError("无编码棋盘须一边奇数格、另一边偶数格")
        plate = positive(config, "physical_size_m")
        if plate < max(cols, rows)*square:
            raise ValueError("物理板尺寸小于棋盘图案")
        return plate, plate
    if family == "charuco":
        square = positive(config, "square_length_m")
        marker = positive(config, "marker_length_m")
        if marker >= square:
            raise ValueError("ChArUco码块边长必须小于方格边长")
        return cols*square, rows*square
    if family == "aprilgrid":
        marker = positive(config, "marker_length_m")
        gap = positive(config, "marker_separation_m", allow_zero=True)
        return cols*marker+(cols-1)*gap, rows*marker+(rows-1)*gap
    raise ValueError("不支持的标定板类型：" + str(family))


def board_outline(config):
    width, height = board_size(config)
    if config["family"] == "checkerboard":
        cols, rows = counts(config)
        square = positive(config, "square_length_m")
        x0 = -(width-cols*square)/2-square
        y0 = -(height-rows*square)/2-square
        return np.array([[x0,y0,0],[x0+width,y0,0],
                         [x0+width,y0+height,0],[x0,y0+height,0]], dtype=float)
    # Kalibr's black corner patches extend one inter-tag gap beyond the outer tags.
    pad = (positive(config, "marker_separation_m", allow_zero=True)
           if config["family"] == "aprilgrid" and config.get("symmetric_corners", True) else 0.)
    return np.array([[-pad,-pad,0], [width+pad,-pad,0],
                     [width+pad,height+pad,0], [-pad,height+pad,0]], dtype=np.float64)
