"""Explicit arm profiles for one shared robot/chest-camera connection."""
import copy
import json
from pathlib import Path


def validate_profiles(config, arm, additional=None):
    profiles = {arm: copy.deepcopy(config)}
    for other, candidate in (additional or {}).items():
        if other not in ('left', 'right') or other == arm:
            raise ValueError('侧别配置重复或无效')
        if candidate.get('tool', {}).get('arm') != other:
            raise ValueError('侧别配置与 tool.arm 不一致')
        # The transport and preview remain shared; their settings cannot change on switching.
        for key in ('robot', 'board', 'motion'):
            if candidate.get(key) != config.get(key):
                raise ValueError('左右配置的共享参数不同：' + key)
        profiles[other] = copy.deepcopy(candidate)
    return profiles


def load_additional(paths, config, arm):
    profiles = {}
    for filename in paths:
        candidate = json.loads(Path(filename).read_text())
        other = candidate.get('tool', {}).get('arm')
        if other in profiles or other == arm:
            raise ValueError('侧别配置重复')
        profiles[other] = candidate
    validate_profiles(config, arm, profiles)
    return profiles


def transport_config(config, arm, additional=None):
    profiles = validate_profiles(config, arm, additional)
    connection = copy.deepcopy(config)
    connection['gripper_by_arm'] = {side: copy.deepcopy(profile.get('gripper', {}))
                                    for side, profile in profiles.items()}
    return connection
