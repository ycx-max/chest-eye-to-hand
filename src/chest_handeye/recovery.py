"""Narrow, audited recovery of an unfrozen manual training session."""
import copy
import hashlib
import json
from pathlib import Path
import time

from .workflow import hash_data, write_json


def audit_training_session(flow, path):
    folder = Path(path).resolve()
    allowed = (flow.root / 'sessions' / flow.arm).resolve()
    if not folder.is_relative_to(allowed) or folder == allowed:
        raise ValueError('恢复路径必须位于本侧会话目录')
    if not flow.manual_mount or flow.config['tool'].get('visual_displacement_policy') != 'warn':
        raise ValueError('此恢复方式仅用于人工确认、视觉位移仅提示模式')
    files = {}
    def read(relative):
        target = (folder / relative).resolve()
        if not target.is_relative_to(folder):
            raise ValueError('会话文件路径越界')
        raw = target.read_bytes()
        files[str(relative)] = hashlib.sha256(raw).hexdigest()
        return raw
    manifest = json.loads(read('session.json'))
    if manifest['mode'] != 'eye_to_hand' or manifest['arm'] != flow.arm:
        raise ValueError('会话模式或侧别不一致')
    old, current = copy.deepcopy(manifest['config']), copy.deepcopy(flow.config)
    old['tool'].pop('visual_displacement_policy', None)
    current['tool'].pop('visual_displacement_policy', None)
    if old != current:
        raise ValueError('除视觉位移提示策略外，恢复不得改变原配置')
    expected_frames = {'reference': flow.reference, 'ee': flow.tip,
                       'camera': flow.config['robot']['camera_frame']}
    if manifest['frames'] != expected_frames:
        raise ValueError('会话坐标系不一致')
    model_bytes = read('robot.urdf')
    if hashlib.sha256(model_bytes).hexdigest() != manifest['robot_model_sha256']:
        raise ValueError('保存的机器人模型校验失败')
    if hashlib.sha256(flow.robot.model.xml.encode()).hexdigest() != manifest['robot_model_sha256']:
        raise ValueError('当前机器人模型与原会话不一致')
    if any((folder / p).exists() for p in ('frozen_training.json', 'result.json')):
        raise ValueError('此恢复方式不处理已冻结或已求解的会话')
    if list((folder / 'samples/validation').glob('*.json')):
        raise ValueError('此恢复方式仅处理训练阶段')
    _, camera, _ = flow.robot.frame()
    if hash_data(camera) != hash_data(manifest['camera']):
        raise ValueError('胸部相机参数与原会话不一致')
    events = []
    event_path = folder / 'events.jsonl'
    if event_path.exists():
        events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()]
    for event in events:
        if event['event'] in ('mount_invalidated', 'gripper_finished'):
            raise ValueError('会话中有夹爪操作，不能以视觉误判恢复原数据')
        if event['event'] == 'manual_mount_revoked' and not event.get('reason', '').startswith('标定板相对夹爪发生位移'):
            raise ValueError('会话还发生了其他装夹异常，不能按视觉位移提示恢复')
    samples = []
    for index, p in enumerate(sorted((folder / 'samples/train').glob('*.json')), 1):
        row = json.loads(read(p.relative_to(folder)))
        if p.name != '%03d.json' % index or row['index'] != index or row['split'] != 'train':
            raise ValueError('训练样本编号或用途不连续')
        if row['camera_sha256'] != hash_data(camera):
            raise ValueError('训练样本相机参数校验失败')
        image = read(row['image'])
        if hashlib.sha256(image).hexdigest() != row['image_sha256']:
            raise ValueError('训练样本图像校验失败')
        samples.append(row)
    if not samples:
        raise ValueError('没有可恢复的训练样本')
    selected = set(flow.names)
    fixed = {n: p for n, p in samples[0]['joints'].items()
             if n not in selected and n in flow.robot.model.joints
             and flow.robot.model.joints[n]['type'] != 'fixed'}
    actual = flow.robot.snapshot()['positions']
    for positions in [sample['joints'] for sample in samples] + [actual]:
        for name, value in fixed.items():
            if name not in positions or abs(positions[name] - value) > .006:
                raise ValueError('固定身体或夹爪关节与原会话不一致：' + name)
    original = manifest['manual_mount_confirmation']
    grip = flow.robot.gripper(flow.arm)
    if grip['moving'] or abs(grip['width'] - original['width_m']) > .0005:
        raise ValueError('夹爪开度与原会话不一致')
    return {'folder': folder, 'manifest': manifest, 'samples': samples, 'fixed': fixed,
            'files_sha256': files, 'grip': grip}


def load_training_session(flow, path):
    if flow.session is not None or flow.motion_enabled:
        raise ValueError('只能在尚未启用运动的新进程中加载会话')
    data = audit_training_session(flow, path)
    flow.session = data['folder']
    flow.samples = {'train': data['samples'], 'validation': []}
    flow.result = None
    flow.fixed = data['fixed']
    flow.grip_width = data['manifest']['manual_mount_confirmation']['width_m']
    flow.camera_signature = hash_data(data['manifest']['camera'])
    flow.resume_context = {'manifest': data['manifest'], 'files_sha256': data['files_sha256']}
    flow.session_invalid = True
    flow.session_invalid_reason = '原数据已加载，等待按人工确认恢复装夹连续性'
    flow.message = '已加载 %d 条训练样本；未发送运动指令。' % len(data['samples'])
    flow.event('training_session_loaded', count=len(data['samples']), motion_sent=False)


def confirm_continuity(flow, confirmed):
    if not confirmed:
        raise ValueError('恢复采样需明确确认装夹未改变')
    if flow.resume_context is None or not flow.session_invalid:
        raise ValueError('当前没有等待恢复的训练会话')
    if not flow.motion_enabled:
        raise ValueError('请先完成当前人工装夹确认和监测检查')
    flow.check_manual_mount()
    flow.stationary()
    data = audit_training_session(flow, flow.session)
    if data['files_sha256'] != flow.resume_context['files_sha256']:
        raise ValueError('加载后原始样本发生变化，拒绝恢复')
    metrics = flow.check_manual_mount()
    record = {'time': time.time(), 'operator_confirmed_mount_unchanged': True,
              'visual_displacement_policy': 'warn', 'continuity_verified_by': 'operator_confirmation',
              'counts': {k: len(v) for k, v in flow.samples.items()},
              'original_files_sha256': data['files_sha256'], 'current_visual_metrics': metrics,
              'raw_gripper': data['grip'], 'arm_trajectory_sent': False, 'gripper_command_sent': False}
    write_json(flow.session / ('resume_%d.json' % time.time_ns()), record)
    flow.fixed = data['fixed']
    flow.session_invalid = False
    flow.session_invalid_reason = ''
    flow.event('operator_confirmed_mount_unchanged', count=len(flow.samples['train']),
               visual_displacement_policy='warn', current_visual_metrics=metrics)
    flow.message = '已保留 %d 条训练样本，可继续记录；腕相机位移估计仅提示。' % len(flow.samples['train'])
