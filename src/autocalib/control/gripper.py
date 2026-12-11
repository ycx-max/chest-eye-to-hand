"""Adapted from ycx/head_gripper_web/eth/gripper.py; persistent goal receipts added."""
import math
import threading
import time


def checked_request(caps, operation, width_m, force_n):
    if operation not in ('open', 'grasp'):
        raise ValueError('夹爪操作无效')
    width, force = float(width_m), float(force_n)
    if not math.isfinite(width) or not caps['min_width'] <= width <= caps['max_width']:
        raise ValueError('目标开度超出夹爪实际行程')
    force_limit = min(caps['max_force'], caps.get('command_max_force_n', caps['max_force']))
    if not math.isfinite(force) or not caps['min_force'] <= force <= force_limit:
        raise ValueError('夹持力超出当前允许范围 %.1f–%.1f N' % (caps['min_force'], force_limit))
    if 'command' not in caps['features'] or 'force_limit' not in caps['features']:
        raise ValueError('当前夹爪不支持所需的位置或限力控制')
    if operation == 'grasp' and 'grasp_detection' not in caps['features']:
        raise ValueError('当前夹爪不支持抓持状态检测')
    speed = float(caps.get('closing_speed_m_s', caps['min_speed']))
    if not math.isfinite(speed) or not caps['min_speed'] <= speed <= caps['max_speed']:
        raise ValueError('夹持速度超出硬件范围')
    return width, force, speed


class GripperControl:
    def __init__(self, node, arm, state, capabilities, wait, transaction):
        from rclpy.action import ActionClient
        from control_msgs.action import GripperCommand
        from anyverse_robot_msgs.action import Grasp
        from std_srvs.srv import Trigger
        self.node, self.arm = node, arm
        self.transaction = transaction
        self.state, self.capabilities, self.wait = state, capabilities, wait
        self.types = {'open': GripperCommand, 'grasp': Grasp}
        self.clients = {
            'open': ActionClient(node, GripperCommand, '/' + arm + '_gripper/gripper_command'),
            'grasp': ActionClient(node, Grasp, '/' + arm + '_gripper/grasp'),
        }
        self.stop_client = node.create_client(Trigger, '/' + arm + '_gripper/stop')
        self.stop_request_type = Trigger.Request
        self.lock = threading.RLock()
        self.pending = self.handle = self.result_future = None
        self.terminal = True
        self.stop_requested = False
        self.stop_futures = []
        self.stop_error = None
        self.operation_id = 0

    def owned_goal_id(self):
        handle = self.handle
        if handle is None and self.pending is not None and self.pending.done():
            try:
                handle = self.pending.result()
            except Exception:
                return None
        return bytes(handle.goal_id.uuid) if handle is not None and handle.accepted else None

    def probe(self):
        return {'open': self.clients['open'].wait_for_server(timeout_sec=1),
                'grasp': self.clients['grasp'].wait_for_server(timeout_sec=1),
                'stop': self.stop_client.wait_for_service(timeout_sec=1)}

    def _stop_service(self):
        try:
            if not self.stop_client.service_is_ready():
                raise RuntimeError('夹爪停止服务不可用')
            self.stop_futures.append(self.stop_client.call_async(self.stop_request_type()))
            self.stop_error = None
        except Exception as error:
            self.stop_error = str(error)

    def stop(self):
        self.transaction.stop()
        with self.lock:
            if self.terminal:
                return
            self.stop_requested = True
            handle = self.handle
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            self._stop_service()
            pending, operation_id = self.pending, self.operation_id
            if pending is not None and not pending.done():
                def cancel_late(future):
                    with self.lock:
                        if operation_id != self.operation_id:
                            return
                        try:
                            late = future.result()
                            if late is not None and late.accepted:
                                late.cancel_goal_async()
                                self._stop_service()
                        except Exception as error:
                            self.stop_error = str(error)
                pending.add_done_callback(cancel_late)

    def settled(self, timeout=3., guard=lambda: None):
        deadline, since, anchor = time.monotonic() + timeout, None, None
        while time.monotonic() < deadline:
            guard()
            current = self.state(self.arm)
            width = current['width']
            if current['moving'] or anchor is None or abs(width - anchor) > .0005:
                since, anchor = None, width
            elif since is None:
                since = time.monotonic()
            elif time.monotonic() - since >= .2:
                return current
            time.sleep(.025)
        raise RuntimeError('夹爪未能停稳，保持控制占用；请现场检查并停止')

    def wait_for_stop(self):
        if self.terminal:
            self.transaction.assert_idle()
            return
        # Resolve late acceptance before the final stop request. Never discard an unknown goal.
        if self.pending is not None:
            self.handle = self.wait(self.pending, 10)
        handle = self.handle
        if handle is not None and handle.accepted:
            self.wait(handle.cancel_goal_async(), 5)
            with self.lock:
                self._stop_service()
            if self.result_future is None:
                self.result_future = handle.get_result_async()
            wrapped = self.wait(self.result_future, 10)
            if wrapped.status not in (4, 5, 6):
                raise RuntimeError('夹爪目标尚未到达终态')
            self.transaction.finish(wrapped.status)
        elif handle is not None:
            self.transaction.finish('REJECTED')
        index, last_response = 0, None
        while index < len(self.stop_futures):
            last_response = self.wait(self.stop_futures[index], 5)
            index += 1
        if last_response is not None and not last_response.success:
            raise RuntimeError('夹爪停止服务失败：' + last_response.message)
        if self.stop_error:
            raise RuntimeError(self.stop_error)
        self.settled()
        self.terminal = True
        self.pending = self.handle = self.result_future = None
        self.stop_futures = []

    def execute(self, operation, width_m, force_n, guard):
        self.transaction.assert_idle()
        caps = self.capabilities(self.arm)
        width, force, speed = checked_request(caps, operation, width_m, force_n)
        if not self.terminal:
            raise RuntimeError('上次夹爪操作尚未确认结束，请先停止')
        if not all(self.probe().values()):
            raise RuntimeError('夹爪动作或停止服务未就绪')
        start = self.state(self.arm)
        if start['moving']:
            raise RuntimeError('夹爪尚未停稳')
        request = self.types[operation].Goal()
        if operation == 'open':
            if width < start['width'] - .001:
                raise ValueError('张开目标小于当前开度；夹物请使用低速夹持')
            request.command.position, request.command.max_effort = width, force
        else:
            request.width, request.force_limit, request.speed = width, force, speed
            request.force_threshold_stop = math.nan
            request.epsilon_inner = request.epsilon_outer = math.nan
        guard()
        from unique_identifier_msgs.msg import UUID
        from ..storage import digest
        with self.lock:
            self.operation_id += 1
            self.stop_requested, self.stop_error = False, None
            self.stop_futures = []
            self.terminal = False
            self.transaction.controller = '/' + self.arm + '_gripper/' + ('gripper_command' if operation == 'open' else 'grasp')
            self.pending = self.transaction.send(lambda identity: self.clients[operation].send_goal_async(
                request, goal_uuid=UUID(uuid=list(identity))), guard,
                digest({'operation': operation, 'width_m': width, 'force_n': force, 'speed_m_s': speed}))
        def checked_guard():
            if self.stop_requested:
                raise RuntimeError('夹爪操作已停止')
            guard()
        try:
            self.handle = self.wait(self.pending, 3, checked_guard)
            if not self.handle.accepted:
                self.transaction.finish('REJECTED')
                raise RuntimeError('夹爪控制器拒绝请求')
            self.result_future = self.handle.get_result_async()
            timeout = max(15., (caps['max_width'] - caps['min_width']) / caps['min_speed'] + 8.)
            response = self.wait(self.result_future, timeout, checked_guard)
            self.transaction.finish(response.status)
            if response.status != 4:
                raise RuntimeError('夹爪动作未成功完成（状态 %s）' % response.status)
            if operation == 'grasp' and response.result.error_code != 0:
                raise RuntimeError('夹持失败：' + response.result.message)
            current = self.settled(guard=checked_guard)
            if operation == 'open':
                if not response.result.reached_goal or abs(current['width'] - width) > .002:
                    raise RuntimeError('夹爪未到达张开目标，请检查是否受阻')
            elif response.result.grasped and not current['grasped']:
                raise RuntimeError('夹持结果与实时反馈不一致，请检查物体是否滑落')
            self.terminal = True
            return {**current, 'operation': operation,
                    'grasped': bool(current['grasped'] and getattr(response.result, 'grasped', False)) if operation == 'grasp' else current['grasped']}
        except BaseException:
            self.transaction.fail()
            self.stop()
            self.wait_for_stop()
            raise
        finally:
            if self.terminal:
                self.pending = self.handle = self.result_future = None
                self.stop_futures = []
