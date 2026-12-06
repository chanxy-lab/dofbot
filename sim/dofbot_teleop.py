import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import time
import xml.etree.ElementTree as ET

from google.protobuf.json_format import MessageToDict
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.color_pb2 import Color
from gz.msgs.double_pb2 import Double
from gz.msgs.empty_pb2 import Empty
from gz.msgs.int32_pb2 import Int32
from gz.msgs.marker_pb2 import Marker
from gz.msgs.marker_v_pb2 import Marker_V
from gz.msgs.model_pb2 import Model
from gz.msgs.pose_pb2 import Pose
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.transport import Node
import numpy as np

from sim.dofbot_gz import (
    PRACTICE_ATTACH, PRACTICE_BOX, PRACTICE_BOX_HALF, PRACTICE_DETACH, PRACTICE_JAWS,
    PRACTICE_JAW_OPEN_INNER, PRACTICE_JAW_TRAVEL, STATE_TOPIC, environment,
    joint_position_topic, positions_from_message, require_single_state_publisher,
)
from common.dofbot_target import GRIPPER_TOPIC, JOINT_LIMITS, MODEL, servo_targets


JOINTS = tuple(JOINT_LIMITS)
KEY_TOPIC = '/keyboard/keypress'
DRAG_TOPIC = '/dofbot/tcp_drag'
MARKER_SERVICE = '/marker_array'
MARKER_TIMEOUT_MS = 500
TCP_MARKER_NAMESPACE = 'dofbot_tcp'
TCP_LINK = MODEL + '::link5'
LEFT, UP, RIGHT, DOWN = range(16777234, 16777238)
# In this model the arm reaches forward along −Y when joint2 bends positively.
TCP_DIRECTIONS = {UP: (1, -1), DOWN: (1, 1), RIGHT: (0, -1), LEFT: (0, 1),
                  ord('R'): (2, 1), ord('F'): (2, -1)}
# The visible finger tips on link5.STL sit about 109 mm along local Z.
TCP_OFFSET_M = np.array([0.0, -0.0005, 0.109])
# Tool X, Y and Z expressed in link5. Tool Y points out through the fingertips.
TCP_AXES = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
JOINT_STEP = np.deg2rad(1.0)
MAX_LEAD = np.deg2rad(3.0)
TCP_STEP_M = 0.002
PERIOD = 0.1
DRAG_TIMEOUT = 0.3


def x_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def y_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def z_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def link_frame(link):
    x, y, z, roll, pitch, yaw = map(float, link.findtext('pose', '0 0 0 0 0 0').split())
    frame = np.eye(4)
    frame[:3, :3] = z_rotation(yaw) @ y_rotation(pitch) @ x_rotation(roll)
    frame[:3, 3] = [x, y, z]
    return frame


def robot_frames(path):
    model = ET.parse(path).find('./world/model[@name="{}"]'.format(MODEL))
    if model is None:
        raise ValueError('SDF에서 DOFBOT 모델을 찾지 못했습니다.')
    links = {link.attrib['name']: link_frame(link) for link in model.findall('link')}
    frames = []
    parent = 'base_link'
    for name in JOINTS:
        joint = model.find('joint[@name="{}"]'.format(name))
        if (joint is None or joint.findtext('parent') != parent or joint.find('pose') is not None
                or joint.findtext('axis/xyz', '').split() != ['0', '0', '1']):
            raise ValueError('SDF의 {}가 현재 TCP 계산에서 사용하는 관절 형식과 다릅니다.'.format(name))
        child = joint.findtext('child')
        frames.append(np.linalg.inv(links[parent]) @ links[child])
        parent = child
    return frames


def tcp_geometry(frames, angles):
    """Compute the TCP position, translational Jacobian and orientation in the base frame."""
    frame = np.eye(4)
    origins, axes = [], []
    for offset, angle in zip(frames, angles):
        frame = frame @ offset
        origins.append(frame[:3, 3].copy())
        axes.append(frame[:3, 2].copy())
        frame[:3, :3] = frame[:3, :3] @ z_rotation(angle)
    rotation = frame[:3, :3]
    position = frame[:3, 3] + rotation @ TCP_OFFSET_M
    jacobian = np.cross(axes, position - origins).T
    return position, jacobian, rotation


def tcp_step(frames, angles, displacement, lower, upper):
    point, _, _ = tcp_geometry(frames, angles)
    goal = point + displacement
    tolerance = min(0.00025, np.linalg.norm(displacement) / 4)
    angles = angles.copy()
    for _ in range(16):
        point, jacobian, _ = tcp_geometry(frames, angles)
        error = goal - point
        if np.linalg.norm(error) <= tolerance:
            return angles
        # Damped least squares keeps updates bounded near a straight arm.
        damping = 0.008**2 * np.eye(3)
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
        blocked = ((angles <= lower + 1e-8) & (delta < 0)) | ((angles >= upper - 1e-8) & (delta > 0))
        if np.any(blocked):
            free = jacobian[:, ~blocked]
            delta[blocked] = 0
            delta[~blocked] = free.T @ np.linalg.solve(free @ free.T + damping, error)
        angles = np.clip(angles + np.clip(delta, -JOINT_STEP, JOINT_STEP), lower, upper)
    return None


def bounded_tcp_step(frames, angles, direction, lower, upper, actual, *, using_pad=False):
    """Try shorter moves before reporting that the requested direction is blocked."""
    displacement = TCP_STEP_M * direction
    # Keep the usual distances available when the longer gamepad steps do not fit.
    scales = (1.25, 1.125, 1.0, 0.875, 0.75, 0.625, 0.5, 0.25) if using_pad else (1.0, 0.5, 0.25)
    solvable = False
    for scale in scales:
        candidate = tcp_step(frames, angles, scale * displacement, lower, upper)
        if candidate is not None:
            solvable = True
            if np.all(np.abs(candidate - actual) <= MAX_LEAD):
                return candidate, True
    return None, solvable


def pad_joint_target(target, actual, lower, upper, step):
    requested = float(np.clip(target + step, lower, upper))
    if step > 0:
        return max(target, min(requested, actual + MAX_LEAD))
    return min(target, max(requested, actual - MAX_LEAD))


def tcp_limit_reason(angles, lower, upper):
    endpoints = []
    for i, (angle, minimum, maximum) in enumerate(zip(angles, lower, upper), 1):
        if abs(angle - minimum) <= np.deg2rad(0.15):
            endpoints.append('{}번 하한 {:.1f}°'.format(i, np.rad2deg(minimum)))
        elif abs(angle - maximum) <= np.deg2rad(0.15):
            endpoints.append('{}번 상한 {:.1f}°'.format(i, np.rad2deg(maximum)))
    return ', '.join(endpoints) if endpoints else '현재 자세와 관절 범위에서 추가 이동이 어려워요.'


def position_limits(path):
    limits = np.array(list(JOINT_LIMITS.values()), dtype=float)
    if path is not None:
        calibration = json.loads(path.expanduser().read_text(encoding='utf-8'))
        if not isinstance(calibration, dict):
            raise ValueError('관절별 보정 JSON 객체가 필요합니다.')
        # Validate the shared format and the home pose with the same converter as the receiver.
        servo_targets({'model': MODEL, 'measured_deg': dict.fromkeys(JOINTS, 0)}, calibration)
        for index, name in enumerate(JOINTS):
            item = calibration[name]
            bounds = sorted(item['direction'] * (item[key] - item['zero_deg']) for key in ('min_deg', 'max_deg'))
            limits[index] = max(limits[index, 0], bounds[0]), min(limits[index, 1], bounds[1])
    return np.deg2rad(limits).T


def tcp_axis_markers():
    # Gazebo's unit cylinder and cone both point along local Z.
    sin_45 = np.sqrt(0.5)
    orientations = ((0, sin_45, 0, sin_45), (0, 0, 0, 1), (-sin_45, 0, 0, sin_45))
    colors = (Color(r=1, g=0.12, b=0.09, a=1), Color(r=0.1, g=0.4, b=1, a=1),
              Color(r=0.08, g=0.8, b=0.13, a=1))
    markers = []
    shaft_length, head_length = 0.048, 0.018
    for axis, (direction, orientation, color) in enumerate(zip(TCP_AXES, orientations, colors)):
        parts = ((Marker.CYLINDER, 0.006, shaft_length, shaft_length / 2),
                 (Marker.CONE, 0.016, head_length, shaft_length + head_length / 2))
        for part, (shape, diameter, length, center) in enumerate(parts):
            marker = Marker(ns=TCP_MARKER_NAMESPACE, id=2 * axis + part + 1,
                            type=shape, visibility=Marker.GUI)
            marker.parent = TCP_LINK
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = TCP_OFFSET_M + center * direction
            q = marker.pose.orientation
            q.x, q.y, q.z, q.w = orientation
            marker.scale.x, marker.scale.y, marker.scale.z = diameter, diameter, length
            marker.material.ambient.CopyFrom(color)
            marker.material.diffuse.CopyFrom(color)
            marker.material.lighting = False
            marker.lifetime.sec = 2
            markers.append(marker)
    return markers


class TcpAxes:
    def __init__(self, node):
        self.node = node
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='tcp-axes')
        self.pending = None
        self.visible = False
        self.next_update = 0.0
        self.warned = False

    def send(self, markers):
        ok, reply = self.node.request(MARKER_SERVICE, Marker_V(marker=markers), Marker_V, Boolean, MARKER_TIMEOUT_MS)
        return ok and reply.data

    def update(self):
        now = time.monotonic()
        if self.pending is not None:
            if not self.pending.done():
                return
            delivered = self.pending.result()
            self.pending = None
            self.visible = delivered or self.visible
            if not delivered and not self.warned:
                print('집게 끝 축을 표시하려면 Gazebo GUI에서 Marker Manager를 켜세요.', flush=True)
            self.warned = not delivered
            if not delivered:
                self.next_update = now + 1.0
        if now < self.next_update:
            return
        # A slow GUI must not delay the next keyboard or gamepad sample.
        self.pending = self.worker.submit(self.send, tcp_axis_markers())
        self.next_update = now + 0.2

    def hide(self):
        if self.pending is not None:
            delivered = self.pending.result()
            self.pending = None
            self.visible = delivered or self.visible
        if self.visible:
            self.send([Marker(ns=TCP_MARKER_NAMESPACE, action=Marker.DELETE_ALL)])
        self.visible = False
        self.next_update = 0.0
        self.warned = False

    def close(self):
        try:
            self.hide()
        finally:
            self.worker.shutdown(wait=True)


class Input:
    def __init__(self):
        self.lock = Lock()
        self.stamp = None
        self.state = None
        self.key = None
        self.drag = None

    def on_key(self, message):
        with self.lock:
            self.key = time.monotonic(), message.data

    def on_state(self, message):
        stamp = message.header.stamp.sec, message.header.stamp.nsec
        with self.lock:
            if self.stamp is None or stamp > self.stamp:
                self.stamp = stamp
                self.state = time.monotonic(), message

    def on_drag(self, message):
        with self.lock:
            if message.name == 'stop':
                if self.drag is not None and self.drag[1] == message.id:
                    self.drag = None
                return
            if message.name not in ('x', 'y', 'z'):
                return
            axis = 'xyz'.index(message.name)
            delta = getattr(message.position, message.name)
            if np.isfinite(delta) and abs(delta) <= 0.06:
                self.drag = time.monotonic(), message.id, axis, delta

    def snapshot(self):
        with self.lock:
            key, self.key = self.key, None
            return self.state, key, self.drag


class PracticeGripper:
    def __init__(self, node, frames):
        self.frames = frames
        self.box = None
        self.attached = False
        self.jaws = [node.advertise(joint_position_topic(name), Double) for name in PRACTICE_JAWS]
        self.attach = node.advertise(PRACTICE_ATTACH, Empty)
        self.detach = node.advertise(PRACTICE_DETACH, Empty)
        if (not all((*self.jaws, self.attach, self.detach))
                or not node.subscribe(Pose_V, '/world/dofbot_world/pose/info', self.on_poses)
                or not node.subscribe(StringMsg, f'/model/{PRACTICE_BOX}/detachable_joint/state', self.on_grasp)):
            raise RuntimeError('가상 집게 토픽을 열 수 없습니다.')

    def on_poses(self, message):
        for pose in message.pose:
            if pose.name == PRACTICE_BOX:
                self.box = (time.monotonic(), pose)
                return

    def on_grasp(self, message):
        self.attached = message.data == 'attached'
        print('가상 상자를 잡았습니다.' if self.attached else '가상 상자를 놓았습니다.', flush=True)

    def set_jaws(self, travel):
        for publisher, distance in zip(self.jaws, travel):
            if not publisher.publish(Double(data=float(distance))):
                raise RuntimeError('가상 집게 이동 목표를 보내지 못했습니다.')

    def command(self, action, state):
        if action == 'open':
            if not self.detach.publish(Empty()):
                raise RuntimeError('가상 상자 놓기 요청을 보내지 못했습니다.')
            self.set_jaws((0.0, 0.0))
            print('가상 집게 열기', flush=True)
            return
        if self.attached:
            return

        travel = self.grasp_travel(state)
        if travel is None:
            self.set_jaws((PRACTICE_JAW_TRAVEL,) * 2)
            print('가상 집게 닫기 · 상자를 집게 사이에 맞춘 뒤 B로 열고 A를 누르세요.', flush=True)
            return
        self.set_jaws(travel)
        if not self.attach.publish(Empty()):
            raise RuntimeError('가상 상자 잡기 요청을 보내지 못했습니다.')

    def grasp_travel(self, state):
        box = self.box
        if box is None or time.monotonic() - box[0] > 0.5:
            return None
        _, pose = box
        positions = positions_from_message(MessageToDict(state, preserving_proto_field_name=True))
        tip, _, rotation = tcp_geometry(self.frames, np.deg2rad([positions[name] for name in JOINTS]))
        center = np.array([pose.position.x, pose.position.y, pose.position.z])
        across, height, depth = rotation.T @ (center - tip)

        # Project the cube onto the jaw closing axis, including cube rotation.
        q = pose.orientation
        u = np.array([q.x, q.y, q.z])
        jaw_axis = rotation[:, 0]
        jaw_axis_in_box = jaw_axis + 2 * np.cross(u, np.cross(u, jaw_axis) - q.w * jaw_axis)
        half_span = PRACTICE_BOX_HALF * np.abs(jaw_axis_in_box).sum()
        if (abs(across) + half_span > PRACTICE_JAW_OPEN_INNER + 0.003
                or abs(height) > 0.027 or not -0.040 <= depth <= 0.025):
            return None
        return np.clip(PRACTICE_JAW_OPEN_INNER - half_span + np.array([across, -across]),
                       0, PRACTICE_JAW_TRAVEL)


def run(args, pad=None):
    sdf_path = args.directory.expanduser() / 'dofbot.sdf'
    frames = robot_frames(sdf_path)
    lower, upper = position_limits(args.calibration)
    pad_joint_step = np.deg2rad(args.joint_step_deg)
    require_single_state_publisher()
    env = environment()
    os.environ.update({key: env[key] for key in ('GZ_PARTITION', 'GZ_IP')})

    node = Node()
    incoming = Input()
    publishers = [node.advertise(joint_position_topic(name), Double) for name in JOINTS]
    gripper = None
    practice_gripper = None
    if getattr(args, 'gripper', False):
        gripper = node.advertise(GRIPPER_TOPIC, StringMsg)
        if not gripper:
            raise RuntimeError('집게 명령 토픽을 열지 못했습니다.')
    elif pad is not None and ET.parse(sdf_path).find(f'.//joint[@name="{PRACTICE_JAWS[0]}"]') is not None:
        practice_gripper = PracticeGripper(node, frames)
    if not all(publishers) or not node.subscribe(Model, STATE_TOPIC, incoming.on_state) or not node.subscribe(
        Int32, KEY_TOPIC, incoming.on_key
    ) or not node.subscribe(Pose, DRAG_TOPIC, incoming.on_drag):
        raise RuntimeError('Gazebo 토픽을 열지 못했습니다.')
    print('Gazebo 창에서 1~5 관절 선택, ↑/↓ 각도 +/− · T 집게 끝 이동 · Q 종료', flush=True)
    print('집게 끝 모드에서는 ↑/↓ 앞뒤, ←/→ 좌우, R/F 상하', flush=True)
    if pad is not None:
        print('F710 연결 · ' + pad.name, flush=True)
        start = '스틱을 가운데에 둔 채 LB를 누르세요.' if pad.require_lb else '스틱을 먼저 가운데에 놓으세요.'
        print(start, flush=True)
        print('집게 끝 모드 · 십자키 좌우·앞뒤 · 오른쪽 스틱 좌우·높이', flush=True)
        print('왼쪽 스틱을 원형으로 돌려 1번 회전', flush=True)
        print('F710 X 모드 전환 · 십자키 좌우로 관절 선택 · 왼쪽 스틱 위아래로 선택한 관절 회전', flush=True)
        if gripper is not None:
            print('F710 A 집기(닫기) · B 놓기(열기) · 두 조작 모드에서 사용', flush=True)
        if practice_gripper is not None:
            print('F710 A 가상 집게 닫기 · B 가상 집게 열기 · 상자가 집게 사이에 오면 잡기', flush=True)

    selected = None if pad is not None else 1
    last_joint = 0
    targets = None
    axes = TcpAxes(node)
    drag_id = None
    drag_origin = drag_direction = None
    ignore_drag = None
    reported_limit = None
    try:
        while True:
            if pad is None:
                time.sleep(PERIOD)
                pad_motion, pad_toggle, pad_select = None, False, 0
            else:
                pad_motion, pad_toggle, pad_select = pad.poll_controls(PERIOD)
            state, event, drag = incoming.snapshot()
            now = time.monotonic()
            key = event[1] if event is not None and now - event[0] <= 0.25 else None
            if key == ord('Q'):
                return
            gripper_command = pad.gripper_command if gripper is not None or practice_gripper is not None else None
            if gripper_command is not None and state is not None and now - state[0] <= 0.5:
                if practice_gripper is not None:
                    practice_gripper.command(gripper_command, state[1])
                else:
                    if not gripper.publish(StringMsg(data=gripper_command)):
                        raise RuntimeError('집게 명령을 보내지 못했습니다.')
                    print('집게 {} 요청'.format('닫기' if gripper_command == 'close' else '열기'), flush=True)
            key_select = key is not None and (ord('1') <= key <= ord('5') or key == ord('T'))
            if key_select or pad_toggle or (selected is not None and pad_select):
                if key_select:
                    selected = None if key == ord('T') else key - ord('1')
                elif pad_toggle:
                    selected = last_joint if selected is None else None
                else:
                    selected = (selected + pad_select) % len(JOINTS)
                if selected is not None:
                    last_joint = selected
                    axes.hide()
                targets = None
                drag_id = None
                ignore_drag = drag[1] if drag is not None else None
                reported_limit = None
                if pad is not None:
                    pad.reset()
                    pad_motion = None
                print('집게 끝 이동' if selected is None else '{} 선택'.format(JOINTS[selected]), flush=True)
            dragging = (selected is None and drag is not None and drag[1] != ignore_drag
                        and now - drag[0] <= DRAG_TIMEOUT)
            key_move = key in (TCP_DIRECTIONS if selected is None else (UP, DOWN))
            pad_moving = pad_motion is not None and (
                (pad_motion.base_turn != 0 or any(pad_motion.translation))
                if selected is None else pad_motion.joint_turn != 0
            )
            using_pad = pad_moving and not dragging and not key_move
            if not pad_moving and reported_limit is not None and reported_limit[0] == 'F710':
                reported_limit = None
            is_move = dragging or key_move or using_pad
            if not is_move and selected is not None:
                continue
            if state is None or time.monotonic() - state[0] > 0.5:
                if is_move:
                    print('가제보 관절 상태가 멈췄습니다. 재생 상태를 확인하세요.', flush=True)
                if using_pad:
                    pad.reset()
                continue
            positions = positions_from_message(MessageToDict(state[1], preserving_proto_field_name=True))
            actual = np.deg2rad([positions[name] for name in JOINTS])
            if selected is None:
                axes.update()
            if not is_move:
                continue
            if targets is None:
                targets = np.clip(actual, lower, upper)
            if np.any(actual < lower - np.deg2rad(0.5)) or np.any(actual > upper + np.deg2rad(0.5)):
                print('가상 시작 자세가 설정한 범위를 벗어났습니다.', flush=True)
                if using_pad:
                    pad.reset()
                continue

            if selected is None:
                tcp_start = targets
                if dragging:
                    _, session, axis, delta = drag
                    point, _, _ = tcp_geometry(frames, targets)
                    if session != drag_id:
                        drag_id, drag_origin = session, point.copy()
                        # Keep each gesture along the arrow as it was when the drag started.
                        _, _, rotation = tcp_geometry(frames, actual)
                        drag_direction = rotation @ TCP_AXES[axis]
                    goal = drag_origin + delta * drag_direction
                    displacement = goal - point
                    distance = np.linalg.norm(displacement)
                    if distance <= 0.00025:
                        continue
                    direction = displacement / max(distance, TCP_STEP_M)
                elif using_pad:
                    if drag is not None:
                        ignore_drag = drag[1]
                    direction = np.array(pad_motion.translation)
                    axis = int(np.argmax(np.abs(direction)))
                    if pad_motion.base_turn:
                        tcp_start = targets.copy()
                        step = pad_motion.base_turn * pad_joint_step
                        tcp_start[0] = pad_joint_target(targets[0], actual[0], lower[0], upper[0], step)
                        end = upper[0] if step > 0 else lower[0]
                        limit = ('F710', 'joint1', step > 0)
                        if tcp_start[0] == targets[0] == end and reported_limit != limit:
                            print('joint1 {} {:.1f}°'.format('상한' if step > 0 else '하한', np.rad2deg(end)), flush=True)
                            reported_limit = limit
                else:
                    if drag is not None:
                        ignore_drag = drag[1]
                    axis, sign = TCP_DIRECTIONS[key]
                    direction = np.eye(3)[axis] * sign
                if np.any(direction):
                    if using_pad:
                        # Express gamepad translation in the arm's current heading.
                        direction = z_rotation(tcp_start[0]) @ direction
                    candidate, solvable = bounded_tcp_step(
                        frames, tcp_start, direction, lower, upper, actual, using_pad=using_pad
                    )
                    if candidate is None and tcp_start[0] != targets[0]:
                        candidate = tcp_start
                else:
                    candidate, solvable = tcp_start, True
                if candidate is None:
                    if solvable and np.any(np.abs(targets - actual) >= JOINT_STEP):
                        continue  # Give Gazebo time to catch up with the previous target.
                    positive = (displacement @ drag_direction > 0) if dragging else direction[axis] > 0
                    limit = ('F710' if using_pad else drag_id, axis, positive)
                    if (not dragging and not using_pad) or limit != reported_limit:
                        if solvable:
                            reason = '이 자세에서는 관절을 더 크게 돌려야 해요.'
                        else:
                            reason = tcp_limit_reason(targets, lower, upper)
                        print('{}{} 이동 한계 · {}'.format('XYZ'[axis], '+' if positive else '−', reason), flush=True)
                        reported_limit = limit
                    if dragging:
                        # Discard mouse travel beyond the limit so reversing moves immediately.
                        drag_origin += drag_direction * ((point - drag_origin) @ drag_direction - delta)
                    continue
                indices = np.flatnonzero(np.abs(candidate - targets) > 1e-6)
                if not indices.size:
                    continue
            else:
                candidate = targets.copy()
                if using_pad:
                    step = pad_motion.joint_turn * pad_joint_step
                else:
                    step = JOINT_STEP if key == UP else -JOINT_STEP
                candidate[selected] = np.clip(targets[selected] + step, lower[selected], upper[selected])
                if candidate[selected] == targets[selected]:
                    positive = step > 0
                    limit = ('F710', selected, positive)
                    if not using_pad or limit != reported_limit:
                        print('{} {} {:.1f}°'.format(JOINTS[selected], '상한' if positive else '하한',
                                                     np.rad2deg(targets[selected])), flush=True)
                        reported_limit = limit if using_pad else None
                    continue
                if using_pad:
                    candidate[selected] = pad_joint_target(
                        targets[selected], actual[selected], lower[selected], upper[selected], step,
                    )
                    if candidate[selected] == targets[selected]:
                        continue
                indices = (selected,)
            if np.any(np.abs(candidate - actual) > MAX_LEAD + 1e-12):
                continue
            for index in indices:
                if not publishers[index].publish(Double(data=float(candidate[index]))):
                    raise RuntimeError('{} 목표 전송에 실패했습니다.'.format(JOINTS[index]))
            targets = candidate
            if selected is None and using_pad and not any(pad_motion.translation):
                print('joint1 목표 {:.1f}°'.format(np.rad2deg(targets[0])), flush=True)
            elif selected is None:
                point, _, _ = tcp_geometry(frames, targets)
                print('집게 끝 목표 (mm) X {:.1f} · Y {:.1f} · Z {:.1f}'.format(*(1000 * point)), flush=True)
            else:
                print('{} 목표 {:.1f}°'.format(JOINTS[selected], np.rad2deg(targets[selected])), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        axes.close()
