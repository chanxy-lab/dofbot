import argparse
import io
import json
import math
import os
import select
import shlex
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path

from common.dofbot_target import GRIPPER_DURATION_MS, GRIPPER_ID, GRIPPER_TARGETS, GRIPPER_TOPIC

JOINTS = tuple('joint{}'.format(i) for i in range(1, 6))
DEFAULT_INTERVAL_MS = 250
MOTION_STEP_DEG = {100: 0.625, 200: 1.0, DEFAULT_INTERVAL_MS: 1.0}
STREAM_TIMEOUT = 2.0
FIRST_FRAME_TIMEOUT = 8.0
DEADBAND_DEG = 0.25
CALIBRATED_ENDPOINT_TOLERANCE_DEG = 0.5
START_TOLERANCE_DEG = 2
GRIPPER_COMMAND_MAX_AGE = 0.5
READY = b'DOFBOT-FOLLOW-1'


class Lines:
    """Read flushed JSON lines or replies from a pipe with a deadline."""

    def __init__(self, pipe):
        self.fd = pipe.fileno()
        self.buffer = b''

    def read(self, timeout, latest=False):
        deadline = time.monotonic() + timeout
        while b'\n' not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                raise TimeoutError('스트림 응답 대기 시간 초과')
            chunk = os.read(self.fd, 8192)
            if not chunk:
                if self.buffer:
                    raise RuntimeError('메시지를 모두 받기 전에 연결이 끝났습니다.')
                return None
            self.buffer += chunk
            if len(self.buffer) > 65536:
                raise RuntimeError('메시지 한 줄이 너무 깁니다.')

        if latest:
            # Discard older snapshots that arrived during the previous SSH reply.
            for _ in range(16):
                if not select.select([self.fd], [], [], 0)[0]:
                    break
                chunk = os.read(self.fd, 8192)
                if not chunk:
                    break
                self.buffer += chunk
            complete, _, self.buffer = self.buffer.rpartition(b'\n')
            return complete.rpartition(b'\n')[2]

        line, _, self.buffer = self.buffer.partition(b'\n')
        return line


def stop_process(process, group=False):
    if process is None:
        return
    try:
        if process.poll() is None:
            if group:
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                if group:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
    except ProcessLookupError:
        process.wait()
    finally:
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


def send(args):
    # Imported only on the Mac. The Jetson receives ordinary JSON lines over SSH.
    from sim.dofbot_gz import STATE_TOPIC, environment, positions_from_message, require_single_state_publisher

    require_single_state_publisher()
    interval = args.interval_ms / 1000
    remote_command = 'cd ~/dofbot_bundle && exec python3 -m bridge.follow_gazebo receive'
    if args.execute:
        remote_command += ' --execute'
    if args.calibration:
        remote_command += ' --calibration ' + shlex.quote(str(args.calibration))
    if args.interval_ms != DEFAULT_INTERVAL_MS:
        remote_command += ' --interval-ms {}'.format(args.interval_ms)
    if args.duration_ms is not None:
        remote_command += ' --duration-ms {}'.format(args.duration_ms)
    if args.step_deg is not None:
        remote_command += ' --step-deg {:g}'.format(args.step_deg)
    if args.finish_move:
        remote_command += ' --finish-move'
    if args.gripper:
        remote_command += ' --gripper'
        from gz.msgs.stringmsg_pb2 import StringMsg
        from gz.transport import Node

    env = environment()
    gripper_node = None
    gripper_events = deque(maxlen=1)

    def record_gripper(message):
        if message.data in GRIPPER_TARGETS:
            gripper_events.append((time.monotonic(), message.data))

    ssh = subprocess.Popen(
        ['ssh', '-T', '-o', 'ConnectTimeout=8', '--', args.target, remote_command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
    )
    gazebo = None
    try:
        replies = Lines(ssh.stdout)
        if replies.read(30) != READY:
            raise RuntimeError('Jetson 수신기를 열지 못했습니다. 복사 경로와 SSH 출력을 확인하세요.')
        gazebo = subprocess.Popen(
            ['gz', 'topic', '-e', '-t', STATE_TOPIC, '--json-output'],
            stdout=subprocess.PIPE, bufsize=0, env=env, start_new_session=True,
        )
        frames = Lines(gazebo.stdout)
        print('Gazebo → Jetson 연결 시작. Ctrl+C로 종료합니다.', flush=True)
        print('연동 갱신 간격: {} ms'.format(args.interval_ms), flush=True)
        print('서보 이동 요청 시간: {} ms'.format(args.duration_ms or args.interval_ms), flush=True)
        print('갱신 간격당 관절 목표 변경폭 한도: {:g}°'.format(
            args.step_deg or MOTION_STEP_DEG[args.interval_ms]), flush=True)

        last_stamp = None
        last_progress = time.monotonic()
        next_send = 0.0
        while True:
            timeout = FIRST_FRAME_TIMEOUT if last_stamp is None else STREAM_TIMEOUT
            line = frames.read(timeout, latest=True)
            if line is None:
                raise RuntimeError('Gazebo 관절 상태 스트림이 끝났습니다.')
            message = json.loads(line)
            angles = positions_from_message(message)
            stamp = message['header']['stamp']
            sim_time = (int(stamp.get('sec', 0)), int(stamp.get('nsec', 0)))
            now = time.monotonic()
            if last_stamp is not None and sim_time <= last_stamp:
                # An older snapshot can arrive after a newer one. Never forward
                # it or let it extend the deadline for forward progress.
                if now - last_progress >= STREAM_TIMEOUT:
                    if sim_time < last_stamp:
                        raise RuntimeError(
                            'Gazebo 시간이 2초 동안 이전 값에 머물렀습니다. '
                            '마지막 정상 시각: {}. 현재 시각: {}. '
                            'Gazebo 서버와 기준 자세를 확인하고 다시 연결하세요.'.format(last_stamp, sim_time)
                        )
                    raise RuntimeError('Gazebo 시간이 멈췄습니다. 재생 상태를 확인하세요.')
                continue
            last_stamp, last_progress = sim_time, now
            if now < next_send:
                continue

            # Keep only one request in flight so a slow SSH link cannot queue moves.
            payload = {joint: round(angles[joint], 4) for joint in JOINTS}
            if gripper_events:
                received, action = gripper_events.pop()
                if now - received <= GRIPPER_COMMAND_MAX_AGE:
                    payload['gripper'] = action
            frame = json.dumps(payload).encode('ascii')
            ssh.stdin.write(frame + b'\n')
            if replies.read(STREAM_TIMEOUT) != b'ok':
                raise RuntimeError('Jetson 응답이 끝났습니다. 수신기 오류 출력을 확인하세요.')
            if args.gripper and gripper_node is None:
                # Accept button presses once the Jetson has accepted the starting pose.
                os.environ.update({name: env[name] for name in ('GZ_PARTITION', 'GZ_IP')})
                gripper_node = Node()
                if not gripper_node.subscribe(StringMsg, GRIPPER_TOPIC, record_gripper):
                    raise RuntimeError('집게 명령 토픽을 구독하지 못했습니다.')
                print('집게 연결 준비 · A 닫기 / B 열기 · {} ms'.format(GRIPPER_DURATION_MS), flush=True)
            next_send = now + interval
    finally:
        stop_process(ssh)
        stop_process(gazebo, group=True)


def make_target_converter(calibration_path):
    if calibration_path is not None:
        from common.dofbot_target import MODEL, servo_targets

        calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
        if not isinstance(calibration, dict):
            raise ValueError('관절별 보정 JSON 객체가 필요합니다.')

        def calibrated(angles):
            result = {'model': MODEL, 'measured_deg': angles}
            targets = servo_targets(result, calibration, endpoint_tolerance=CALIBRATED_ENDPOINT_TOLERANCE_DEG)
            return {servo_id: goal for _, servo_id, _, goal in targets}

        return calibrated

    def default(angles):
        # Allow minor simulated coupling at the endpoints, while clamping
        # the requested physical angle to 90–95 degrees.
        for name, angle in angles.items():
            if not -DEADBAND_DEG <= angle <= 5 + DEADBAND_DEG:
                raise ValueError('{} 가상 각도 {:.2f}°가 기본 시험 범위 0~5°를 벗어났습니다.'.format(name, angle))
        return {i: 90 + max(0, min(5, angles[name])) for i, name in enumerate(JOINTS, 1)}

    return default


def read_start(arm):
    angles = {}
    for servo_id in range(1, 6):
        angle = arm.Arm_serial_servo_read(servo_id)
        if angle is None or not math.isfinite(angle):
            raise RuntimeError('{}번의 시작 각도를 읽지 못했습니다.'.format(servo_id))
        angles[servo_id] = angle
        time.sleep(0.5)
    return angles


def request_motion(arm, servo_id, angle, duration_ms):
    output = io.StringIO()
    with redirect_stdout(output):
        arm.Arm_serial_servo_write(servo_id, angle, duration_ms)
    if output.getvalue().strip():
        raise RuntimeError('{}번 전송 오류: {}'.format(servo_id, output.getvalue().strip()))


def request_gripper(arm, action):
    target = GRIPPER_TARGETS[action]
    if arm is not None:
        current = arm.Arm_serial_servo_read(GRIPPER_ID)
        if current is None or not 0 <= current <= 180:
            raise RuntimeError('6번 집게의 현재각을 읽지 못했습니다.')
        request_motion(arm, GRIPPER_ID, target, GRIPPER_DURATION_MS)
    print('6번 집게 목표: {}° · {} ms'.format(target, GRIPPER_DURATION_MS), file=sys.stderr, flush=True)


def check_start_pose(angles, goals, actual):
    mismatches = []
    for servo_id, goal in goals.items():
        observed = actual[servo_id]
        # Arm_Lib reads whole degrees. Compare at that same resolution.
        expected = round(goal) if isinstance(observed, int) else goal
        difference = abs(expected - observed)
        if difference > START_TOLERANCE_DEG:
            mismatches.append('{}번 가상 {:.2f}° → 실물 환산 {:.2f}°, 조회 {:g}° (조회 단위 기준 차이 {:g}°)'.format(
                servo_id, angles[JOINTS[servo_id - 1]], goal, observed, difference
            ))
    if mismatches:
        raise RuntimeError('가상·실물 시작각 차이가 {}°를 넘었습니다.\n{}'.format(
            START_TOLERANCE_DEG, '\n'.join(mismatches)
        ))


def receive(args):
    convert = make_target_converter(args.calibration)
    interval = args.interval_ms / 1000
    duration_ms = args.duration_ms or args.interval_ms
    move_interval = max(interval, duration_ms / 1000) if args.finish_move else interval
    max_step = args.step_deg or MOTION_STEP_DEG[args.interval_ms]
    # Keep the same per-second cap when several refresh intervals fit in one move.
    max_step *= move_interval / interval
    arm = None
    if args.execute:
        from Arm_Lib import Arm_Device

        arm = Arm_Device()
        time.sleep(3)
        start = read_start(arm)
        print('실물 시작각:', start, file=sys.stderr, flush=True)
    else:
        print('미리보기: 실물 목표각을 출력합니다.', file=sys.stderr, flush=True)
    if args.finish_move:
        print('서보 명령 간격: 최소 {:g} ms · 한 번에 최대 {:g}°'.format(
            move_interval * 1000, max_step), file=sys.stderr, flush=True)

    frames = Lines(sys.stdin.buffer)
    print(READY.decode('ascii'), flush=True)
    commanded = None
    next_move = 0.0
    while True:
        timeout = FIRST_FRAME_TIMEOUT if commanded is None else STREAM_TIMEOUT
        line = frames.read(timeout)
        if line is None:
            return
        angles = json.loads(line)
        gripper = None
        if args.gripper and isinstance(angles, dict) and 'gripper' in angles:
            gripper = angles.pop('gripper')
            if not isinstance(gripper, str) or gripper not in GRIPPER_TARGETS:
                raise ValueError('집게 명령은 open 또는 close를 사용하세요.')
        if not isinstance(angles, dict) or set(angles) != set(JOINTS) or any(
            type(angle) not in (float, int) or not math.isfinite(angle) for angle in angles.values()
        ):
            raise ValueError('joint1~joint5의 수치로 된 각도가 필요합니다.')

        goals = convert(angles)
        now = time.monotonic()
        if gripper is not None and commanded is not None:
            request_gripper(arm, gripper)
        if commanded is None:
            if arm is not None:
                check_start_pose(angles, goals, start)
            commanded = goals.copy()
            print('연동 시작 목표:', commanded, file=sys.stderr, flush=True)
        elif now >= next_move:
            updates = {}
            for servo_id, goal in goals.items():
                delta = goal - commanded[servo_id]
                if abs(delta) < DEADBAND_DEG:
                    continue
                angle = commanded[servo_id] + max(-max_step, min(max_step, delta))
                if arm is not None:
                    request_motion(arm, servo_id, angle, duration_ms)
                commanded[servo_id] = angle
                updates[servo_id] = round(angle, 2)
            if updates:
                print('따라갈 실물 목표:', updates, file=sys.stderr, flush=True)
                # Start the hold after the last servo write in this batch.
                next_move = (time.monotonic() if args.finish_move else now) + move_interval
        print('ok', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    client = commands.add_parser('send', help='맥에서 Gazebo 관절 상태를 Jetson으로 전달합니다.')
    client.add_argument('target', help='Jetson SSH 주소. 예: jetson@Jetson주소')
    server = commands.add_parser('receive', help='Jetson에서 실행하는 수신기입니다.')
    for command in (client, server):
        command.add_argument('--execute', action='store_true', help='실물 모터에도 이동을 요청합니다.')
        command.add_argument('--calibration', type=Path, help='Jetson에 있는 관절별 실물 보정 JSON')
        command.add_argument('--interval-ms', type=int, choices=MOTION_STEP_DEG,
                             default=DEFAULT_INTERVAL_MS, help='관절 목표 갱신 간격 (기본 250 ms)')
        command.add_argument('--duration-ms', type=int, help='서보 이동 요청 시간 (생략하면 갱신 간격과 같음)')
        command.add_argument('--step-deg', type=float, choices=(0.625, 1.0, 1.25),
                             help='관절당 한 갱신 간격에 해당하는 최대 목표 변경폭')
        command.add_argument('--finish-move', action='store_true',
                             help='요청한 서보 이동 시간이 지난 뒤 최신 목표를 보냅니다.')
        command.add_argument('--gripper', action='store_true',
                             help='F710 A/B에서 온 6번 집게 열기·닫기 명령 사용')
    args = parser.parse_args()
    if args.command is None:
        parser.error('send 또는 receive를 지정하세요.')
    if args.duration_ms is not None and not 1 <= args.duration_ms <= 65535:
        parser.error('--duration-ms는 1~65535로 지정하세요.')
    try:
        (send if args.command == 'send' else receive)(args)
    except KeyboardInterrupt:
        print('\n연동을 종료했습니다.', file=sys.stderr)
    except (OSError, RuntimeError, ImportError, KeyError, OverflowError, TypeError, ValueError) as error:
        parser.exit(1, '연동 종료: {}\n'.format(error))


if __name__ == '__main__':
    main()
