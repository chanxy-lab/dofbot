import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET

from common.dofbot_target import MODEL, JOINT_LIMITS, build_model, validate_angle

BASE = Path(__file__).resolve().parents[1]
SIM_DIR = BASE / 'run' / 'sim_macos'
TCP_DRAG_BUILD = BASE / 'sim' / 'gazebo_tcp_drag' / 'build'
STATE_TOPIC = '/model/{}/joint_state'.format(MODEL)
CAMERA_TOPIC = '/dofbot/camera/live'
PRACTICE_CAMERA_TOPIC = '/dofbot/camera/practice'
# Front of the existing lens barrel on the -Y side of the Gazebo link4 mesh.
PRACTICE_CAMERA_OFFSET = (-0.0714, -0.0481, -0.0006)
PRACTICE_CAMERA_RPY = (90.0, 0.0, 180.0)
PRACTICE_BOX = 'practice_box'
PRACTICE_BOX_HALF = 0.02
PRACTICE_JAWS = ('practice_jaw_left', 'practice_jaw_right')
PRACTICE_JAW_OPEN_INNER = 0.030
PRACTICE_JAW_TRAVEL = 0.028
PRACTICE_ATTACH = '/dofbot/practice/grip/attach'
PRACTICE_DETACH = '/dofbot/practice/grip/detach'
CAMERA_PORT = 8765


def joint_position_topic(name):
    return '/model/{}/joint/{}/0/cmd_pos'.format(MODEL, name)


def environment():
    env = os.environ.copy()
    env.setdefault('GZ_PARTITION', 'dofbot_macos')
    env.setdefault('GZ_IP', '127.0.0.1')
    return env


def gz(args, timeout=15):
    if shutil.which('gz') is None:
        raise RuntimeError('Gazebo가 없습니다. setup_gazebo_macos.sh를 먼저 실행하세요.')
    process = subprocess.Popen(['gz'] + args, env=environment(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, start_new_session=True)
    try:
        output, errors = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
        raise RuntimeError('Gazebo 응답 대기 시간 초과. server 실행과 재생 상태를 확인하세요.')
    if process.returncode:
        raise RuntimeError(errors.strip() or output.strip() or 'Gazebo 명령 실패')
    return output


def child(parent, tag, text=None, **attributes):
    element = ET.SubElement(parent, tag, attributes)
    if text is not None:
        element.text = str(text)
    return element


def extract_preview(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(archive), 'r:gz') as source:
        for member in source.getmembers():
            relative = PurePosixPath(member.name)
            if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                    or relative.parts[0] != 'dofbot_visual_lite'):
                raise ValueError('모델 압축 파일에 허용하지 않은 경로가 있습니다.')
            path = destination.joinpath(*relative.parts)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, path.open('wb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
            else:
                raise ValueError('모델 압축 파일의 링크·특수 파일은 지원하지 않습니다.')
    return destination / 'dofbot_visual_lite'


def add_practice_box(world, name, pose, size, color, mass=None):
    model = child(world, 'model', name=name)
    child(model, 'pose', pose)
    child(model, 'static', 'true' if mass is None else 'false')
    link = child(model, 'link', name='body')
    size_text = ' '.join(str(value) for value in size)
    for tag in ('collision', 'visual'):
        part = child(link, tag, name=tag)
        child(child(child(part, 'geometry'), 'box'), 'size', size_text)
    material = child(link.find('visual'), 'material')
    child(material, 'ambient', color)
    child(material, 'diffuse', color)
    if mass is not None:
        inertial = child(link, 'inertial')
        child(inertial, 'mass', mass)
        inertia = child(inertial, 'inertia')
        x, y, z = size
        child(inertia, 'ixx', mass * (y*y + z*z) / 12)
        child(inertia, 'iyy', mass * (x*x + z*z) / 12)
        child(inertia, 'izz', mass * (x*x + y*y) / 12)


def add_practice_gripper(model):
    # Keep the motor and the proximal part of the original link5 mesh.
    wrist_visual = model.find("link[@name='link5']/visual")
    uri = wrist_visual.find('geometry/mesh/uri')
    source = Path(uri.text.removeprefix('file://'))
    housing = source.with_name('practice_gripper_housing.STL')
    data = source.read_bytes()
    facet = struct.Struct('<12fH')
    housing_facets = [facet.pack(*row) for row in facet.iter_unpack(data[84:])
                      if max(row[5], row[8], row[11]) <= 0.060]
    if not housing_facets:
        raise ValueError('가상 집게의 STL 하우징을 분리할 수 없습니다.')
    housing.write_bytes(data[:80] + struct.pack('<I', len(housing_facets)) + b''.join(housing_facets))
    uri.text = 'file://' + str(housing)

    for sign, name in zip((-1, 1), PRACTICE_JAWS):
        link_name = f'{name}_link'
        jaw = child(model, 'link', name=link_name)
        child(jaw, 'pose', f'{sign * (PRACTICE_JAW_OPEN_INNER + 0.004)} -0.0005 0.079 0 0 0',
              relative_to='link5')
        child(jaw, 'gravity', 'false')
        inertial = child(jaw, 'inertial')
        child(inertial, 'mass', '0.02')
        inertia = child(inertial, 'inertia')
        for axis in ('ixx', 'iyy', 'izz'):
            child(inertia, axis, '0.000006')
        shape = child(jaw, 'visual', name='finger')
        child(shape, 'visibility_flags', '2')
        child(child(child(shape, 'geometry'), 'box'), 'size', '0.008 0.016 0.060')
        material = child(shape, 'material')
        child(material, 'ambient', '0.33 0.34 0.36 1')
        child(material, 'diffuse', '0.48 0.49 0.52 1')

        joint = child(model, 'joint', name=name, type='prismatic')
        child(joint, 'parent', 'link5')
        child(joint, 'child', link_name)
        axis = child(joint, 'axis')
        child(axis, 'xyz', f'{-sign} 0 0')
        limit = child(axis, 'limit')
        child(limit, 'lower', '0')
        child(limit, 'upper', PRACTICE_JAW_TRAVEL)
        child(limit, 'velocity', '0.06')
        child(child(axis, 'dynamics'), 'damping', '0.3')
        controller = child(model, 'plugin', filename='gz-sim-joint-position-controller-system',
                           name='gz::sim::systems::JointPositionController')
        child(controller, 'joint_name', name)
        child(controller, 'topic', joint_position_topic(name))
        child(controller, 'p_gain', '200')
        child(controller, 'd_gain', '1')
        child(controller, 'cmd_min', '-2')
        child(controller, 'cmd_max', '2')

    grasp = child(model, 'plugin', filename='gz-sim-detachable-joint-system',
                  name='gz::sim::systems::DetachableJoint')
    child(grasp, 'parent_link', 'link5')
    child(grasp, 'child_model', PRACTICE_BOX)
    child(grasp, 'child_link', 'body')
    child(grasp, 'initial_attach', 'false')
    child(grasp, 'attach_topic', PRACTICE_ATTACH)
    child(grasp, 'detach_topic', PRACTICE_DETACH)


def add_pick_practice(world, ground, model, camera_offset, camera_rpy):
    sensors = child(world, 'plugin', filename='gz-sim-sensors-system', name='gz::sim::systems::Sensors')
    child(sensors, 'render_engine', 'ogre2')
    scene = child(world, 'scene')
    child(scene, 'ambient', '0.55 0.55 0.55 1')
    child(scene, 'background', '0.82 0.86 0.90 1')

    collision = child(ground, 'collision', name='floor')
    plane = child(child(collision, 'geometry'), 'plane')
    child(plane, 'normal', '0 0 1')
    child(plane, 'size', '4 4')
    add_practice_box(world, 'practice_platform', '0 -0.245 0.055 0 0 0',
                     (0.25, 0.20, 0.11), '0.28 0.36 0.43 1')
    add_practice_box(world, PRACTICE_BOX, '0 -0.245 0.132 0 0 0',
                     (2 * PRACTICE_BOX_HALF,) * 3, '0.95 0.32 0.04 1', mass=0.025)
    add_practice_gripper(model)

    # The camera bracket is on the stationary side of joint5, facing link4 -X.
    mount = model.find("link[@name='link4']")
    pose = ' '.join('{:.12g}'.format(value) for value in (*camera_offset, *map(math.radians, camera_rpy)))
    sensor = child(mount, 'sensor', name='practice_webcam', type='camera')
    child(sensor, 'pose', pose)
    child(sensor, 'topic', PRACTICE_CAMERA_TOPIC)
    child(sensor, 'always_on', 'true')
    child(sensor, 'update_rate', '15')
    camera = child(sensor, 'camera')
    # The webcam renders layer 1. The 3D viewer also renders the gripper's layer 2.
    for visual in model.findall("link[@name='link5']/visual"):
        child(visual, 'visibility_flags', '2')
    child(camera, 'visibility_mask', '1')
    child(camera, 'horizontal_fov', '1.1')
    image = child(camera, 'image')
    child(image, 'width', '640')
    child(image, 'height', '480')
    clip = child(camera, 'clip')
    child(clip, 'near', '0.02')
    child(clip, 'far', '3')


def prepare(args):
    directory = args.output.expanduser().resolve()
    preview = extract_preview(args.archive.expanduser().resolve(), directory)
    model = build_model(preview).getroot().find('model')

    for joint in model.findall('joint'):
        axis = joint.find('axis')
        if axis is not None:
            limit = axis.find('limit')
            child(limit, 'effort', '1.4')
            child(limit, 'velocity', '0.35')
            # Dissipate motion in this gravity-free pose model.
            child(child(axis, 'dynamics'), 'damping', '4')

    for name in JOINT_LIMITS:
        plugin = child(model, 'plugin', filename='gz-sim-joint-position-controller-system',
                       name='gz::sim::systems::JointPositionController')
        child(plugin, 'joint_name', name)
        child(plugin, 'topic', joint_position_topic(name))
        # Use bounded position feedback with joint damping instead of DART's
        # velocity actuator, which overshot on this model.
        child(plugin, 'p_gain', args.position_gain)
        child(plugin, 'i_gain', '0')
        child(plugin, 'd_gain', '0')
        child(plugin, 'cmd_min', '-1.4')
        child(plugin, 'cmd_max', '1.4')
        child(plugin, 'initial_position', '0')
    state = child(model, 'plugin', filename='gz-sim-joint-state-publisher-system',
                  name='gz::sim::systems::JointStatePublisher')
    child(state, 'topic', STATE_TOPIC)
    child(state, 'update_rate', '20')
    for name in JOINT_LIMITS:
        child(state, 'joint_name', name)

    root = ET.Element('sdf', version='1.9')
    world = child(root, 'world', name='dofbot_world')
    physics = child(world, 'physics', name='default', type='ignored')
    child(physics, 'max_step_size', '0.001')
    child(physics, 'real_time_factor', '1')
    for system, filename in [('Physics', 'physics'), ('UserCommands', 'user-commands'),
                             ('SceneBroadcaster', 'scene-broadcaster')]:
        child(world, 'plugin', filename='gz-sim-{}-system'.format(filename),
              name='gz::sim::systems::' + system)
    light = child(world, 'light', name='sun', type='directional')
    child(light, 'pose', '0 0 3 0 0 0')
    child(light, 'diffuse', '0.9 0.9 0.9 1')
    child(light, 'specular', '0.1 0.1 0.1 1')
    child(light, 'direction', '-0.5 0.2 -1')
    floor = child(world, 'model', name='ground_plane')
    child(floor, 'static', 'true')
    link = child(floor, 'link', name='ground')
    visual = child(link, 'visual', name='ground')
    plane = child(child(visual, 'geometry'), 'plane')
    child(plane, 'normal', '0 0 1')
    child(plane, 'size', '4 4')
    material = child(visual, 'material')
    child(material, 'ambient', '0.65 0.68 0.7 1')
    child(material, 'diffuse', '0.65 0.68 0.7 1')
    world.append(model)
    if args.pick_practice:
        add_pick_practice(world, link, model, args.webcam_offset or PRACTICE_CAMERA_OFFSET,
                          args.webcam_rpy or PRACTICE_CAMERA_RPY)
    ET.ElementTree(root).write(str(directory / 'dofbot.sdf'), encoding='utf-8', xml_declaration=True)

    gui = '''<?xml version="1.0"?>
<window><width>1100</width><height>760</height><dialog_on_exit>true</dialog_on_exit></window>
<plugin filename="MinimalScene" name="3D View">
  <gz-gui><title>DOFBOT</title><property type="bool" key="showTitleBar">false</property><property type="string" key="state">docked</property></gz-gui>
  <engine>ogre2</engine><scene>scene</scene>
  <ambient_light>0.5 0.5 0.5</ambient_light><background_color>0.88 0.9 0.93</background_color>
  <camera_pose>0.45 -0.45 0.5 0 0.33 2.35619449</camera_pose>
</plugin>
<plugin filename="EntityContextMenuPlugin" name="Entity Context Menu"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="VisualizationCapabilities" name="Visualization Capabilities"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="GzSceneManager" name="Scene Manager"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="InteractiveViewControl" name="Interactive view control"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="CameraTracking" name="Camera Tracking"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="MarkerManager" name="Marker Manager"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="Screenshot" name="Screenshot"><gz-gui><property key="state" type="string">floating</property><property key="x" type="double">0</property><property key="y" type="double">0</property><property key="width" type="double">50</property><property key="height" type="double">50</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="WorldControl" name="World control"><gz-gui><title>World control</title><property key="state" type="string">floating</property><property key="height" type="double">72</property><property key="showTitleBar" type="bool">false</property><anchors target="3D View"><line own="left" target="left"/><line own="bottom" target="bottom"/></anchors></gz-gui><play_pause>true</play_pause><step>true</step><start_paused>false</start_paused><use_event>true</use_event></plugin>
'''
    if args.pick_practice:
        gui = camera_gui(gui, topic=PRACTICE_CAMERA_TOPIC, title='가상 웹캠')
    (directory / 'gui.config').write_text(gui, encoding='utf-8')
    print('모델 준비 완료:', directory)
    directory_flag = '' if directory == SIM_DIR.resolve() else ' --directory ' + shlex.quote(str(directory))
    print('맥 터미널 A: python3 -m sim.dofbot_gz server' + directory_flag)
    print('맥 터미널 B: python3 -m sim.dofbot_gz gui' + directory_flag)


def tcp_drag_gui(config, env):
    if not (TCP_DRAG_BUILD / 'libDofbotTcpDrag.dylib').is_file():
        raise RuntimeError('집게 끝 마우스 플러그인을 먼저 빌드하세요. '
                           'cmake -S sim/gazebo_tcp_drag -B sim/gazebo_tcp_drag/build && '
                           'cmake --build sim/gazebo_tcp_drag/build')
    paths = [str(TCP_DRAG_BUILD)]
    if env.get('GZ_GUI_PLUGIN_PATH'):
        paths.append(env['GZ_GUI_PLUGIN_PATH'])
    env['GZ_GUI_PLUGIN_PATH'] = os.pathsep.join(paths)
    return config + '''
<plugin filename="KeyPublisher" name="Key Publisher">
  <gz-gui>
    <property key="state" type="string">floating</property>
    <property key="width" type="double">5</property>
    <property key="height" type="double">5</property>
    <property key="showTitleBar" type="bool">false</property>
  </gz-gui>
</plugin>
<plugin filename="DofbotTcpDrag" name="DOFBOT TCP Drag">
  <gz-gui>
    <property key="state" type="string">floating</property>
    <property key="width" type="double">5</property>
    <property key="height" type="double">5</property>
    <property key="showTitleBar" type="bool">false</property>
  </gz-gui>
</plugin>
'''


def camera_gui(config, *, topic=CAMERA_TOPIC, title='실물 카메라'):
    config = config.lstrip()
    if config.startswith('<?xml'):
        config = config.partition('?>')[2]
    layout = ET.fromstring('<config>' + config + '</config>')
    camera = ET.Element('plugin', filename='ImageDisplay', name=title)
    settings = child(camera, 'gz-gui')
    child(settings, 'title', title)
    child(settings, 'property', 'docked', key='state', type='string')
    child(settings, 'property', '660', key='width', type='double')
    child(settings, 'property', '490', key='height', type='double')
    child(camera, 'topic', topic)
    child(camera, 'topic_picker', 'false')
    child(camera, 'show_depth_flip', 'false')
    scene = layout.find("plugin[@filename='MinimalScene']")
    if scene is None:
        layout.append(camera)
    else:
        settings = scene.find('gz-gui')
        if settings is None:
            settings = child(scene, 'gz-gui')
        width = settings.find("property[@key='width']")
        if width is None:
            child(settings, 'property', '440', key='width', type='double')
        else:
            width.text = '440'
        layout.insert(list(layout).index(scene), camera)
    return '<?xml version="1.0"?>\n' + '\n'.join(ET.tostring(item, encoding='unicode') for item in layout)


def launch(args):
    directory = args.directory.expanduser().resolve()
    path = directory / ('dofbot.sdf' if args.command == 'server' else 'gui.config')
    if not path.is_file():
        raise ValueError('먼저 prepare를 실행하세요: {}'.format(path))
    if shutil.which('gz') is None:
        raise RuntimeError('gz 명령을 찾을 수 없습니다. Gazebo 설치를 확인하세요.')
    env = environment()
    tcp_drag = getattr(args, 'tcp_drag', False)
    camera = getattr(args, 'camera', False)
    if tcp_drag or camera:
        config = path.read_text(encoding='utf-8')
        filename = 'gui'
        if camera:
            config = camera_gui(config)
            filename += '-camera'
        if tcp_drag:
            config = tcp_drag_gui(config, env)
            filename += '-tcp-drag'
        path = directory / (filename + '.config')
        path.write_text(config, encoding='utf-8')
    command = (['gz', 'sim', '-s', '-r', '-v', '3', str(path)] if args.command == 'server'
               else ['gz', 'sim', '-g', '-v', '3', '--gui-config', str(path)])
    if camera:
        camera_python = BASE / '.venv-teleop' / 'bin' / 'python'
        if not camera_python.is_file() or shutil.which('ffmpeg') is None:
            raise RuntimeError('실물 카메라에는 .venv-teleop과 ffmpeg가 필요합니다.')
        relay_command = [str(camera_python), '-m', 'sim.gazebo_camera', str(args.camera_port)]
        with subprocess.Popen(relay_command, cwd=BASE, env=env) as relay:
            try:
                result = subprocess.run(command, env=env)
                if result.returncode:
                    raise RuntimeError('Gazebo GUI가 종료되었습니다 (코드 {}).'.format(result.returncode))
            except KeyboardInterrupt:
                pass
            finally:
                if relay.poll() is None:
                    relay.terminate()
        return
    # Inherit the terminal so Ctrl+C stops the simulation normally.
    os.execvpe('gz', command, env)


def require_single_state_publisher():
    info = gz(['topic', '-i', '-t', STATE_TOPIC], timeout=5)
    _, _, section = info.partition('Publishers [Address, Message Type]:')
    publishers = []
    for line in section.lstrip('\r\n').splitlines():
        if not line.startswith('  '):
            break
        if line.strip():
            publishers.append(line.strip())
    if not publishers:
        raise RuntimeError('관절 상태를 보내는 Gazebo 서버를 찾지 못했습니다. 서버와 GZ_PARTITION을 확인하세요.')
    if len(publishers) > 1:
        raise RuntimeError('같은 토픽에 관절 상태 발행자가 {}개 있습니다. '
                           'Gazebo 서버 하나만 사용하거나 별도 GZ_PARTITION에서 다시 시작하세요.'.format(len(publishers)))


def read_positions(timeout=10):
    output = gz(['topic', '-e', '-t', STATE_TOPIC, '-n', '1', '--json-output'], timeout)
    pending = output.lstrip()
    if not pending:
        raise RuntimeError('Gazebo 관절 상태 응답이 비어 있습니다.')

    decoder = json.JSONDecoder()
    message = None
    while pending:
        try:
            message, end = decoder.raw_decode(pending)
        except json.JSONDecodeError as error:
            # Echo can emit another update before exiting. Keep the last
            # complete snapshot if exit interrupted the final JSON line.
            if message is not None and pending.startswith('{') and '\n' not in pending:
                break
            raise RuntimeError('관절 상태 JSON을 읽지 못했습니다 ({}): {}'.format(
                error, pending[:240])) from error
        pending = pending[end:].lstrip()
    return positions_from_message(message)


def positions_from_message(message):
    if not isinstance(message, dict) or message.get('name') != MODEL:
        raise RuntimeError('다른 모델의 상태 응답입니다. 서버와 GZ_PARTITION을 확인하세요.')
    positions = {}
    joints = message.get('joint', [])
    if not isinstance(joints, list) or any(not isinstance(joint, dict) for joint in joints):
        raise RuntimeError('Gazebo 관절 상태 메시지 형식을 확인하세요.')
    for joint in joints:
        name = joint.get('name')
        if name not in JOINT_LIMITS:
            continue
        if name in positions or not isinstance(joint.get('axis1'), dict):
            raise RuntimeError('관절 응답에 축 위치가 없거나 중복됐습니다: ' + name)
        # Proto3 JSON may omit a scalar with its default value (0).
        angle = joint['axis1'].get('position', 0.0)
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
            raise RuntimeError('유효하지 않은 관절 위치: ' + name)
        positions[name] = math.degrees(angle)
    if set(positions) != set(JOINT_LIMITS):
        raise RuntimeError('joint1~joint5 상태를 모두 받지 못했습니다. 모델 준비 상태를 확인하세요.')
    return positions


def show_status(args):
    for name, angle in sorted(read_positions().items()):
        print('{} 현재 가상 각도: {:.2f}°'.format(name, angle))


def capture(args):
    directory = args.directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    previous = set(directory.glob('*.png'))
    output = gz(['service', '-s', '/gui/screenshot', '--reqtype', 'gz.msgs.StringMsg',
                 '--reptype', 'gz.msgs.Boolean', '--timeout', '5000',
                 '--req', 'data: ' + json.dumps(str(directory))])
    if 'true' not in output.lower():
        raise RuntimeError('Gazebo 화면 내보내기 응답 실패: ' + output)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        new = [p for p in directory.glob('*.png') if p not in previous and p.stat().st_size > 0]
        if new:
            path = max(new, key=lambda p: p.stat().st_mtime)
            print('Gazebo 화면 이미지:', path)
            return path
        time.sleep(0.1)
    raise RuntimeError('렌더링 이미지가 생성되지 않았습니다. GUI가 실행 중인지 확인하세요.')


def save_result(path, result):
    # Never overwrite a previous experiment, and never leave a partial result.
    with tempfile.TemporaryDirectory(dir=str(path.parent)) as temp:
        candidate = Path(temp) / 'result.json'
        candidate.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.link(str(candidate), str(path))


@contextmanager
def trace_joint_states(enabled):
    if not enabled:
        yield
        return

    with tempfile.TemporaryFile() as recorded:
        process = subprocess.Popen(
            ['gz', 'topic', '-e', '-t', STATE_TOPIC, '--json-output'],
            stdout=recorded, env=environment(), start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 5
            while os.fstat(recorded.fileno()).st_size == 0:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('목표를 보내기 전에 Gazebo 추적 데이터를 기다리다 실패했습니다.')
                time.sleep(0.05)
            yield
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            recorded.seek(0)
            print_trace_summary(recorded)


def print_trace_summary(recorded):
    first = last = None
    bounds = {}
    count = skipped = 0
    for line in recorded:
        if not line.strip():
            continue
        try:
            if not line.endswith(b'\n'):
                raise ValueError('incomplete line')
            angles = positions_from_message(json.loads(line))
        except (RuntimeError, TypeError, ValueError):
            skipped += 1
            continue
        if first is None:
            first = angles
            bounds = {name: (angle, angle) for name, angle in angles.items()}
        else:
            for name, angle in angles.items():
                lower, upper = bounds[name]
                bounds[name] = (min(lower, angle), max(upper, angle))
        last = angles
        count += 1
    print(f'가상 관절 추적: 관절 상태 {count}건 · 건너뛴 메시지 {skipped}건')
    if first is not None:
        for name in sorted(bounds):
            lower, upper = bounds[name]
            print(f'{name} 시작 {first[name]:.2f}° · 최저 {lower:.2f}° · 최고 {upper:.2f}° · 마지막 {last[name]:.2f}°')


def move_to_targets(targets, positions, timeout):
    sampled_bounds = {name: (positions[name], positions[name]) for name in targets}
    for name, angle in targets.items():
        gz(['topic', '-t', joint_position_topic(name),
            '-m', 'gz.msgs.Double', '-p', 'data: {:.16g}'.format(math.radians(angle)), '-n', '1'])

    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        positions = read_positions(timeout=min(10, max(1, deadline - time.monotonic())))
        for name, (lower, upper) in sampled_bounds.items():
            sampled_bounds[name] = (min(lower, positions[name]), max(upper, positions[name]))
        stable = stable + 1 if all(abs(positions[n] - a) <= 0.5 for n, a in targets.items()) else 0
        if stable >= 3:
            return positions
        time.sleep(0.1)

    details = '; '.join('{} 목표 {:g}°, 마지막 {:.2f}°, 조회 범위 {:.2f}~{:.2f}°'.format(
        name, target, positions[name], *sampled_bounds[name]) for name, target in targets.items())
    raise RuntimeError('가상 관절이 목표에 도달하지 않았습니다. 결과 파일 생성 없이 종료합니다. ' + details)


def simulate(args):
    path = args.result.expanduser().resolve()
    if path.exists():
        raise ValueError('이미 존재하는 결과 파일입니다. 새 이름을 지정하세요: {}'.format(path))
    if not path.parent.is_dir():
        raise ValueError('결과를 저장할 폴더가 없습니다: {}'.format(path.parent))
    targets = {}
    for assignment in args.targets:
        name, separator, text = assignment.partition('=')
        if not separator or name in targets:
            raise ValueError('관절마다 한 번 지정하세요. 예: joint3=5')
        angle = float(text)
        validate_angle(name, angle)
        targets[name] = angle

    require_single_state_publisher()
    positions = read_positions()  # Require the complete model before sending a command.
    with trace_joint_states(getattr(args, 'trace', False)):
        positions = move_to_targets(targets, positions, args.timeout)

    measured = {name: round(positions[name], 4) for name in targets}
    for name, angle in measured.items():
        validate_angle(name, angle)
        print('{} 입력 {:g}° → Gazebo 결과 {:g}°'.format(name, targets[name], angle))
    save_result(path, {'model': MODEL, 'measured_deg': measured,
                       'requested_deg': targets, 'simulator': 'gazebo-jetty'})
    print('결과 파일:', path)


def teleop(args):
    try:
        from sim.dofbot_teleop import run
    except ImportError as error:
        raise RuntimeError('키보드 조작은 .venv-teleop/bin/python으로 실행하세요. {}'.format(error)) from error
    if args.joystick:
        from sim.dofbot_gamepad import F710

        with F710(require_lb=not args.no_lb) as pad:
            run(args, pad=pad)
    else:
        run(args)


def gamepad_check(args):
    from sim.dofbot_gamepad import check

    try:
        check(args)
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    p = commands.add_parser('prepare', help='경량 로봇 모델과 맥용 월드 준비')
    p.add_argument('--archive', type=Path, default=BASE / 'models' / 'dofbot_visual_lite.tar.gz')
    p.add_argument('--output', type=Path, default=SIM_DIR)
    p.add_argument('--position-gain', type=int, choices=(6, 20), default=6,
                   help='가상 관절의 목표각 응답 강도 (기본 6)')
    p.add_argument('--pick-practice', action='store_true', help='가상 웹캠과 집기 연습용 상자 추가')
    p.add_argument('--webcam-offset', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='5번 모터 하우징 link4 기준 웹캠 장착 위치 (m, 기본 -0.0714 -0.0481 -0.0006)')
    p.add_argument('--webcam-rpy', type=float, nargs=3, metavar=('ROLL', 'PITCH', 'YAW'),
                   help='link4 기준 웹캠 회전 (°, 기본 90 0 180)')
    p.set_defaults(run=prepare)
    for command in ('server', 'gui'):
        p = commands.add_parser(command)
        p.add_argument('--directory', type=Path, default=SIM_DIR)
        if command == 'gui':
            p.add_argument('--tcp-drag', action='store_true', help='집게 끝 축 마우스 드래그와 키보드 입력 추가')
            p.add_argument('--camera', action='store_true', help='Jetson 실물 카메라 영상 패널 추가')
            p.add_argument('--camera-port', type=int, default=CAMERA_PORT,
                           help='맥에 전달된 영상 포트 (기본 8765)')
        p.set_defaults(run=launch)
    commands.add_parser('status', help='가상 관절 현재각 조회').set_defaults(run=show_status)
    p = commands.add_parser('capture', help='Gazebo 카메라 화면을 PNG로 저장')
    p.add_argument('--directory', type=Path, default=SIM_DIR / 'screenshots')
    p.set_defaults(run=capture)
    p = commands.add_parser('simulate', help='가상 이동 후 Gazebo 응답값 저장')
    p.add_argument('targets', nargs='+', help='예: joint3=5')
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=20)
    p.add_argument('--trace', action='store_true', help='이동 전부터 모든 가상 관절의 각도 범위를 출력')
    p.set_defaults(run=simulate)
    p = commands.add_parser('teleop', help='Gazebo Key Publisher로 가상 관절과 집게 끝 조작')
    p.add_argument('--directory', type=Path, default=SIM_DIR, help='실행 중인 가제보 모델의 SDF 폴더')
    p.add_argument('--calibration', type=Path, help='실물 보정 파일과 같은 범위로 가상 목표를 제한')
    p.add_argument('--joystick', action='store_true', help='Logitech F710으로 집게 끝 이동')
    p.add_argument('--gripper', action='store_true', help='F710 A/B로 실물 집게 닫기·열기 요청')
    p.add_argument('--no-lb', action='store_true', help='스틱을 중앙에 둔 뒤 LB 없이 조이스틱 조작')
    p.add_argument('--joint-step-deg', type=float, choices=(1.0, 1.25), default=1.0,
                   help='F710 개별 관절 모드의 최대 목표 변경폭 (기본 1°)')
    p.set_defaults(run=teleop)
    p = commands.add_parser('gamepad-check', help='맥에서 Logitech F710 연결과 스틱 입력 확인')
    p.add_argument('--watch', action='store_true', help='스틱과 LB의 값이 바뀔 때마다 출력')
    p.set_defaults(run=gamepad_check)
    args = parser.parse_args()
    if not args.command:
        parser.error('prepare, server, gui, status, capture, simulate, teleop, gamepad-check 중 선택하세요.')
    if args.command == 'prepare':
        settings = (args.webcam_offset or []) + (args.webcam_rpy or [])
        if settings and not args.pick_practice:
            parser.error('--webcam-offset과 --webcam-rpy는 --pick-practice와 함께 사용하세요.')
        if any(not math.isfinite(value) for value in settings):
            parser.error('웹캠 위치와 회전은 유한한 숫자로 지정하세요.')
    if args.command == 'teleop' and args.no_lb and not args.joystick:
        parser.error('--no-lb는 --joystick과 함께 사용하세요.')
    if args.command == 'teleop' and args.gripper and not args.joystick:
        parser.error('--gripper는 --joystick과 함께 사용하세요.')
    if args.command == 'gui' and not 1 <= args.camera_port <= 65535:
        parser.error('--camera-port는 1~65535로 지정하세요.')
    if hasattr(args, 'timeout') and (not math.isfinite(args.timeout) or not 1 <= args.timeout <= 120):
        parser.error('--timeout은 1~120초입니다.')
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError, ET.ParseError, tarfile.TarError) as error:
        parser.exit(1, str(error) + '\n')


if __name__ == '__main__':
    main()
