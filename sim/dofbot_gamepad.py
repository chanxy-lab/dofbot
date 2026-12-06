import ctypes as c
from ctypes.util import find_library
import math
import os
import time
from typing import NamedTuple


LOGITECH = 0x046D
F710_DINPUT = 0xC219
F710_PRODUCTS = {F710_DINPUT: 'D', 0xC21F: 'X'}
SDL_INIT_GAMEPAD = 0x00002000
LEFT_X, LEFT_Y, RIGHT_X, RIGHT_Y = range(4)
STICK_AXES = (LEFT_X, LEFT_Y, RIGHT_X, RIGHT_Y)
LEFT_SHOULDER = 9
BUTTON_A, BUTTON_B, BUTTON_X = 0, 1, 2
DPAD_UP, DPAD_DOWN, DPAD_LEFT, DPAD_RIGHT = 11, 12, 13, 14
CONTROL_BUTTONS = (LEFT_SHOULDER, BUTTON_X, DPAD_LEFT, DPAD_RIGHT, BUTTON_A, BUTTON_B,
                   DPAD_UP, DPAD_DOWN)
DEAD_ZONE = 0.22
HID_INPUT_TIMEOUT = 0.4
TURN_START_RADIUS = 0.35
TURN_STOP_RADIUS = 0.26
TURN_DEADBAND = math.radians(2)
TURN_FULL_STEP = math.radians(15)
PAD_SAMPLE_PERIOD = 0.02


class PadState(NamedTuple):
    left_x: int
    left_y: int
    right_x: int
    right_y: int
    lb: bool
    toggle: bool
    select: int
    a: bool
    b: bool
    depth: int = 0


class PadMotion(NamedTuple):
    translation: tuple[float, float, float]
    base_turn: float
    joint_turn: float


class HidDeviceInfo(c.Structure):
    pass


HidDeviceInfo._fields_ = [
    ('path', c.c_char_p), ('vendor_id', c.c_ushort), ('product_id', c.c_ushort),
    ('serial_number', c.c_void_p), ('release_number', c.c_ushort),
    ('manufacturer_string', c.c_void_p), ('product_string', c.c_wchar_p),
    ('usage_page', c.c_ushort), ('usage', c.c_ushort), ('interface_number', c.c_int),
    ('interface_class', c.c_int), ('interface_subclass', c.c_int), ('interface_protocol', c.c_int),
    ('bus_type', c.c_int), ('next', c.POINTER(HidDeviceInfo)),
]


def load_sdl():
    for path in (os.environ.get('DOFBOT_SDL3'), '/opt/homebrew/opt/sdl3/lib/libSDL3.dylib',
                 '/usr/local/opt/sdl3/lib/libSDL3.dylib', find_library('SDL3')):
        if path:
            try:
                return c.CDLL(path)
            except OSError:
                continue
    raise RuntimeError('SDL3 라이브러리가 필요합니다. 맥에서 brew install sdl3를 실행하세요.')


def configure_sdl(sdl):
    void, uint, integer, boolean, string = c.c_void_p, c.c_uint32, c.c_int, c.c_bool, c.c_char_p
    hid_info = c.POINTER(HidDeviceInfo)
    signatures = (
        ('SDL_SetHint', boolean, string, string),
        ('SDL_Init', boolean, uint), ('SDL_Quit', None), ('SDL_GetError', string),
        ('SDL_GetJoysticks', c.POINTER(uint), c.POINTER(integer)), ('SDL_free', None, void),
        ('SDL_GetJoystickNameForID', string, uint),
        ('SDL_GetJoystickVendorForID', c.c_uint16, uint), ('SDL_GetJoystickProductForID', c.c_uint16, uint),
        ('SDL_IsGamepad', boolean, uint), ('SDL_OpenGamepad', void, uint), ('SDL_CloseGamepad', None, void),
        ('SDL_SetGamepadEventsEnabled', None, boolean), ('SDL_UpdateGamepads', None),
        ('SDL_GamepadConnected', boolean, void), ('SDL_GamepadHasAxis', boolean, void, integer),
        ('SDL_GamepadHasButton', boolean, void, integer),
        ('SDL_GetGamepadAxis', c.c_int16, void, integer), ('SDL_GetGamepadButton', boolean, void, integer),
        ('SDL_hid_init', integer), ('SDL_hid_exit', integer),
        ('SDL_hid_enumerate', hid_info, c.c_ushort, c.c_ushort), ('SDL_hid_free_enumeration', None, hid_info),
        ('SDL_hid_open_path', void, string), ('SDL_hid_close', None, void),
        ('SDL_hid_read_timeout', integer, void, c.POINTER(c.c_ubyte), c.c_size_t, integer),
        ('SDL_hid_get_input_report', integer, void, c.POINTER(c.c_ubyte), c.c_size_t),
    )
    for name, result, *arguments in signatures:
        function = getattr(sdl, name)
        function.restype = result
        function.argtypes = arguments


def stick_value(raw):
    normalized = raw / (32768 if raw < 0 else 32767)
    magnitude = max(0.0, (abs(normalized) - DEAD_ZONE) / (1 - DEAD_ZONE))
    return math.copysign(magnitude, normalized)


def dinput_sample(report):
    if len(report) != 8 or report[0] != 1:
        return None
    # Report 1: four 8-bit axes, a 4-bit hat and 12 buttons. LB is button 5.
    axes = tuple(raw * 257 - 32768 for raw in report[1:5])
    hat = report[5] & 0x0f
    select = int(hat in (1, 2, 3)) - int(hat in (5, 6, 7))
    depth = int(hat in (3, 4, 5)) - int(hat in (7, 0, 1))
    return PadState(*axes, bool(report[6] & 1), bool(report[5] & 0x10), select,
                    bool(report[5] & 0x20), bool(report[5] & 0x40), depth)


class StickInput:
    """Require centered sticks before allowing motion."""

    def __init__(self, require_lb=True):
        self.require_lb = require_lb
        self.released = False
        self.enabled = False
        self.turn_angle = None

    def circular_turn(self, state):
        radius = TURN_START_RADIUS if self.turn_angle is None else TURN_STOP_RADIUS
        if math.hypot(state.left_x, state.left_y) < radius * 32768:
            self.turn_angle = None
            return 0.0

        angle = math.atan2(-state.left_y, state.left_x)
        if self.turn_angle is None:
            self.turn_angle = angle
            return 0.0
        delta = math.remainder(angle - self.turn_angle, math.tau)
        if abs(delta) < TURN_DEADBAND:
            return 0.0
        self.turn_angle = angle
        # A jump across the stick can skip the center between polls.
        if abs(delta) > 2 * math.pi / 3:
            return 0.0
        return max(-1.0, min(1.0, delta / TURN_FULL_STEP))

    def motion(self, state):
        left_y = -stick_value(state.left_y)
        right_x, right_y = stick_value(state.right_x), stick_value(state.right_y)
        lateral = float(state.select) if state.select else right_x
        # The arm faces local -Y, so its right side is local -X.
        vector = (-lateral, float(state.depth), -right_y)
        magnitude = math.hypot(*vector)
        centered = magnitude == 0 and stick_value(state.left_x) == 0 and left_y == 0
        if self.require_lb:
            if not state.lb:
                self.released = True
                self.enabled = False
            elif self.released:
                self.enabled = centered
                self.released = False
        elif centered:
            self.enabled = True
        if not self.enabled or centered:
            self.turn_angle = None
            return None
        translation = tuple(value / max(1.0, magnitude) for value in vector)
        return PadMotion(translation, self.circular_turn(state), left_y)


class F710:
    def __init__(self, require_lb=True):
        self.sdl = load_sdl()
        configure_sdl(self.sdl)
        self.require_lb = require_lb
        self.handle = None
        self.hid = None
        self.hid_initialized = False
        self.hid_buffer = None
        self.hid_polling = False
        self.last_hid_input = None
        self.last_hid_time = 0.0
        self.name = None
        self.last_buttons = None
        self.reset()

    def __enter__(self):
        self.sdl.SDL_SetHint(b'SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', b'1')
        if not self.sdl.SDL_Init(SDL_INIT_GAMEPAD):
            raise RuntimeError('SDL3 초기화 실패 · ' + self.error())
        try:
            self.sdl.SDL_SetGamepadEventsEnabled(False)
            self.sdl.SDL_UpdateGamepads()
            self.open_f710()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.handle:
            self.sdl.SDL_CloseGamepad(self.handle)
        self.handle = None
        if self.hid:
            self.sdl.SDL_hid_close(self.hid)
        self.hid = None
        if self.hid_initialized:
            self.sdl.SDL_hid_exit()
            self.hid_initialized = False
        self.sdl.SDL_Quit()

    def error(self):
        return (self.sdl.SDL_GetError() or b'').decode(errors='replace')

    def open_f710(self):
        count = c.c_int()
        devices = self.sdl.SDL_GetJoysticks(c.byref(count))
        if not devices:
            raise RuntimeError('맥에서 게임패드 목록을 읽지 못했습니다. ' + self.error())
        candidates, names = [], []
        try:
            for i in range(count.value):
                device = devices[i]
                name = (self.sdl.SDL_GetJoystickNameForID(device) or b'').decode(errors='replace')
                vendor = self.sdl.SDL_GetJoystickVendorForID(device)
                product = self.sdl.SDL_GetJoystickProductForID(device)
                names.append('{} [{:04X}:{:04X}]'.format(name or '이름 없음', vendor, product))
                if vendor == LOGITECH and product in F710_PRODUCTS:
                    candidates.append((device, name, F710_PRODUCTS[product]))
        finally:
            self.sdl.SDL_free(devices)
        if not candidates:
            if self.open_dinput_hid():
                return
            detected = ', '.join(names) or '없음'
            raise RuntimeError('F710을 찾지 못했습니다. D 모드와 USB 수신기를 확인하세요. 감지된 장치 · ' + detected)
        if len(candidates) != 1:
            raise RuntimeError('F710 수신기가 여러 개 감지됐습니다. 조작할 수신기 하나를 연결하세요.')
        device, name, mode = candidates[0]
        if not self.sdl.SDL_IsGamepad(device):
            if mode == 'D' and self.open_dinput_hid():
                return
            raise RuntimeError('F710 수신기는 감지됐지만 SDL3 버튼 매핑을 찾지 못했습니다. 현재 모드 · ' + mode)
        self.handle = self.sdl.SDL_OpenGamepad(device)
        if not self.handle:
            raise RuntimeError('F710 입력을 열지 못했습니다. ' + self.error())
        if (not all(self.sdl.SDL_GamepadHasAxis(self.handle, axis) for axis in STICK_AXES)
                or not all(self.sdl.SDL_GamepadHasButton(self.handle, button) for button in CONTROL_BUTTONS)):
            raise RuntimeError('F710에서 필요한 스틱 축, LB, X, A, B 또는 십자키를 읽을 수 없습니다.')
        self.name = '{} · {} 모드'.format(name or 'Logitech F710', mode)

    def open_dinput_hid(self):
        if self.sdl.SDL_hid_init() != 0:
            return False
        self.hid_initialized = True
        devices = self.sdl.SDL_hid_enumerate(LOGITECH, F710_DINPUT)
        paths = {}
        try:
            current = devices
            while current:
                device = current.contents
                if device.path and device.usage_page == 1 and device.usage in (4, 5):
                    paths[device.path] = device.product_string
                current = device.next
        finally:
            if devices:
                self.sdl.SDL_hid_free_enumeration(devices)
        if not paths:
            return False
        if len(paths) != 1:
            raise RuntimeError('F710 수신기가 여러 개 감지됐습니다. 조작할 수신기 하나를 연결하세요.')
        path, name = next(iter(paths.items()))
        self.hid = self.sdl.SDL_hid_open_path(path)
        if not self.hid:
            raise RuntimeError('F710 D 모드 수신기는 확인됐지만 HID 입력을 열지 못했습니다. ' + self.error())
        self.name = '{} · D 모드 (HID)'.format(name or 'Logitech F710')
        self.hid_buffer = (c.c_ubyte * 64)()
        self.last_hid_input = None
        self.hid_polling = self.read_hid_report() is not None
        return True

    def read_hid_report(self):
        # GET_REPORT returns a current device sample even when the stick has not changed.
        self.hid_buffer[0] = 1
        size = self.sdl.SDL_hid_get_input_report(self.hid, self.hid_buffer, len(self.hid_buffer))
        return dinput_sample(self.hid_buffer[:size]) if size > 0 else None

    def sample_hid(self):
        if self.hid_polling:
            return self.read_hid_report()
        for _ in range(64):
            size = self.sdl.SDL_hid_read_timeout(self.hid, self.hid_buffer, len(self.hid_buffer), 0)
            if size < 0:
                raise RuntimeError('F710 HID 입력이 끊겼습니다. 다시 연결한 뒤 조작을 재시작하세요. ' + self.error())
            if size == 0:
                break
            current = dinput_sample(self.hid_buffer[:size])
            if current is not None:
                self.last_hid_input = current
                self.last_hid_time = time.monotonic()
        else:
            self.last_hid_input = None
        if time.monotonic() - self.last_hid_time > HID_INPUT_TIMEOUT:
            self.last_hid_input = None
        return self.last_hid_input

    def sample(self):
        if self.hid:
            return self.sample_hid()
        self.sdl.SDL_UpdateGamepads()
        if not self.sdl.SDL_GamepadConnected(self.handle):
            raise RuntimeError('F710 연결이 끊겼습니다. 다시 연결한 뒤 조작을 재시작하세요.')
        axes = tuple(self.sdl.SDL_GetGamepadAxis(self.handle, axis) for axis in STICK_AXES)
        lb, toggle, left, right, a, b, up, down = (
            self.sdl.SDL_GetGamepadButton(self.handle, button) for button in CONTROL_BUTTONS
        )
        return PadState(*axes, lb, toggle, int(right) - int(left), a, b, int(down) - int(up))

    def controls(self):
        current = self.sample()
        self.gripper_command = None
        if current is None:
            if self.input.enabled:
                print('F710 입력이 끊겨 새 이동 명령을 멈췄습니다.', flush=True)
            self.reset()
            self.last_buttons = None
            return None, False, 0
        previous = self.last_buttons
        self.last_buttons = current
        toggle = previous is not None and current.toggle and not previous.toggle
        select = current.select if previous is not None and current.select != previous.select else 0
        motion = self.input.motion(current)
        if self.input.enabled and previous is not None and current.a != current.b:
            if current.a and not previous.a:
                self.gripper_command = 'close'
            elif current.b and not previous.b:
                self.gripper_command = 'open'
        return motion, toggle, select

    def poll_controls(self, period):
        # Sample the gesture between Gazebo updates so fast circles aren't aliased.
        deadline = time.monotonic() + period
        turn, toggle, select, gripper = 0.0, False, 0, None
        while True:
            motion, toggled, selected = self.controls()
            toggle ^= toggled
            select += selected
            gripper = (self.gripper_command or gripper) if self.input.enabled else None
            if motion is not None and self.input.turn_angle is not None:
                turn += motion.base_turn
            else:
                turn = 0.0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(PAD_SAMPLE_PERIOD, remaining))
        self.gripper_command = gripper
        if motion is not None:
            motion = motion._replace(base_turn=max(-1.0, min(1.0, turn)))
        return motion, toggle, select

    def reset(self):
        self.input = StickInput(self.require_lb)


def check(args):
    with F710() as pad:
        print('F710 연결 확인 · ' + pad.name, flush=True)
        if args.watch:
            print('스틱을 움직이고 LB, X, A, B, 십자키를 눌러보세요. Ctrl+C로 종료합니다.', flush=True)
        previous = object()
        while True:
            current = pad.sample()
            if current != previous:
                if current is None:
                    print('수신기 연결됨 · 스틱과 버튼 입력 대기 중', flush=True)
                else:
                    print('왼쪽 X {:+6d} · 왼쪽 Y {:+6d} · 오른쪽 X {:+6d} · 오른쪽 Y {:+6d} · LB {} · X {} · A {} · B {} · 십자키 {} {}'.format(
                        current.left_x, current.left_y, current.right_x, current.right_y,
                        '눌림' if current.lb else '뗌', '눌림' if current.toggle else '뗌',
                        '눌림' if current.a else '뗌', '눌림' if current.b else '뗌',
                        {-1: '왼쪽', 0: '·', 1: '오른쪽'}[current.select],
                        {-1: '위', 0: '·', 1: '아래'}[current.depth]), flush=True)
                previous = current
            if not args.watch:
                return
            time.sleep(0.1)
