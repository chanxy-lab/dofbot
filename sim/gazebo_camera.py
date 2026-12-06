import argparse
import signal
import subprocess
import time

from gz.msgs.image_pb2 import Image, RGB_INT8
from gz.transport import Node

from sim.dofbot_gz import CAMERA_PORT, CAMERA_TOPIC


TIMEOUT_US = '2000000'


def read_frame(pipe):
    magic = pipe.readline(16)
    if not magic:
        return None
    if magic != b'P6\n':
        raise ValueError('JPEG 디코더가 RGB 프레임을 반환하지 않았습니다.')
    width, height = map(int, pipe.readline(48).split())
    if width <= 0 or height <= 0 or pipe.readline(8) != b'255\n':
        raise ValueError('잘못된 RGB 프레임 헤더입니다.')
    size = width * height * 3
    data = pipe.read(size)
    if len(data) != size:
        return None
    return Image(width=width, height=height, step=width * 3, pixel_format_type=RGB_INT8, data=data)


def handle_stop(signum, frame):
    raise KeyboardInterrupt


def run(port):
    signal.signal(signal.SIGTERM, handle_stop)
    node = Node()
    publisher = node.advertise(CAMERA_TOPIC, Image)
    if not publisher:
        raise RuntimeError('가제보 카메라 토픽을 열지 못했습니다.')

    blank = Image(width=640, height=480, step=640 * 3, pixel_format_type=RGB_INT8, data=b'\x28' * (640 * 480 * 3))
    command = [
        'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-rw_timeout', TIMEOUT_US,
        '-f', 'mpjpeg', '-probesize', '4096', '-analyzeduration', '0', '-i', 'http://127.0.0.1:{}/live'.format(port),
        '-an', '-c:v', 'ppm', '-pix_fmt', 'rgb24', '-f', 'image2pipe', 'pipe:1',
    ]
    print('가제보 실물 카메라 · 터미널 E의 영상 연결을 기다립니다.', flush=True)
    publisher.publish(blank)
    while True:
        connected = False
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decoder:
            try:
                # A stalled server can return its last JPEG when a viewer reconnects.
                # Wait for a second frame before replacing the disconnected screen.
                if read_frame(decoder.stdout) is None:
                    time.sleep(0.5)
                    continue
                while True:
                    image = read_frame(decoder.stdout)
                    if image is None:
                        break
                    if not publisher.publish(image):
                        raise RuntimeError('가제보 카메라 프레임을 발행하지 못했습니다.')
                    if not connected:
                        connected = True
                        print('실물 카메라 연결 · {} × {}'.format(image.width, image.height), flush=True)
            finally:
                if decoder.poll() is None:
                    decoder.terminate()
                    try:
                        decoder.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        decoder.kill()
        if connected:
            publisher.publish(blank)
            print('카메라 연결이 끊겼습니다. 터미널 E의 영상에 다시 연결합니다.', flush=True)
        time.sleep(0.5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', nargs='?', type=int, default=CAMERA_PORT)
    args = parser.parse_args()
    try:
        run(args.port)
    except KeyboardInterrupt:
        pass
