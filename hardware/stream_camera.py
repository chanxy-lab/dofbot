import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
from multiprocessing import get_context
import os
import signal
import socket
from socketserver import ThreadingMixIn
import sys
from threading import Condition, Event, Thread
import time


MAX_FRAME_AGE = 1.5
CAPTURE_TIMEOUT = 4


PAGE = b'''<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>DOFBOT &#52852;&#47700;&#46972;</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #151515 }
  img { display: block; width: min(100vw, 960px); max-height: 100vh; object-fit: contain }
</style>
<img src="/live" alt="DOFBOT camera">
</html>'''


def capture_jpegs(device, backend, fps, output):
    # The parent owns Ctrl+C and can stop a capture that is blocked in the driver.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import cv2

    try:
        capture = (cv2.VideoCapture(device, cv2.CAP_V4L2) if backend == 'v4l2' else cv2.VideoCapture(device))
    except (AttributeError, cv2.error) as error:
        print('카메라 오류 ·', error, file=sys.stderr, flush=True)
        output.close()
        return
    try:
        if not capture.isOpened():
            raise RuntimeError('카메라 {}번을 열 수 없습니다.'.format(device))
        if backend == 'v4l2':
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        next_frame = 0.0
        while True:
            ok, image = capture.read()
            if not ok:
                raise RuntimeError('카메라 프레임을 읽지 못했습니다.')
            now = time.monotonic()
            if now < next_frame:
                continue
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError('카메라 영상을 JPEG로 변환하지 못했습니다.')
            output.send_bytes(encoded.tobytes())
            next_frame = now + 1 / fps
    except (RuntimeError, cv2.error) as error:
        print('카메라 오류 ·', error, file=sys.stderr, flush=True)
    except (BrokenPipeError, EOFError):
        pass
    finally:
        capture.release()
        output.close()


class Camera:
    """Keep the latest JPEG and restart capture if the camera driver stalls."""

    def __init__(self, device, backend, fps):
        self.capture_args = (device, backend, fps)
        self.stop = Event()
        self.changed = Condition()
        self.sequence = 0
        self.jpeg = None
        self.updated_at = 0.0
        self.closed = False

    def capture_once(self):
        context = get_context('spawn')
        incoming, outgoing = context.Pipe(duplex=False)
        worker = context.Process(target=capture_jpegs, args=(*self.capture_args, outgoing), daemon=True)
        try:
            worker.start()
            outgoing.close()
            deadline = time.monotonic() + CAPTURE_TIMEOUT
            while not self.stop.is_set():
                if not incoming.poll(0.2):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('새 영상이 들어오지 않습니다.')
                    continue
                jpeg = incoming.recv_bytes()
                with self.changed:
                    self.jpeg = jpeg
                    self.sequence += 1
                    self.updated_at = time.monotonic()
                    self.changed.notify_all()
                deadline = self.updated_at + CAPTURE_TIMEOUT
        finally:
            incoming.close()
            outgoing.close()
            if worker.pid is not None:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=1)
                if worker.is_alive():
                    try:
                        os.kill(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    worker.join()

    def run(self):
        try:
            while not self.stop.is_set():
                try:
                    self.capture_once()
                except (EOFError, OSError, RuntimeError):
                    print('카메라 입력이 멈췄습니다. USB 카메라를 다시 엽니다.', file=sys.stderr, flush=True)
                self.stop.wait(0.5)
        finally:
            with self.changed:
                self.closed = True
                self.changed.notify_all()

    def after(self, sequence):
        def has_fresh_frame():
            return self.sequence != sequence and time.monotonic() - self.updated_at <= MAX_FRAME_AGE

        with self.changed:
            self.changed.wait_for(lambda: self.closed or has_fresh_frame(), timeout=4)
            if self.closed or not has_fresh_frame():
                return None
            return self.sequence, self.jpeg


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == '/live':
            self.stream()
        else:
            self.send_error(404)

    def stream(self):
        camera = self.server.camera
        frame = camera.after(0)
        if frame is None:
            self.send_error(503, 'Camera unavailable')
            return
        self.connection.settimeout(4)
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            while frame is not None:
                sequence, jpeg = frame
                headers = ('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n'.format(len(jpeg)))
                self.wfile.write(headers.encode('ascii') + jpeg + b'\r\n')
                frame = camera.after(sequence)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass


class CameraServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0, help='카메라 번호 (기본 0)')
    parser.add_argument('--port', type=int, default=8765, help='Jetson의 로컬 영상 포트 (기본 8765)')
    parser.add_argument('--fps', type=int, default=15, help='전송할 초당 영상 프레임 상한 (기본 15)')
    parser.add_argument('--backend', choices=('auto', 'v4l2'), default='auto',
                        help='USB 카메라 읽기 방식 (v4l2는 Linux 카메라 장치에 직접 연결)')
    args = parser.parse_args()
    if args.device < 0 or not 1 <= args.port <= 65535 or not 1 <= args.fps <= 60:
        parser.error('--device는 0 이상, --port는 1~65535, --fps는 1~60으로 지정하세요.')

    if find_spec('cv2') is None:
        parser.exit(1, 'Jetson에서 OpenCV를 찾을 수 없습니다.\n')

    try:
        with CameraServer(('127.0.0.1', args.port), Viewer) as server:
            server.camera = Camera(args.device, args.backend, args.fps)
            worker = Thread(target=server.camera.run, daemon=True)
            worker.start()
            print('카메라 {}번 ({}) · Jetson 127.0.0.1:{} · 종료는 Ctrl+C'.format(
                args.device, args.backend, args.port), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.camera.stop.set()
                worker.join(timeout=2)
    except OSError as error:
        parser.exit(1, '카메라 서버 오류 · {}\n'.format(error))


if __name__ == '__main__':
    main()
