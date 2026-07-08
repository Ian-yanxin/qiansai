from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator


@dataclass(frozen=True)
class CameraProfile:
    device: str
    pixel_format: str
    width: int
    height: int
    fps: int
    io_mode: int

    def label(self) -> str:
        return f"{self.device} {self.pixel_format} {self.width}x{self.height}@{self.fps} io={self.io_mode}"


class FrameHub:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: bytes | None = None
        self._version = 0

    def set_frame(self, frame: bytes) -> None:
        with self._condition:
            self._frame = frame
            self._version += 1
            self._condition.notify_all()

    def wait_next(self, version: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        with self._condition:
            self._condition.wait_for(lambda: self._version != version, timeout=timeout)
            return self._version, self._frame


def run_text(command: list[str], timeout: int = 6) -> str:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout)
        output = (result.stdout or "") + (result.stderr or "")
        return output.strip() or f"exit={result.returncode}"
    except Exception as exc:
        return f"ERROR: {exc}"


def print_section(title: str, command: list[str]) -> None:
    print(f"\n[{title}]")
    print(run_text(command))


def iter_jpeg_frames(stream) -> Iterator[bytes]:
    buffer = bytearray()
    while True:
        chunk = stream.read(4096)
        if not chunk:
            return
        buffer.extend(chunk)
        while True:
            start = buffer.find(b"\xff\xd8")
            end = buffer.find(b"\xff\xd9", start + 2 if start >= 0 else 0)
            if start < 0:
                del buffer[:-2]
                break
            if end < 0:
                if start > 0:
                    del buffer[:start]
                break
            frame = bytes(buffer[start : end + 2])
            del buffer[: end + 2]
            yield frame


def camera_command(profile: CameraProfile, quality: int) -> list[str]:
    return [
        "gst-launch-1.0",
        "-q",
        "v4l2src",
        f"device={profile.device}",
        f"io-mode={profile.io_mode}",
        "!",
        f"video/x-raw,format={profile.pixel_format},width={profile.width},height={profile.height},framerate={profile.fps}/1",
        "!",
        "videoconvert",
        "!",
        "jpegenc",
        f"quality={quality}",
        "!",
        "fdsink",
        "fd=1",
    ]


def test_pattern_command(width: int, height: int, fps: int, quality: int) -> list[str]:
    return [
        "gst-launch-1.0",
        "-q",
        "videotestsrc",
        "is-live=true",
        "pattern=ball",
        "!",
        f"video/x-raw,width={width},height={height},framerate={fps}/1",
        "!",
        "videoconvert",
        "!",
        "jpegenc",
        f"quality={quality}",
        "!",
        "fdsink",
        "fd=1",
    ]


def wait_for_first_frame(command: list[str], timeout_sec: float) -> tuple[bool, str]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    deadline = time.time() + timeout_sec
    frame_found = False
    try:
        while time.time() < deadline:
            for frame in iter_jpeg_frames(process.stdout):
                if frame:
                    frame_found = True
                    break
            if frame_found or process.poll() is not None:
                break
            time.sleep(0.1)
    finally:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
    stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr else ""
    return frame_found, stderr.strip()


def capture_loop(hub: FrameHub, command: list[str]) -> None:
    while True:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert process.stdout is not None
            for frame in iter_jpeg_frames(process.stdout):
                hub.set_frame(frame)
            stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr else ""
            if stderr.strip():
                print("[capture]", stderr.strip())
        except Exception as exc:
            print(f"[capture] failed: {exc}")
        time.sleep(2)


def make_handler(hub: FrameHub):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in {"/", "/health"}:
                data = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path != "/stream.mjpg":
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            version = 0
            while True:
                version, frame = hub.wait_next(version)
                if not frame:
                    continue
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

        def log_message(self, format: str, *args) -> None:
            print("[http]", format % args)

    return Handler


def local_ips() -> list[str]:
    ips = ["127.0.0.1"]
    try:
        hostname = socket.gethostname()
        ips.extend(ip for ip in socket.gethostbyname_ex(hostname)[2] if not ip.startswith("127."))
    except Exception:
        pass
    return sorted(set(ips))


def default_profiles() -> list[CameraProfile]:
    devices = ["/dev/video23", "/dev/video31", "/dev/video0"]
    formats = ["NV12", "UYVY", "NV21"]
    sizes = [(640, 480), (320, 320), (800, 600)]
    io_modes = [2, 4, 1]
    profiles: list[CameraProfile] = []
    for device in devices:
        for width, height in sizes:
            for pixel_format in formats:
                for io_mode in io_modes:
                    profiles.append(CameraProfile(device, pixel_format, width, height, 5, io_mode))
    return profiles


def choose_profile(args) -> tuple[str, list[str]]:
    if args.source == "test":
        return "test pattern", test_pattern_command(args.width, args.height, args.fps, args.quality)

    if args.device:
        profile = CameraProfile(args.device, args.format, args.width, args.height, args.fps, args.io_mode)
        return profile.label(), camera_command(profile, args.quality)

    for profile in default_profiles():
        command = camera_command(profile, args.quality)
        print(f"[probe] trying {profile.label()}")
        ok, stderr = wait_for_first_frame(command, timeout_sec=args.probe_timeout)
        if ok:
            return profile.label(), command
        if stderr:
            last_line = stderr.splitlines()[-1]
            print(f"[probe] failed: {last_line}")
    raise SystemExit("No camera profile produced JPEG frames. Try --source test to check the web stream path.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime monitor smoke test")
    parser.add_argument("--source", choices=["camera", "test"], default="camera")
    parser.add_argument("--device", default="")
    parser.add_argument("--format", default="NV12")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--io-mode", type=int, default=2)
    parser.add_argument("--quality", type=int, default=70)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--probe-timeout", type=float, default=3.0)
    parser.add_argument("--skip-diagnostics", action="store_true")
    args = parser.parse_args()

    if shutil.which("gst-launch-1.0") is None:
        raise SystemExit("gst-launch-1.0 not found")

    if not args.skip_diagnostics:
        print_section("video devices", ["sh", "-c", "ls /dev/video* 2>/dev/null | sort | head -80"])
        print_section("media devices", ["sh", "-c", "ls /dev/media* 2>/dev/null | sort"])
        print_section("v4l2 list", ["sh", "-c", "command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices || true"])
        print_section("sensor logs", ["sh", "-c", "dmesg | grep -Ei 'ov13855|ov|mipi|csi|sensor|camera|i2c' | tail -80"])

    label, command = choose_profile(args)
    print(f"\n[selected] {label}")
    print("[command]", " ".join(command))

    hub = FrameHub()
    threading.Thread(target=capture_loop, args=(hub, command), daemon=True).start()
    for ip in local_ips():
        print(f"[open] http://{ip}:{args.port}/stream.mjpg")
    print("[stop] press Ctrl+C")
    ThreadingHTTPServer((args.host, args.port), make_handler(hub)).serve_forever()


if __name__ == "__main__":
    main()
