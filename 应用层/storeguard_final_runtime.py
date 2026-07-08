from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, time as clock_time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

from app_core import AppEvent, ApplicationController, EventType, JsonlStore, SystemMode
from communication import CommunicationConfig, ConfigurableHttpClient, ConfigurableMqttClient


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "final_runtime_config.json"


@dataclass(frozen=True)
class CameraProfile:
    device: str
    pixel_format: str
    width: int
    height: int
    fps: int
    io_mode: int
    quality: int


@dataclass(frozen=True)
class CaptureTask:
    minute_id: str
    mode: SystemMode
    video_path: Path
    audio_path: Path | None


class InferenceControl:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.generation = 0
        self.process: subprocess.Popen | None = None
        self.process_name = ""

    def snapshot(self) -> int:
        with self.lock:
            return self.generation

    def should_cancel(self, generation: int) -> bool:
        with self.lock:
            return generation != self.generation

    def set_process(self, name: str, process: subprocess.Popen) -> None:
        with self.lock:
            self.process = process
            self.process_name = name

    def clear_process(self, process: subprocess.Popen) -> None:
        with self.lock:
            if self.process is process:
                self.process = None
                self.process_name = ""

    def cancel_current(self, reason: str, store: JsonlStore | None = None) -> None:
        with self.lock:
            self.generation += 1
            process = self.process
            name = self.process_name
        if store is not None:
            store.append("runtime_warnings", {"timestamp": now_text(), "stage": "inference_cancel", "reason": reason, "process": name})
        if process is not None and process.poll() is None:
            print(f"[INFER] cancel process={name or process.pid} reason={reason}")
            terminate_process_tree(process)


class LedController:
    def __init__(self, led_name: str, patterns: dict[str, dict[str, Any]]) -> None:
        self.led_dir = Path("/sys/class/leds") / led_name
        self.patterns = patterns

    def set_mode(self, mode: SystemMode) -> None:
        pattern = self.patterns.get(mode.value) or self.patterns.get("BOOT") or {}
        if not self.led_dir.exists():
            print(f"[LED] {self.led_dir} not found")
            return
        try:
            self._write("trigger", str(pattern.get("trigger", "timer")))
            if "delay_on" in pattern:
                self._write("delay_on", str(pattern["delay_on"]))
            if "delay_off" in pattern:
                self._write("delay_off", str(pattern["delay_off"]))
            print(f"[LED] mode={mode.value} pattern={pattern}")
        except Exception as exc:
            print(f"[LED] failed: {exc}")

    def _write(self, name: str, value: str) -> None:
        (self.led_dir / name).write_text(value, encoding="utf-8")


class RuntimeDeviceAdapter:
    def __init__(self, store: JsonlStore, led: LedController, audio_config: dict[str, Any] | None = None) -> None:
        self.store = store
        self.led = led
        self.audio_config = audio_config or {}

    def play_audio(self, audio_name: str) -> None:
        self.store.append("device_commands", {"timestamp": now_text(), "command": "play_audio", "audio_name": audio_name})
        if not bool(self.audio_config.get("alarm_enabled", True)):
            print("[AUDIO] alarm play disabled")
            return
        configured_audio = {
            "alarm_warning.wav": str(self.audio_config.get("alarm_file") or ""),
            "vip.wav": str(self.audio_config.get("vip_file") or ""),
            "welcome_vip.wav": str(self.audio_config.get("vip_file") or ""),
        }
        path = Path(configured_audio.get(audio_name) or audio_name)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.exists():
            print(f"[AUDIO] skip play, file not found: {path}")
            return
        command_template = self.audio_config.get("alarm_command") or ["aplay", "{file}"]
        command = [str(part).replace("{file}", str(path)) for part in command_template]
        if not command or shutil.which(command[0]) is None:
            print(f"[AUDIO] skip play, command not found: {command[0] if command else 'empty'}")
            return
        print(f"[AUDIO] play {' '.join(command)}")
        threading.Thread(target=self._play_audio_once, args=(command,), daemon=True).start()

    def _play_audio_once(self, command: list[str]) -> None:
        for attempt in range(2):
            try:
                result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=8)
                if result.returncode == 0:
                    return
                err = result.stderr.decode("utf-8", errors="ignore").strip()
                print(f"[AUDIO] play failed attempt={attempt + 1} rc={result.returncode} {err}")
            except Exception as exc:
                print(f"[AUDIO] play failed attempt={attempt + 1}: {exc}")
            time.sleep(0.2)

    def set_led_state(self, state: str) -> None:
        try:
            self.led.set_mode(SystemMode(state.upper()))
        except ValueError:
            print(f"[LED] unknown state={state}")

    def capture_image(self, event_id: str) -> str:
        path = f"/userdata/home/evidence/{event_id}.jpg"
        self.store.append("device_commands", {"timestamp": now_text(), "command": "capture_image", "image_path": path})
        return path

    def record_clip(self, event_id: str, seconds: int = 20) -> str:
        path = f"/userdata/home/evidence/{event_id}_{seconds}s.avi"
        self.store.append("device_commands", {"timestamp": now_text(), "command": "record_clip", "video_path": path})
        return path


class FrameHub:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.frame: bytes | None = None
        self.version = 0
        self.recorders: list[Any] = []

    def set_frame(self, frame: bytes) -> None:
        with self.condition:
            self.frame = frame
            self.version += 1
            for recorder in list(self.recorders):
                recorder.write_frame(frame)
            self.condition.notify_all()

    def wait_next(self, version: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        with self.condition:
            self.condition.wait_for(lambda: self.version != version, timeout=timeout)
            return self.version, self.frame

    def attach_recorder(self, recorder: Any) -> None:
        with self.condition:
            self.recorders.append(recorder)

    def detach_recorder(self, recorder: Any) -> None:
        with self.condition:
            if recorder in self.recorders:
                self.recorders.remove(recorder)


class MjpegAviWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.min_interval = 1.0 / max(1, fps)
        self.next_write_at = 0.0
        self.frames = 0
        self.index: list[tuple[int, int]] = []
        self.file = path.open("wb")
        self._write_header()

    def _write_header(self) -> None:
        # Minimal AVI/MJPG container accepted by OpenCV VideoCapture.
        f = self.file
        us_per_frame = int(1_000_000 / max(1, self.fps))
        hdrl = bytearray()
        self.avih_total_frames_pos = len(hdrl) + 8 + 16
        avih = struct.pack(
            "<IIIIIIIIIIIIII",
            us_per_frame, 0, 0, 0x10, 0, 0, 1, 0,
            self.width * self.height * 3, self.width, self.height, 0, 0, 0,
        )
        hdrl += riff_chunk(b"avih", avih)
        self.strh_length_pos = len(hdrl) + 8 + 32
        strh = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"vids", b"MJPG", 0, 0, 0, 0, 1, self.fps, 0, 0,
            self.width * self.height * 3, 0xFFFFFFFF, 0,
            0, 0, self.width, self.height,
        )
        bitmap = struct.pack(
            "<IiiHH4sIiiII",
            40, self.width, self.height, 1, 24, b"MJPG",
            self.width * self.height * 3, 0, 0, 0, 0,
        )
        strl = riff_chunk(b"strh", strh) + riff_chunk(b"strf", bitmap)
        hdrl += riff_list(b"strl", strl)
        f.write(b"RIFF")
        self.riff_size_pos = f.tell()
        f.write(b"\x00\x00\x00\x00AVI ")
        f.write(riff_list(b"hdrl", bytes(hdrl)))
        self.hdrl_data_start = 24
        f.write(b"LIST")
        self.movi_size_pos = f.tell()
        f.write(b"\x00\x00\x00\x00movi")
        self.movi_data_start = f.tell()

    def write_frame(self, jpeg: bytes) -> None:
        now = time.monotonic()
        if now < self.next_write_at:
            return
        self.next_write_at = now + self.min_interval
        offset = self.file.tell() - self.movi_data_start
        self.file.write(b"00dc")
        self.file.write(struct.pack("<I", len(jpeg)))
        self.file.write(jpeg)
        if len(jpeg) % 2:
            self.file.write(b"\x00")
        self.index.append((offset, len(jpeg)))
        self.frames += 1

    def close(self) -> None:
        f = self.file
        idx_start = f.tell()
        for offset, size in self.index:
            f.write(b"00dc")
            f.write(struct.pack("<III", 0x10, offset, size))
        idx_size = f.tell() - idx_start
        f.write(b"idx1")
        f.write(struct.pack("<I", idx_size))
        end = f.tell()
        f.seek(self.movi_size_pos)
        f.write(struct.pack("<I", idx_start - self.movi_size_pos - 4))
        f.seek(self.hdrl_data_start + self.avih_total_frames_pos)
        f.write(struct.pack("<I", self.frames))
        f.seek(self.hdrl_data_start + self.strh_length_pos)
        f.write(struct.pack("<I", self.frames))
        f.seek(self.riff_size_pos)
        f.write(struct.pack("<I", end - 8))
        f.close()


class GStreamerMp4Writer:
    def __init__(self, path: Path, fps: int, bitrate: int) -> None:
        self.path = path
        self.frames = 0
        self.process = subprocess.Popen(
            self._command(path, fps, bitrate),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def _command(path: Path, fps: int, bitrate: int) -> list[str]:
        return [
            "gst-launch-1.0",
            "-q",
            "fdsrc",
            "fd=0",
            "!",
            "jpegparse",
            "!",
            "jpegdec",
            "!",
            "videoconvert",
            "!",
            f"video/x-raw,framerate={max(1, fps)}/1",
            "!",
            "x264enc",
            "tune=zerolatency",
            "speed-preset=ultrafast",
            f"bitrate={bitrate}",
            "!",
            "h264parse",
            "!",
            "mp4mux",
            "faststart=true",
            "!",
            "filesink",
            f"location={path}",
        ]

    def write_frame(self, jpeg: bytes) -> None:
        if self.process.stdin is None:
            return
        try:
            self.process.stdin.write(jpeg)
            self.process.stdin.flush()
            self.frames += 1
        except BrokenPipeError:
            pass

    def close(self) -> None:
        if self.process.stdin:
            try:
                self.process.stdin.close()
            except Exception:
                pass
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.terminate()
        if self.process.returncode not in (0, None):
            stderr = ""
            if self.process.stderr:
                stderr = self.process.stderr.read().decode("utf-8", errors="ignore")[-800:]
            print(f"[CAPTURE:MP4] gst failed rc={self.process.returncode} {stderr}")


def gst_has_element(name: str) -> bool:
    if shutil.which("gst-inspect-1.0") is None:
        return False
    return subprocess.run(
        ["gst-inspect-1.0", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def mp4_convert_commands(avi_path: Path, mp4_path: Path, fps: int, bitrate_kbps: int) -> list[list[str]]:
    source = [
        "gst-launch-1.0",
        "-q",
        "-e",
        "filesrc",
        f"location={avi_path}",
        "!",
        "avidemux",
        "!",
        "jpegdec",
        "!",
        "videoconvert",
        "!",
        "videorate",
        "!",
    ]
    sink = ["!", "mp4mux", "faststart=true", "!", "filesink", f"location={mp4_path}"]
    commands: list[list[str]] = []
    if gst_has_element("x264enc"):
        commands.append(
            source
            + [
                f"video/x-raw,framerate={max(1, fps)}/1",
                "!",
                "x264enc",
                "tune=zerolatency",
                "speed-preset=ultrafast",
                f"bitrate={bitrate_kbps}",
                f"key-int-max={max(1, fps)}",
                "!",
                "h264parse",
            ]
            + sink
        )
    if gst_has_element("mpph264enc"):
        commands.append(
            source
            + [
                f"video/x-raw,format=NV12,framerate={max(1, fps)}/1",
                "!",
                "mpph264enc",
                f"bps={bitrate_kbps * 1000}",
                "!",
                "h264parse",
            ]
            + sink
        )
    if gst_has_element("openh264enc"):
        commands.append(
            source
            + [
                f"video/x-raw,framerate={max(1, fps)}/1",
                "!",
                "openh264enc",
                f"bitrate={bitrate_kbps * 1000}",
                "!",
                "h264parse",
            ]
            + sink
        )
    if gst_has_element("avenc_mpeg4") and gst_has_element("mpeg4videoparse"):
        commands.append(
            source
            + [
                f"video/x-raw,framerate={max(1, fps)}/1",
                "!",
                "avenc_mpeg4",
                f"bitrate={bitrate_kbps * 1000}",
                "!",
                "mpeg4videoparse",
            ]
            + sink
        )
    return commands


def convert_avi_to_mp4(avi_path: Path, mp4_path: Path, fps: int, bitrate_kbps: int) -> None:
    if shutil.which("gst-launch-1.0") is None:
        raise RuntimeError("gst-launch-1.0 not found")
    if mp4_path.exists():
        mp4_path.unlink()
    commands = mp4_convert_commands(avi_path, mp4_path, fps, bitrate_kbps)
    if not commands:
        raise RuntimeError("no MP4 encoder found; need x264enc, mpph264enc, openh264enc, or avenc_mpeg4")
    errors: list[str] = []
    for command in commands:
        encoder = command[command.index("!") + 1] if "!" in command else "unknown"
        print(f"[CAPTURE:MP4] converting with {' '.join(command)}")
        result = subprocess.run(command, text=True, capture_output=True, timeout=90)
        if result.returncode == 0 and mp4_path.exists() and mp4_path.stat().st_size > 0:
            return
        stderr = (result.stderr or result.stdout or "")[-1000:]
        errors.append(f"rc={result.returncode}: {stderr}")
    raise RuntimeError("mp4 convert failed; " + " | ".join(errors))


def riff_chunk(tag: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 else b""
    return tag + struct.pack("<I", len(payload)) + payload + pad


def riff_list(tag: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 else b""
    return b"LIST" + struct.pack("<I", len(payload) + 4) + tag + payload + pad


def camera_command(profile: CameraProfile) -> list[str]:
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
        f"quality={profile.quality}",
        "!",
        "fdsink",
        "fd=1",
    ]


def default_camera_profiles(config: dict[str, Any]) -> list[CameraProfile]:
    camera = config["camera"]
    if not bool(camera.get("auto_probe", True)):
        return [CameraProfile(**{k: camera[k] for k in ["device", "pixel_format", "width", "height", "fps", "io_mode", "quality"]})]

    devices = camera.get("probe_devices") or [camera["device"], "/dev/video31", "/dev/video0"]
    formats = camera.get("probe_formats") or [camera["pixel_format"], "UYVY", "NV21", "NV12"]
    sizes = camera.get("probe_sizes") or [[camera["width"], camera["height"]], [800, 600], [320, 320]]
    io_modes = camera.get("probe_io_modes") or [camera["io_mode"], 4, 1, 2]
    fps = int(camera.get("fps", 5))
    quality = int(camera.get("quality", 70))

    profiles: list[CameraProfile] = []
    seen: set[tuple[str, str, int, int, int]] = set()
    for device in devices:
        for width, height in sizes:
            for pixel_format in formats:
                for io_mode in io_modes:
                    key = (str(device), str(pixel_format), int(width), int(height), int(io_mode))
                    if key in seen:
                        continue
                    seen.add(key)
                    profiles.append(CameraProfile(str(device), str(pixel_format), int(width), int(height), fps, int(io_mode), quality))
    return profiles


def wait_for_first_frame(command: list[str], timeout_sec: float) -> tuple[bool, str]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None

    frames: queue.Queue[bytes] = queue.Queue(maxsize=1)

    def read_frame() -> None:
        try:
            for frame in iter_jpeg_frames(process.stdout):
                if frame:
                    try:
                        frames.put_nowait(frame)
                    except queue.Full:
                        pass
                    break
        except Exception:
            pass

    reader = threading.Thread(target=read_frame, daemon=True)
    reader.start()
    try:
        frames.get(timeout=timeout_sec)
        frame_found = True
    except queue.Empty:
        frame_found = False
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
        reader.join(timeout=1)
    stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr else ""
    return frame_found, stderr.strip()


def choose_camera_profile(config: dict[str, Any]) -> CameraProfile:
    probe_timeout = float(config["camera"].get("probe_timeout", 3.0))
    for profile in default_camera_profiles(config):
        command = camera_command(profile)
        print(
            f"[CAMERA:PROBE] trying {profile.device} {profile.pixel_format} "
            f"{profile.width}x{profile.height}@{profile.fps} io={profile.io_mode}"
        )
        ok, stderr = wait_for_first_frame(command, probe_timeout)
        if ok:
            print(
                f"[CAMERA:PROBE] selected {profile.device} {profile.pixel_format} "
                f"{profile.width}x{profile.height}@{profile.fps} io={profile.io_mode}"
            )
            return profile
        if stderr:
            print(f"[CAMERA:PROBE] failed: {stderr.splitlines()[-1]}")
    raise RuntimeError("No camera profile produced frames")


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


def capture_loop(hub: FrameHub, profile: CameraProfile, stop_event: threading.Event) -> None:
    command = camera_command(profile)
    print("[CAMERA]", " ".join(command))
    while not stop_event.is_set():
        process = None
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert process.stdout is not None
            for frame in iter_jpeg_frames(process.stdout):
                if stop_event.is_set():
                    break
                hub.set_frame(frame)
            stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr else ""
            if stderr.strip():
                print("[CAMERA]", stderr.strip().splitlines()[-1])
        except Exception as exc:
            print(f"[CAMERA] failed: {exc}")
        finally:
            if process and process.poll() is None:
                process.terminate()
        stop_event.wait(2)


def make_live_handler(hub: FrameHub):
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
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

        def log_message(self, format: str, *args) -> None:
            print("[LIVE]", format % args)

    return Handler


class BehaviourUploadServer:
    def __init__(self, port: int, media_dir: Path, audio_dir: Path, on_payload: Callable[[dict[str, Any]], None]) -> None:
        self.port = port
        self.media_dir = media_dir
        self.audio_dir = audio_dir
        self.on_payload = on_payload
        self.server: ThreadingHTTPServer | None = None

    def start(self) -> None:
        self.media_dir.mkdir(parents=True, exist_ok=True)
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.path not in {"/upload", "/api/upload/video"}:
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    payload = parent.handle_upload(self)
                    parent.on_payload(payload)
                    body = json.dumps({"ok": True}, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as exc:
                    body = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:
                print("[BEHAVIOR:HTTP]", format % args)

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"[BEHAVIOR:HTTP] listening http://127.0.0.1:{self.port}/upload")

    def handle_upload(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("Content-Length", "0"))
        body = handler.rfile.read(length)
        content_type = handler.headers.get("Content-Type", "")
        fields, files = parse_form_body(content_type, body)
        track_id = str(fields.get("track_id", "unknown"))
        video_path = ""
        audio_path = ""
        if "file" in files:
            filename, data = files["file"]
            target = self.media_dir / f"{int(time.time())}_{filename}"
            with target.open("wb") as f:
                f.write(data)
            video_path = str(target)
        wav_files = list(self.audio_dir.glob("*.wav")) if self.audio_dir.exists() else []
        if wav_files:
            audio_path = str(max(wav_files, key=lambda path: path.stat().st_mtime))
        return {
            "event_type": "LOITERING",
            "track_id": track_id,
            "confidence": 0.9,
            "timestamp": now_text(),
            "video_path": video_path,
            "audio_path": audio_path,
            "extra": {"duration_sec": 30},
        }

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()


class SocketMqttSubscriber(threading.Thread):
    def __init__(
        self,
        host: str,
        port: int,
        topic_filter: str,
        client_id: str,
        on_message: Callable[[str, dict[str, Any]], None],
        stop_event: threading.Event,
        keepalive: int = 60,
    ) -> None:
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self.topic_filter = topic_filter
        self.client_id = client_id
        self.on_message = on_message
        self.stop_event = stop_event
        self.keepalive = keepalive

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._run_once()
            except Exception as exc:
                print(f"[MQTT:SUB] disconnected: {exc}")
                self.stop_event.wait(3)

    def _run_once(self) -> None:
        with socket.create_connection((self.host, self.port), timeout=5) as sock:
            sock.settimeout(2)
            sock.sendall(mqtt_connect_packet(self.client_id, self.keepalive))
            response = recv_exact(sock, 4)
            if response[0] != 0x20 or response[3] != 0:
                raise ConnectionError(f"bad connack: {response!r}")
            sock.sendall(mqtt_subscribe_packet(1, self.topic_filter))
            print(f"[MQTT:SUB] subscribed {self.topic_filter} at {self.host}:{self.port}")
            last_ping = time.time()
            while not self.stop_event.is_set():
                if time.time() - last_ping > max(10, self.keepalive // 2):
                    sock.sendall(bytes([0xC0, 0x00]))
                    last_ping = time.time()
                try:
                    packet_type, payload = recv_mqtt_packet(sock)
                except TimeoutError:
                    continue
                if packet_type >> 4 == 3:
                    topic, body = decode_publish(payload)
                    try:
                        data = json.loads(body)
                    except json.JSONDecodeError:
                        data = {"raw": body, "parse_error": True}
                    self.on_message(topic, data)


def mqtt_utf8(value: str) -> bytes:
    data = value.encode("utf-8")
    return len(data).to_bytes(2, "big") + data


def mqtt_remaining_length(length: int) -> bytes:
    encoded = bytearray()
    while True:
        digit = length % 128
        length //= 128
        if length > 0:
            digit |= 0x80
        encoded.append(digit)
        if length == 0:
            return bytes(encoded)


def mqtt_packet(packet_type_flags: int, payload: bytes) -> bytes:
    return bytes([packet_type_flags]) + mqtt_remaining_length(len(payload)) + payload


def mqtt_connect_packet(client_id: str, keepalive: int) -> bytes:
    variable = mqtt_utf8("MQTT") + bytes([4, 2]) + keepalive.to_bytes(2, "big")
    return mqtt_packet(0x10, variable + mqtt_utf8(client_id))


def mqtt_subscribe_packet(packet_id: int, topic_filter: str) -> bytes:
    variable = packet_id.to_bytes(2, "big")
    payload = mqtt_utf8(topic_filter) + bytes([0])
    return mqtt_packet(0x82, variable + payload)


def recv_exact(sock: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        try:
            chunk = sock.recv(length - len(data))
        except socket.timeout as exc:
            raise TimeoutError from exc
        if not chunk:
            raise ConnectionError("socket closed")
        data.extend(chunk)
    return bytes(data)


def recv_remaining_length(sock: socket.socket) -> int:
    multiplier = 1
    value = 0
    while True:
        digit = recv_exact(sock, 1)[0]
        value += (digit & 127) * multiplier
        if digit & 128 == 0:
            return value
        multiplier *= 128
        if multiplier > 128 * 128 * 128:
            raise ValueError("malformed remaining length")


def recv_mqtt_packet(sock: socket.socket) -> tuple[int, bytes]:
    fixed = recv_exact(sock, 1)[0]
    remaining = recv_remaining_length(sock)
    return fixed, recv_exact(sock, remaining)


def decode_publish(payload: bytes) -> tuple[str, str]:
    topic_len = int.from_bytes(payload[:2], "big")
    topic = payload[2 : 2 + topic_len].decode("utf-8")
    body = payload[2 + topic_len :].decode("utf-8")
    return topic, body


def parse_form_body(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    if "multipart/form-data" not in content_type:
        try:
            return json.loads(body.decode("utf-8") or "{}"), {}
        except Exception:
            return {}, {}
    marker = "boundary="
    if marker not in content_type:
        return {}, {}
    boundary = content_type.split(marker, 1)[1].split(";", 1)[0].strip().strip('"')
    boundary_bytes = ("--" + boundary).encode("utf-8")
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in body.split(boundary_bytes):
        part = part.strip(b"\r\n")
        if not part or part == b"--" or b"\r\n\r\n" not in part:
            continue
        header_blob, data = part.split(b"\r\n\r\n", 1)
        data = data.rstrip(b"\r\n")
        headers = header_blob.decode("utf-8", errors="ignore")
        disposition = next((line for line in headers.splitlines() if line.lower().startswith("content-disposition:")), "")
        attrs = parse_disposition_attrs(disposition)
        name = attrs.get("name")
        if not name:
            continue
        filename = attrs.get("filename")
        if filename:
            files[name] = (Path(filename).name, data)
        else:
            fields[name] = data.decode("utf-8", errors="ignore")
    return fields, files


def parse_disposition_attrs(value: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for part in value.split(";"):
        if "=" not in part:
            continue
        key, raw = part.split("=", 1)
        attrs[key.strip().lower()] = raw.strip().strip('"')
    return attrs


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_clock(value: str) -> clock_time:
    hour, minute = value.split(":", 1)
    return clock_time(int(hour), int(minute))


def time_in_range(now: clock_time, start: clock_time, end: clock_time) -> bool:
    if start <= end:
        return start <= now < end
    return now >= start or now < end


def make_event_id(prefix: str, value: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in value)[:32] or "event"
    return f"{prefix}_{int(time.time() * 1000)}_{safe}"


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ["face", "sound", "behavior"]:
        root = Path(config["modules"][key]["root"])
        for name in ["data", "outputs"]:
            (root / name).mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["camera_store_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["evidence_dir"]).mkdir(parents=True, exist_ok=True)


def record_minute(hub: FrameHub, config: dict[str, Any], minute_id: str, profile: CameraProfile, mode: SystemMode) -> tuple[Path, Path | None]:
    camera_dir = Path(config["paths"]["camera_store_dir"])
    camera_dir.mkdir(parents=True, exist_ok=True)
    video_path = camera_dir / f"{minute_id}{config.get('capture', {}).get('video_ext', '.mp4')}"
    temp_avi_path = camera_dir / f"{minute_id}.avi"

    shared_dir = Path(config["paths"]["capture_dir"])
    shared_dir.mkdir(parents=True, exist_ok=True)
    audio_path = shared_dir / f"{minute_id}.wav"

    for old_path in [video_path, temp_avi_path]:
        if old_path.exists():
            old_path.unlink()

    recorder = MjpegAviWriter(temp_avi_path, profile.width, profile.height, profile.fps)
    hub.attach_recorder(recorder)
    arecord = None
    if mode in {SystemMode.NIGHT, SystemMode.ALARM}:
        arecord = start_arecord(audio_path, int(config["capture"]["seconds"]), config.get("audio", {}))
    print(f"[CAPTURE] recording {video_path}" + (f" and {audio_path}" if arecord else ""))
    time.sleep(int(config["capture"]["seconds"]))
    hub.detach_recorder(recorder)
    recorder.close()
    if arecord is not None:
        try:
            arecord.wait(timeout=3)
        except subprocess.TimeoutExpired:
            arecord.terminate()
    if recorder.frames == 0:
        raise RuntimeError("camera produced no frames")
    if not video_path.exists() or video_path.stat().st_size == 0:
        convert_avi_to_mp4(
            temp_avi_path,
            video_path,
            profile.fps,
            int(config.get("capture", {}).get("mp4_bitrate", 1000)),
        )
    if video_path.exists() and video_path.stat().st_size > 0 and not bool(config.get("capture", {}).get("keep_temp_avi", False)):
        try:
            temp_avi_path.unlink()
        except OSError:
            pass
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        audio_path = None
    print(f"[CAPTURE] done frames={recorder.frames} audio={'ok' if audio_path else 'missing'}")
    return video_path, audio_path


def start_arecord(path: Path, seconds: int, audio_config: dict[str, Any] | None = None) -> subprocess.Popen | None:
    if shutil.which("arecord") is None:
        print("[AUDIO] arecord not found, skip audio capture")
        return None
    audio_config = audio_config or {}
    command = [
        "arecord",
        "-c",
        str(audio_config.get("record_channels", 2)),
        "-r",
        str(audio_config.get("record_rate", 44100)),
        "-f",
        str(audio_config.get("record_format", "cd")),
        "-d",
        str(seconds),
        str(path),
    ]
    try:
        print(f"[AUDIO] record {' '.join(command)}")
        return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except Exception as exc:
        print(f"[AUDIO] failed to start arecord: {exc}")
        return None


def terminate_process_tree(process: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=3)
    except Exception:
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            pass


def run_command(
    name: str,
    command: list[str],
    cwd: Path,
    timeout: int,
    store: JsonlStore,
    control: InferenceControl,
    generation: int,
) -> bool:
    if control.should_cancel(generation):
        store.append("member_a_processes", {"timestamp": now_text(), "name": name, "status": "skipped_before_start"})
        print(f"[RUN] {name} skipped: inference generation changed")
        return False
    print(f"[RUN] {name}: {' '.join(command)}")
    started = time.time()
    process: subprocess.Popen | None = None
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )
        control.set_process(name, process)
        deadline = started + timeout
        while process.poll() is None:
            if control.should_cancel(generation):
                terminate_process_tree(process)
                stdout, stderr = process.communicate(timeout=2)
                store.append(
                    "member_a_processes",
                    {
                        "timestamp": now_text(),
                        "name": name,
                        "returncode": process.returncode,
                        "status": "cancelled",
                        "duration_sec": round(time.time() - started, 2),
                        "stdout_tail": (stdout or "")[-2000:],
                        "stderr_tail": (stderr or "")[-2000:],
                    },
                )
                print(f"[RUN] {name} cancelled")
                return False
            if time.time() > deadline:
                terminate_process_tree(process)
                stdout, stderr = process.communicate(timeout=2)
                store.append(
                    "member_a_processes",
                    {
                        "timestamp": now_text(),
                        "name": name,
                        "returncode": process.returncode,
                        "status": "timeout",
                        "duration_sec": round(time.time() - started, 2),
                        "stdout_tail": (stdout or "")[-2000:],
                        "stderr_tail": (stderr or "")[-2000:],
                    },
                )
                print(f"[RUN] {name} timeout")
                return False
            time.sleep(0.2)
        stdout, stderr = process.communicate(timeout=2)
        status = "cancelled" if control.should_cancel(generation) else "finished"
        store.append(
            "member_a_processes",
            {
                "timestamp": now_text(),
                "name": name,
                "returncode": process.returncode,
                "status": status,
                "duration_sec": round(time.time() - started, 2),
                "stdout_tail": (stdout or "")[-2000:],
                "stderr_tail": (stderr or "")[-2000:],
            },
        )
        if stdout:
            print(stdout[-1200:])
        if stderr:
            print(stderr[-1200:])
        return status == "finished" and process.returncode == 0
    except Exception as exc:
        store.append("member_a_processes", {"timestamp": now_text(), "name": name, "error": str(exc)})
        print(f"[RUN] {name} failed: {exc}")
        return False
    finally:
        if process is not None:
            control.clear_process(process)


def payload_to_events(topic: str, payload: dict[str, Any], device_id: str) -> list[AppEvent]:
    timestamp = str(payload.get("timestamp") or now_text())
    if topic == "face_attendance" or "face" in topic:
        events: list[AppEvent] = []
        for name in payload.get("attendees") or []:
            person = str(name)
            events.append(AppEvent(make_event_id("face", person), EventType.FACE_RECOGNIZED, timestamp, topic, 0.9, person, person))
        for name in payload.get("vips") or []:
            person = str(name)
            events.append(AppEvent(make_event_id("vip", person), EventType.VIP_DETECTED, timestamp, topic, 0.9, person, person))
        total = int(payload.get("total_faces") or 0)
        for index in range(max(0, total - len(events))):
            events.append(AppEvent(make_event_id("traffic_in", str(index)), EventType.PERSON_IN, timestamp, topic, 0.8, track_id=f"face_{index}_{int(time.time())}"))
        return events
    if topic == "sound_recognition" or "sound" in topic or "audio" in topic:
        class_id = int(payload.get("class") or payload.get("final_label") or 0)
        class_name = str(payload.get("class_name") or payload.get("predicted_class") or class_id)
        if class_id == 1 or "glass" in class_name.lower() or "break" in class_name.lower():
            return [AppEvent(make_event_id("glass_break", class_name), EventType.GLASS_BREAK, timestamp, topic, 0.9, audio_path=payload.get("audio_path"), extra={"raw": payload})]
        return []
    if payload.get("event_type") == "LOITERING" or "behavior" in topic or "behaviour" in topic:
        return [
            AppEvent(
                str(payload.get("event_id") or make_event_id("loitering", str(payload.get("track_id", "unknown")))),
                EventType.LOITERING,
                timestamp,
                topic,
                float(payload.get("confidence", 0.9)),
                track_id=str(payload.get("track_id", "unknown")),
                video_path=payload.get("video_path"),
                audio_path=payload.get("audio_path"),
                extra=payload.get("extra") or {"duration_sec": 30},
            )
        ]
    return []


def clear_data_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def drain_task_queue(task_queue: queue.Queue[CaptureTask], store: JsonlStore, reason: str) -> list[str]:
    dropped: list[str] = []
    while True:
        try:
            task = task_queue.get_nowait()
        except queue.Empty:
            break
        dropped.append(task.minute_id)
        task_queue.task_done()
    if dropped:
        store.append("runtime_warnings", {"timestamp": now_text(), "stage": "drain_task_queue", "reason": reason, "dropped_minutes": dropped})
        print(f"[INFER] drained queued tasks={dropped} reason={reason}")
    return dropped


def stage_task_for_inference(task: CaptureTask, config: dict[str, Any]) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    if task.mode == SystemMode.BUSINESS:
        face_data = Path(config["modules"]["face"]["root"]) / "data"
        clear_data_dir(face_data)
        target = face_data / "1.mp4"
        shutil.copy2(task.video_path, target)
        outputs["face_video"] = target
        return outputs

    if task.mode in {SystemMode.NIGHT, SystemMode.ALARM}:
        behavior_data = Path(config["modules"]["behavior"]["root"]) / "data"
        clear_data_dir(behavior_data)
        behavior_video = behavior_data / "1.mp4"
        shutil.copy2(task.video_path, behavior_video)
        outputs["behavior_video"] = behavior_video

        sound_data = Path(config["modules"]["sound"]["root"]) / "data"
        clear_data_dir(sound_data)
        if task.audio_path:
            sound_audio = sound_data / "1.wav"
            shutil.copy2(task.audio_path, sound_audio)
            outputs["sound_audio"] = sound_audio
        return outputs

    return outputs


def expand_command(parts: list[str], values: dict[str, Any]) -> list[str]:
    return [str(part).format(**values) for part in parts]


def module_code_dir(config: dict[str, Any], name: str) -> Path:
    module = config["modules"][name]
    return Path(module.get("code_dir") or Path(module["root"]) / "code")


def capture_worker(
    hub: FrameHub,
    config: dict[str, Any],
    profile: CameraProfile,
    app: ApplicationController,
    task_queue: queue.Queue[CaptureTask],
    stop_event: threading.Event,
    store: JsonlStore,
) -> None:
    while not stop_event.is_set():
        mode = app.mode
        if mode in {SystemMode.BOOT, SystemMode.STANDBY}:
            stop_event.wait(2)
            continue
        minute_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            video_path, audio_path = record_minute(hub, config, minute_id, profile, mode)
            task = CaptureTask(minute_id, mode, video_path, audio_path)
            if task_queue.full():
                try:
                    dropped = task_queue.get_nowait()
                    store.append("runtime_warnings", {"timestamp": now_text(), "stage": "capture_queue", "dropped_minute": dropped.minute_id})
                except queue.Empty:
                    pass
            task_queue.put(task, timeout=1)
            store.append(
                "capture_minutes",
                {
                    "timestamp": now_text(),
                    "mode": mode.value,
                    "minute_id": minute_id,
                    "camera_video": str(video_path),
                    "audio_path": str(audio_path) if audio_path else "",
                },
            )
        except Exception as exc:
            store.append("runtime_errors", {"timestamp": now_text(), "stage": "capture", "error": str(exc)})
            print(f"[CAPTURE] failed: {exc}")
            stop_event.wait(3)


def inference_worker(
    config: dict[str, Any],
    task_queue: queue.Queue[CaptureTask],
    stop_event: threading.Event,
    store: JsonlStore,
    control: InferenceControl,
) -> None:
    timeout = int(config["member_a"].get("timeout_sec", 180))
    while not stop_event.is_set() or not task_queue.empty():
        try:
            task = task_queue.get(timeout=1)
        except queue.Empty:
            continue
        dropped: list[str] = []
        while True:
            try:
                newer = task_queue.get_nowait()
            except queue.Empty:
                break
            dropped.append(task.minute_id)
            task_queue.task_done()
            task = newer
        if dropped:
            store.append(
                "runtime_warnings",
                {"timestamp": now_text(), "stage": "inference_queue", "dropped_minutes": dropped, "selected_minute": task.minute_id},
            )
            print(f"[INFER] dropped old minutes={dropped}, selected={task.minute_id}")
        try:
            generation = control.snapshot()
            paths = stage_task_for_inference(task, config)
            store.append("inference_tasks", {"timestamp": now_text(), "mode": task.mode.value, "minute_id": task.minute_id, **{k: str(v) for k, v in paths.items()}})
            if control.should_cancel(generation):
                store.append("runtime_warnings", {"timestamp": now_text(), "stage": "inference", "minute_id": task.minute_id, "reason": "cancelled_after_stage"})
                print(f"[INFER] cancelled after stage minute={task.minute_id}")
                continue
            if task.mode == SystemMode.BUSINESS:
                face = config["modules"]["face"]
                run_command("face_attendance", expand_command(face["command"], {}), module_code_dir(config, "face"), timeout, store, control, generation)
            elif task.mode in {SystemMode.NIGHT, SystemMode.ALARM}:
                if "sound_audio" in paths:
                    sound = config["modules"]["sound"]
                    if not run_command("sound_recognition", expand_command(sound["command"], {}), module_code_dir(config, "sound"), timeout, store, control, generation):
                        continue
                behavior = config["modules"]["behavior"]
                run_command("behavior_recognition", expand_command(behavior["command"], {}), module_code_dir(config, "behavior"), timeout, store, control, generation)
        except Exception as exc:
            store.append("runtime_errors", {"timestamp": now_text(), "stage": "inference", "minute_id": task.minute_id, "error": str(exc)})
            print(f"[INFER] failed minute={task.minute_id}: {exc}")
        finally:
            task_queue.task_done()


def mode_from_schedule(config: dict[str, Any]) -> SystemMode:
    now = datetime.now().time().replace(second=0, microsecond=0)
    for item in config.get("schedule", []):
        if time_in_range(now, parse_clock(item["start"]), parse_clock(item["end"])):
            return SystemMode(item["mode"])
    return SystemMode.STANDBY


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    ensure_dirs(config)

    device_id = str(config.get("device_id", "rv1126b_device001"))
    store = JsonlStore(BASE_DIR / str(config.get("log_dir", "logs_runtime")))
    comm = CommunicationConfig.load(CONFIG_PATH)
    app = ApplicationController(device_id=device_id, store=store)
    led = LedController(str(config.get("led_name", "work")), config.get("led_patterns", {}))
    app.device = RuntimeDeviceAdapter(store, led, config.get("audio", {}))
    app.mqtt = ConfigurableMqttClient(device_id, comm.mqtt)
    app.http = ConfigurableHttpClient(comm.http)

    manual_mode: SystemMode | None = None
    stop_event = threading.Event()
    hub = FrameHub()
    task_queue: queue.Queue[CaptureTask] = queue.Queue(maxsize=1)
    inference_control = InferenceControl()

    def switch_runtime_mode(target_mode: SystemMode, reason: str) -> None:
        if target_mode == app.mode:
            return
        inference_control.cancel_current(reason, store)
        drain_task_queue(task_queue, store, reason)
        app.switch_mode(target_mode)
        print(f"[RUNTIME] mode={target_mode.value}")

    def handle_message(topic: str, payload: dict[str, Any]) -> None:
        nonlocal manual_mode
        store.append("a2b_messages", {"timestamp": now_text(), "topic": topic, "payload": payload})
        if payload.get("kind") == "mode":
            manual_mode = SystemMode(str(payload["mode"]))
            print(f"[COMMAND] manual mode={manual_mode.value}")
            switch_runtime_mode(manual_mode, f"manual_mode:{manual_mode.value}")
            return
        for event in payload_to_events(topic, payload, device_id):
            app.handle_event(event)

    subscribers: list[SocketMqttSubscriber] = []
    for index, topic in enumerate(config.get("subscribe_topics", [])):
        subscriber = SocketMqttSubscriber(comm.mqtt.host, comm.mqtt.port, str(topic), f"{device_id}_final_sub_{index}", handle_message, stop_event, comm.mqtt.keepalive)
        subscriber.start()
        subscribers.append(subscriber)

    behavior_server = BehaviourUploadServer(
        int(config["behavior_http"]["port"]),
        Path(config["paths"]["evidence_dir"]),
        Path(config["paths"]["capture_dir"]),
        lambda payload: handle_message("behavior_recognition", payload),
    )
    behavior_server.start()

    profile = choose_camera_profile(config)
    threading.Thread(target=capture_loop, args=(hub, profile, stop_event), daemon=True).start()
    live_server = ThreadingHTTPServer((str(config["live"]["host"]), int(config["live"]["port"])), make_live_handler(hub))
    threading.Thread(target=live_server.serve_forever, daemon=True).start()
    print(f"[LIVE] http://0.0.0.0:{config['live']['port']}/stream.mjpg")

    threading.Thread(target=capture_worker, args=(hub, config, profile, app, task_queue, stop_event, store), daemon=True).start()
    threading.Thread(target=inference_worker, args=(config, task_queue, stop_event, store, inference_control), daemon=True).start()

    def request_stop(signum, frame) -> None:
        print(f"[RUNTIME] signal={signum}, stopping")
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        while not stop_event.is_set():
            target_mode = manual_mode or mode_from_schedule(config)
            if target_mode != app.mode:
                switch_runtime_mode(target_mode, f"schedule_mode:{target_mode.value}")
            stop_event.wait(1)
    finally:
        stop_event.set()
        inference_control.cancel_current("runtime_stop", store)
        drain_task_queue(task_queue, store, "runtime_stop")
        live_server.shutdown()
        behavior_server.stop()
        if hasattr(app.mqtt, "close"):
            app.mqtt.close()
        led.set_mode(SystemMode.STANDBY)
        print("[RUNTIME] stopped")


if __name__ == "__main__":
    main()
