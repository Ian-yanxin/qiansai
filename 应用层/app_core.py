from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class SystemMode(str, Enum):
    BOOT = "BOOT"
    BUSINESS = "BUSINESS"
    NIGHT = "NIGHT"
    STANDBY = "STANDBY"
    ALARM = "ALARM"


class EventType(str, Enum):
    FACE_RECOGNIZED = "FACE_RECOGNIZED"
    VIP_DETECTED = "VIP_DETECTED"
    PERSON_IN = "PERSON_IN"
    PERSON_OUT = "PERSON_OUT"
    LOITERING = "LOITERING"
    GLASS_BREAK = "GLASS_BREAK"
    MOTION_WAKEUP = "MOTION_WAKEUP"
    REMOTE_COMMAND = "REMOTE_COMMAND"


@dataclass
class AppEvent:
    event_id: str
    event_type: EventType
    timestamp: str
    source: str
    confidence: float = 1.0
    person_id: str | None = None
    person_name: str | None = None
    track_id: str | None = None
    image_path: str | None = None
    audio_path: str | None = None
    video_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BusinessPolicy:
    face_confidence_threshold: float = 0.80
    traffic_confidence_threshold: float = 0.70
    traffic_duplicate_window_sec: int = 30
    vip_greeting_cooldown_sec: int = 120


@dataclass
class SecurityPolicy:
    loitering_confidence_threshold: float = 0.75
    loitering_duration_threshold_sec: int = 1
    glass_break_confidence_threshold: float = 0.80
    alarm_cooldown_sec: int = 10
    evidence_clip_seconds: int = 20


class JsonlStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def append(self, name: str, data: dict[str, Any]) -> None:
        path = self.root / f"{name}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")


class MqttClientStub:
    def __init__(self, device_id: str) -> None:
        self.device_id = device_id

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        print(f"[MQTT] topic={topic}")
        print(json.dumps(payload, ensure_ascii=False, indent=2))


class HttpClientStub:
    def upload_file(self, endpoint: str, file_path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "endpoint": endpoint,
            "file_path": file_path,
            "metadata": metadata,
            "status": "success",
        }
        print(f"[HTTP] upload {endpoint}: {file_path}")
        return payload


class DeviceAdapterStub:
    def play_audio(self, audio_name: str) -> None:
        print(f"[DEVICE] play_audio: {audio_name}")

    def set_led_state(self, state: str) -> None:
        print(f"[DEVICE] set_led_state: {state}")

    def capture_image(self, event_id: str) -> str:
        return f"/data/media/{event_id}.jpg"

    def record_clip(self, event_id: str, seconds: int = 20) -> str:
        return f"/data/media/{event_id}_{seconds}s.mp4"


class ApplicationController:
    def __init__(
        self,
        device_id: str,
        store: JsonlStore,
        policy: BusinessPolicy | None = None,
        security_policy: SecurityPolicy | None = None,
    ) -> None:
        self.device_id = device_id
        self.mode = SystemMode.BOOT
        self.store = store
        self.policy = policy or BusinessPolicy()
        self.security_policy = security_policy or SecurityPolicy()
        self.mqtt = MqttClientStub(device_id)
        self.http = HttpClientStub()
        self.device = DeviceAdapterStub()
        self.current_customer_count = 0
        self.attendance: dict[str, dict[str, Any]] = {}
        self.last_traffic_seen: dict[tuple[str, str], datetime] = {}
        self.last_vip_greeting: dict[str, datetime] = {}
        self.last_alarm_seen: dict[str, datetime] = {}
        self.ignored_event_count = 0
        self.alarm_count = 0
        self.upload_count = 0

    def switch_mode(self, mode: SystemMode) -> None:
        old_mode = self.mode
        self.mode = mode
        self.device.set_led_state(mode.value.lower())
        self.store.append(
            "status",
            {
                "device_id": self.device_id,
                "timestamp": now_text(),
                "old_mode": old_mode.value,
                "new_mode": mode.value,
            },
        )
        self.mqtt.publish(
            f"store/{self.device_id}/status",
            {
                "device_id": self.device_id,
                "timestamp": now_text(),
                "mode": mode.value,
            },
        )

    def handle_event(self, event: AppEvent) -> None:
        self.store.append("raw_events", self._event_dict(event))

        if event.event_type == EventType.MOTION_WAKEUP and self.mode == SystemMode.STANDBY:
            self.switch_mode(SystemMode.NIGHT)
            self.store.append("wakeups", self._event_dict(event))
            return

        if self.mode == SystemMode.BUSINESS:
            self._handle_business_event(event)
            return

        if self.mode in {SystemMode.NIGHT, SystemMode.STANDBY, SystemMode.ALARM}:
            self._handle_security_event(event)
            return

        self._ignore_event(event, "mode_not_ready")

    def resolve_alarm(self, next_mode: SystemMode = SystemMode.NIGHT, reason: str = "handled") -> None:
        payload = {
            "device_id": self.device_id,
            "timestamp": now_text(),
            "from_mode": self.mode.value,
            "next_mode": next_mode.value,
            "reason": reason,
        }
        self.store.append("alarm_resolution", payload)
        self.mqtt.publish(f"store/{self.device_id}/status", payload)
        self.switch_mode(next_mode)

    def business_summary(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "mode": self.mode.value,
            "current_customer_count": self.current_customer_count,
            "attendance_count": len(self.attendance),
            "ignored_event_count": self.ignored_event_count,
            "timestamp": now_text(),
        }

    def security_summary(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "mode": self.mode.value,
            "alarm_count": self.alarm_count,
            "upload_count": self.upload_count,
            "ignored_event_count": self.ignored_event_count,
            "timestamp": now_text(),
        }

    def _handle_business_event(self, event: AppEvent) -> None:
        if event.event_type == EventType.FACE_RECOGNIZED and event.person_id:
            if event.confidence < self.policy.face_confidence_threshold:
                self._ignore_event(event, "face_confidence_too_low")
                return
            self._update_attendance(event)
        elif event.event_type == EventType.VIP_DETECTED:
            if event.confidence < self.policy.face_confidence_threshold:
                self._ignore_event(event, "vip_confidence_too_low")
                return
            self._handle_vip(event)
        elif event.event_type == EventType.PERSON_IN:
            self._handle_traffic(event, direction="in")
        elif event.event_type == EventType.PERSON_OUT:
            self._handle_traffic(event, direction="out")
        elif event.event_type in {EventType.LOITERING, EventType.GLASS_BREAK}:
            self._raise_alarm(event, level="warning")
        else:
            self._ignore_event(event, "unsupported_business_event")

    def _handle_security_event(self, event: AppEvent) -> None:
        if event.event_type == EventType.LOITERING:
            self._handle_loitering(event)
        elif event.event_type == EventType.GLASS_BREAK:
            self._handle_glass_break(event)
        else:
            self._ignore_event(event, "unsupported_security_event")

    def _handle_loitering(self, event: AppEvent) -> None:
        duration_sec = int(event.extra.get("duration_sec", 0))
        if event.confidence < self.security_policy.loitering_confidence_threshold:
            self._ignore_event(event, "loitering_confidence_too_low")
            return
        if duration_sec < self.security_policy.loitering_duration_threshold_sec:
            self._ignore_event(event, "loitering_duration_too_short")
            return
        if self._is_duplicate_alarm(event, alarm_key=f"loitering:{event.track_id or 'unknown'}"):
            self._ignore_event(event, "alarm_cooldown")
            return
        self._raise_alarm(event, level="warning")

    def _handle_glass_break(self, event: AppEvent) -> None:
        if event.confidence < self.security_policy.glass_break_confidence_threshold:
            self._ignore_event(event, "glass_break_confidence_too_low")
            return
        if self._is_duplicate_alarm(event, alarm_key="glass_break"):
            self._ignore_event(event, "alarm_cooldown")
            return
        self._raise_alarm(event, level="critical")

    def _update_attendance(self, event: AppEvent) -> None:
        date_key = event.timestamp.split(" ")[0]
        key = f"{date_key}:{event.person_id}"
        record = self.attendance.setdefault(
            key,
            {
                "device_id": self.device_id,
                "date": date_key,
                "person_id": event.person_id or "",
                "person_name": event.person_name or "",
                "first_seen": event.timestamp,
                "last_seen": event.timestamp,
                "recognition_count": 0,
            },
        )
        record["last_seen"] = event.timestamp
        record["recognition_count"] = int(record["recognition_count"]) + 1
        self.store.append("attendance", record)
        self._publish_event("attendance", event, record)

    def _handle_vip(self, event: AppEvent) -> None:
        vip_key = event.person_id or event.person_name or "unknown_vip"
        event_time = parse_time(event.timestamp)
        last_time = self.last_vip_greeting.get(vip_key)
        if last_time and seconds_between(last_time, event_time) < self.policy.vip_greeting_cooldown_sec:
            self._ignore_event(event, "vip_greeting_cooldown")
            return

        self.last_vip_greeting[vip_key] = event_time
        self.current_customer_count += 1
        self.device.play_audio("vip.wav")
        payload = {
            "device_id": self.device_id,
            "event_id": event.event_id,
            "timestamp": event.timestamp,
            "direction": "in",
            "track_id": event.track_id or f"vip_{vip_key}",
            "current_customer_count": self.current_customer_count,
            "event_type": event.event_type.value,
            "person_id": event.person_id,
            "person_name": event.person_name,
            "is_vip": True,
            "action": "vip_welcome",
            "audio_name": "vip.wav",
        }
        self.store.append("vip", payload)
        self.store.append("traffic", payload)
        self.mqtt.publish(f"store/{self.device_id}/traffic", payload)

    def _handle_traffic(self, event: AppEvent, direction: str) -> None:
        if event.confidence < self.policy.traffic_confidence_threshold:
            self._ignore_event(event, "traffic_confidence_too_low")
            return
        if self._is_duplicate_traffic(event, direction):
            self._ignore_event(event, "duplicate_traffic_event")
            return

        if direction == "in":
            self.current_customer_count += 1
        else:
            self.current_customer_count = max(0, self.current_customer_count - 1)
        self._record_traffic(event, direction=direction)

    def _is_duplicate_traffic(self, event: AppEvent, direction: str) -> bool:
        if not event.track_id:
            return False

        event_time = parse_time(event.timestamp)
        key = (event.track_id, direction)
        last_time = self.last_traffic_seen.get(key)
        self.last_traffic_seen[key] = event_time
        if not last_time:
            return False
        return seconds_between(last_time, event_time) <= self.policy.traffic_duplicate_window_sec

    def _is_duplicate_alarm(self, event: AppEvent, alarm_key: str) -> bool:
        event_time = parse_time(event.timestamp)
        last_time = self.last_alarm_seen.get(alarm_key)
        self.last_alarm_seen[alarm_key] = event_time
        if not last_time:
            return False
        return seconds_between(last_time, event_time) <= self.security_policy.alarm_cooldown_sec

    def _record_traffic(self, event: AppEvent, direction: str) -> None:
        payload = {
            "device_id": self.device_id,
            "event_id": event.event_id,
            "timestamp": event.timestamp,
            "direction": direction,
            "track_id": event.track_id,
            "current_customer_count": self.current_customer_count,
        }
        self.store.append("traffic", payload)
        self.mqtt.publish(f"store/{self.device_id}/traffic", payload)

    def _raise_alarm(self, event: AppEvent, level: str) -> None:
        if self.mode != SystemMode.ALARM:
            self.switch_mode(SystemMode.ALARM)

        image_path = event.image_path or self.device.capture_image(event.event_id)
        video_path = event.video_path or self.device.record_clip(
            event.event_id,
            seconds=self.security_policy.evidence_clip_seconds,
        )
        payload = {
            "device_id": self.device_id,
            "event_id": event.event_id,
            "event_type": event.event_type.value,
            "level": level,
            "timestamp": event.timestamp,
            "confidence": event.confidence,
            "image_path": image_path,
            "audio_path": event.audio_path,
            "video_path": video_path,
            "upload_status": "pending",
            "extra": event.extra,
        }
        self.alarm_count += 1
        self.store.append("alarm", payload)
        self.mqtt.publish(f"store/{self.device_id}/alarm", payload)
        self._upload_alarm_evidence(event, payload)
        self.device.play_audio("alarm_warning.wav")

    def _upload_alarm_evidence(self, event: AppEvent, alarm_payload: dict[str, Any]) -> None:
        upload_targets = [
            ("/api/upload/image", alarm_payload.get("image_path")),
            ("/api/upload/video", alarm_payload.get("video_path")),
            ("/api/upload/audio", alarm_payload.get("audio_path")),
        ]
        for endpoint, file_path in upload_targets:
            if not file_path:
                continue
            result = self.http.upload_file(
                endpoint,
                file_path,
                {
                    "device_id": self.device_id,
                    "event_id": event.event_id,
                    "event_type": event.event_type.value,
                    "timestamp": event.timestamp,
                },
            )
            self.upload_count += 1
            self.store.append("evidence_uploads", result)

    def _ignore_event(self, event: AppEvent, reason: str) -> None:
        self.ignored_event_count += 1
        payload = self._event_dict(event)
        payload["reason"] = reason
        self.store.append("ignored_events", payload)
        print(f"[APP] ignore event={event.event_id} reason={reason}")

    def _publish_event(self, topic_suffix: str, event: AppEvent, extra: dict[str, Any]) -> None:
        payload = self._event_dict(event)
        payload.update(extra)
        self.mqtt.publish(f"store/{self.device_id}/{topic_suffix}", payload)

    def _event_dict(self, event: AppEvent) -> dict[str, Any]:
        data = asdict(event)
        data["event_type"] = event.event_type.value
        data["device_id"] = self.device_id
        return data


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_time(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def seconds_between(start: datetime, end: datetime) -> float:
    return abs((end - start).total_seconds())
