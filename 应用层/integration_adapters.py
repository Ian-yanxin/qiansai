from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from app_core import AppEvent, EventType, JsonlStore


class AlgorithmEventAdapter:
    def load_records(self, path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        return records

    def to_app_event(self, record: dict[str, Any]) -> AppEvent:
        extra = record.get("extra") or {}
        return AppEvent(
            event_id=str(record["event_id"]),
            event_type=EventType(str(record["event_type"])),
            timestamp=str(record["timestamp"]),
            source=str(record.get("source", "unknown")),
            confidence=float(record.get("confidence", 1.0)),
            person_id=record.get("person_id"),
            person_name=record.get("person_name"),
            track_id=record.get("track_id"),
            image_path=record.get("image_path"),
            audio_path=record.get("audio_path"),
            video_path=record.get("video_path"),
            extra=extra,
        )


class DeviceCommandRecorder:
    def __init__(self, store: JsonlStore) -> None:
        self.store = store
        self.commands: list[dict[str, Any]] = []

    def play_audio(self, audio_name: str) -> None:
        self._record("play_audio", {"audio_name": audio_name})

    def set_led_state(self, state: str) -> None:
        self._record("set_led_state", {"state": state})

    def capture_image(self, event_id: str) -> str:
        path = f"/data/media/{event_id}.jpg"
        self._record("capture_image", {"event_id": event_id, "image_path": path})
        return path

    def record_clip(self, event_id: str, seconds: int = 20) -> str:
        path = f"/data/media/{event_id}_{seconds}s.mp4"
        self._record("record_clip", {"event_id": event_id, "seconds": seconds, "video_path": path})
        return path

    def _record(self, command: str, payload: dict[str, Any]) -> None:
        item = {"command": command, **payload}
        self.commands.append(item)
        self.store.append("device_commands", item)
        print(f"[DEVICE:RECORDER] {command} {payload}")


def count_records(records: Iterable[dict[str, Any]], kind: str) -> int:
    return sum(1 for record in records if record.get("kind") == kind)
