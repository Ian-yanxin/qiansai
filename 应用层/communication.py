from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MqttConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 1883
    username: str | None = None
    password: str | None = None
    keepalive: int = 60
    qos: int = 0
    retain: bool = False


@dataclass
class HttpConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:18080"
    timeout_sec: int = 5


@dataclass
class CommunicationConfig:
    mqtt: MqttConfig
    http: HttpConfig

    @classmethod
    def load(cls, path: Path) -> "CommunicationConfig":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        mqtt = data.get("mqtt", {})
        http = data.get("http", {})
        return cls(
            mqtt=MqttConfig(
                enabled=bool(mqtt.get("enabled", False)),
                host=str(mqtt.get("host", "127.0.0.1")),
                port=int(mqtt.get("port", 1883)),
                username=mqtt.get("username"),
                password=mqtt.get("password"),
                keepalive=int(mqtt.get("keepalive", 60)),
                qos=int(mqtt.get("qos", 0)),
                retain=bool(mqtt.get("retain", False)),
            ),
            http=HttpConfig(
                enabled=bool(http.get("enabled", False)),
                base_url=str(http.get("base_url", "http://127.0.0.1:18080")),
                timeout_sec=int(http.get("timeout_sec", 5)),
            ),
        )


class ConfigurableMqttClient:
    def __init__(self, device_id: str, config: MqttConfig) -> None:
        self.device_id = device_id
        self.config = config
        self._client: Any | None = None
        self._connected = False
        self._fallback_reason: str | None = None
        if config.enabled:
            self._connected = True
            self._fallback_reason = "using confirmed socket mqtt"

    def _try_connect(self) -> None:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except Exception as exc:
            self._fallback_reason = f"paho-mqtt unavailable, using socket mqtt: {exc}"
            self._connected = True
            return

        try:
            client = mqtt.Client(client_id=f"{self.device_id}_app")
            if self.config.username:
                client.username_pw_set(self.config.username, self.config.password)
            client.connect(self.config.host, self.config.port, self.config.keepalive)
            client.loop_start()
            self._client = client
            self._connected = True
        except Exception as exc:
            self._fallback_reason = f"mqtt connect failed: {exc}"
            self._client = None
            self._connected = False

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False)
        if self.config.enabled and self._connected:
            try:
                _socket_mqtt_publish(
                    host=self.config.host,
                    port=self.config.port,
                    client_id=f"{self.device_id}_socket",
                    topic=topic,
                    payload=body,
                    keepalive=self.config.keepalive,
                    username=self.config.username,
                    password=self.config.password,
                    retain=self.config.retain,
                )
                print(f"[MQTT:SENT] {self.config.host}:{self.config.port} topic={topic}")
                print(body)
                return
            except Exception as exc:
                self._fallback_reason = f"socket mqtt publish failed: {exc}"
                print(f"[MQTT:FAILED] {self.config.host}:{self.config.port} topic={topic} reason={exc}")
                print(body)
                return

        label = "MQTT:STUB"
        if self.config.enabled and self._fallback_reason:
            label = f"MQTT:FALLBACK reason={self._fallback_reason}"
        print(f"[{label}] topic={topic}")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    def close(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()


def _mqtt_utf8(value: str) -> bytes:
    data = value.encode("utf-8")
    if len(data) > 65535:
        raise ValueError("mqtt field is too long")
    return len(data).to_bytes(2, "big") + data


def _mqtt_remaining_length(length: int) -> bytes:
    encoded = bytearray()
    while True:
        digit = length % 128
        length //= 128
        if length > 0:
            digit |= 0x80
        encoded.append(digit)
        if length == 0:
            return bytes(encoded)


def _mqtt_packet(packet_type_flags: int, variable_and_payload: bytes) -> bytes:
    return bytes([packet_type_flags]) + _mqtt_remaining_length(len(variable_and_payload)) + variable_and_payload


def _socket_mqtt_publish(
    host: str,
    port: int,
    client_id: str,
    topic: str,
    payload: str,
    keepalive: int,
    username: str | None,
    password: str | None,
    retain: bool,
) -> None:
    flags = 0x02
    connect_payload = _mqtt_utf8(client_id)
    if username is not None:
        flags |= 0x80
        connect_payload += _mqtt_utf8(username)
    if password is not None:
        flags |= 0x40
        connect_payload += _mqtt_utf8(password)

    connect_variable = _mqtt_utf8("MQTT") + bytes([4, flags]) + keepalive.to_bytes(2, "big")
    connect_packet = _mqtt_packet(0x10, connect_variable + connect_payload)

    publish_flags = 0x31 if retain else 0x30
    publish_packet = _mqtt_packet(publish_flags, _mqtt_utf8(topic) + payload.encode("utf-8"))
    disconnect_packet = bytes([0xE0, 0x00])

    with socket.create_connection((host, port), timeout=3) as sock:
        sock.sendall(connect_packet)
        response = sock.recv(4)
        if len(response) < 4 or response[0] != 0x20 or response[3] != 0:
            raise ConnectionError(f"mqtt connack failed: {response!r}")
        sock.sendall(publish_packet)
        sock.sendall(disconnect_packet)


class ConfigurableHttpClient:
    def __init__(self, config: HttpConfig) -> None:
        self.config = config

    def upload_file(self, endpoint: str, file_path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        if not self.config.enabled:
            result = {
                "endpoint": endpoint,
                "file_path": file_path,
                "metadata": metadata,
                "status": "stub_success",
            }
            print(f"[HTTP:STUB] upload {endpoint}: {file_path}")
            return result

        path = Path(file_path)
        if not path.exists() or not path.is_file():
            result = {
                "endpoint": endpoint,
                "file_path": file_path,
                "metadata": metadata,
                "status": "failed",
                "error": "file_not_found",
            }
            print(f"[HTTP:FAILED] upload {endpoint}: file not found {file_path}")
            return result

        url = self.config.base_url.rstrip("/") + endpoint
        metadata = dict(metadata)
        metadata["source_path"] = file_path
        metadata["filename"] = path.name
        data = path.read_bytes()
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/octet-stream",
                "X-StoreGuard-Metadata": json.dumps(metadata, ensure_ascii=False),
                "X-StoreGuard-Filename": path.name,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                response_body = response.read().decode("utf-8")
            result = {
                "endpoint": endpoint,
                "url": url,
                "file_path": file_path,
                "metadata": metadata,
                "status": "success",
                "response": response_body,
            }
            print(f"[HTTP:REAL] upload {url}: {file_path}")
            return result
        except urllib.error.URLError as exc:
            result = {
                "endpoint": endpoint,
                "url": url,
                "file_path": file_path,
                "metadata": metadata,
                "status": "failed",
                "error": str(exc),
            }
            print(f"[HTTP:FAILED] upload {url}: {exc}")
            return result

