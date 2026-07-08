# StoreGuard Final Deployment

## Board Paths

- Application runtime: `/home/elf/storeguard_board`
- Member A face code: `/userdata/home/face_attendance/code`
- Member A sound code: `/userdata/home/sound_recognition/code`
- Member A behavior code: `/userdata/home/behavior_recognition/code`
- Minute data/output root: `/userdata/home`
- Live monitor: `http://192.168.137.2:8081/stream.mjpg`
- MQTT broker on PC: `192.168.137.1:1883`

## Start

```bash
su -
cd /
tar -xzf /userdata/upload/storeguard_final_deploy.tar.gz -C /
cd /home/elf/storeguard_board
sh start_storeguard.sh
```

## Data Layout

```text
/userdata/home/face_attendance/data
/userdata/home/face_attendance/outputs
/userdata/home/sound_recognition/data
/userdata/home/sound_recognition/outputs
/userdata/home/behavior_recognition/data
/userdata/home/behavior_recognition/outputs
/userdata/home/captures
/userdata/home/evidence
```

## Topics

- Web/app command: `store/rv1126b_device001/a2b/#`
- Member A face result: `face_attendance`
- Member A sound result: `sound_recognition`
- Application publishes: `store/rv1126b_device001/status`, `attendance`, `traffic`, `alarm`

## Member A Commands

The final runtime runs these commands from each module's `code` directory:

```bash
python face_detection_rknn.py --video ../data --mode track --enable-mqtt --mqtt-broker 192.168.137.1 --mqtt-port 1883 --mqtt-topic face_attendance
python sound_recognition_rknn.py --input ../data --mqtt --mqtt-broker 192.168.137.1 --mqtt-port 1883 --mqtt-topic sound_recognition
python behaviour_recognition.py --video-path ../data --http-url http://127.0.0.1:18080/upload
```
