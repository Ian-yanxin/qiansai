# behaviour_recognition.py
# 功能：基于 RV1126B NPU 的徘徊检测系统
# 包含：YOLOv8 NPU 推理、DeepSORT 跟踪、徘徊判定、事件视频生成与 HTTP 上传

import argparse
import os
import shutil
import time
import requests
import cv2
import numpy as np
from collections import deque
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

# ---------- 使用 rknn-toolkit-lite（适用于 RV1126B 推理） ----------
try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("rknn-toolkit-lite not installed. Please install the correct wheel for your device.")
    raise

# ====================== 跟踪器模块 ======================

class KalmanBoxTracker:
    next_id = 1

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ])
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ])
        self.kf.R[0:,0:] *= 10
        self.kf.Q[5:,5:] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        self.kf.Q[2:,2:] *= 0.01
        self.kf.P[4:,4:] *= 1000
        self.kf.P[5:,5:] *= 1000
        self.kf.P[6:,6:] *= 1000

        x1, y1, x2, y2 = bbox
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect_ratio = width / max(height, 1e-6)

        init_state = np.array([center_x, center_y, area, aspect_ratio]).reshape(-1, 1)
        self.kf.x[:4] = init_state

        self.id = KalmanBoxTracker.next_id
        KalmanBoxTracker.next_id += 1
        self.hits = 1
        self.no_losses = 0
        self.history = deque(maxlen=30)
        self.last_bbox = bbox

    def update(self, bbox):
        self.hits += 1
        self.no_losses = 0
        x1, y1, x2, y2 = bbox
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect_ratio = width / max(height, 1e-6)

        measurement = np.array([center_x, center_y, area, aspect_ratio]).reshape(-1, 1)
        self.kf.update(measurement)
        self.last_bbox = bbox
        self.history.append(bbox)

    def predict(self):
        if self.kf.x[4] + self.kf.x[2] <= 0:
            self.kf.x[4] *= 0.0
        self.kf.predict()

    def get_state(self):
        x, y, s, r = self.kf.x[:4].flatten()
        s = max(s, 1.0)
        r = max(r, 0.1)
        width = np.sqrt(s * r)
        height = s / max(width, 1e-6)
        x1 = x - width / 2
        y1 = y - height / 2
        x2 = x + width / 2
        y2 = y + height / 2
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1
        return [x1, y1, x2, y2]

    def get_trajectory(self):
        trajectory = []
        for bbox in list(self.history):
            center_x = (bbox[0] + bbox[2]) / 2.0
            center_y = (bbox[1] + bbox[3]) / 2.0
            trajectory.append((center_x, center_y))
        return trajectory


def iou_batch(bboxes1, bboxes2):
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)))
    bboxes1 = np.array(bboxes1, copy=True)
    bboxes2 = np.array(bboxes2, copy=True)

    for i in range(len(bboxes1)):
        if bboxes1[i, 2] <= bboxes1[i, 0]:
            bboxes1[i, 2] = bboxes1[i, 0] + 1
        if bboxes1[i, 3] <= bboxes1[i, 1]:
            bboxes1[i, 3] = bboxes1[i, 1] + 1
    for i in range(len(bboxes2)):
        if bboxes2[i, 2] <= bboxes2[i, 0]:
            bboxes2[i, 2] = bboxes2[i, 0] + 1
        if bboxes2[i, 3] <= bboxes2[i, 1]:
            bboxes2[i, 3] = bboxes2[i, 1] + 1

    x11 = np.expand_dims(bboxes1[:, 0], axis=1)
    y11 = np.expand_dims(bboxes1[:, 1], axis=1)
    x12 = np.expand_dims(bboxes1[:, 2], axis=1)
    y12 = np.expand_dims(bboxes1[:, 3], axis=1)
    x21 = np.expand_dims(bboxes2[:, 0], axis=0)
    y21 = np.expand_dims(bboxes2[:, 1], axis=0)
    x22 = np.expand_dims(bboxes2[:, 2], axis=0)
    y22 = np.expand_dims(bboxes2[:, 3], axis=0)

    xi1 = np.maximum(x11, x21)
    yi1 = np.maximum(y11, y21)
    xi2 = np.minimum(x12, x22)
    yi2 = np.minimum(y12, y22)
    intersection = np.maximum(xi2 - xi1, 0) * np.maximum(yi2 - yi1, 0)

    area1 = (x12 - x11) * (y12 - y11)
    area2 = (x22 - x21) * (y22 - y21)
    union = area1 + area2 - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union != 0)
    iou = np.clip(iou, 0, 1)
    iou = np.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
    return iou


class SortTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.5):  # 提高 IoU 阈值
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.confirmed_tracks = {}

    def update(self, detections):
        self.frame_count += 1
        for tracker in self.trackers:
            tracker.predict()

        matched, unmatched_detections, unmatched_trackers = self._match(detections)

        for track_idx, det_idx in matched:
            self.trackers[track_idx].update(detections[det_idx][:4])

        for det_idx in unmatched_detections:
            new_tracker = KalmanBoxTracker(detections[det_idx][:4])
            self.trackers.append(new_tracker)

        for track_idx in unmatched_trackers:
            self.trackers[track_idx].no_losses += 1

        self.trackers = [t for t in self.trackers if t.no_losses <= self.max_age]

        output = []
        for tracker in self.trackers:
            if tracker.hits >= self.min_hits:
                bbox = tracker.get_state()
                output.append([bbox[0], bbox[1], bbox[2], bbox[3], tracker.id])
                self.confirmed_tracks[tracker.id] = tracker

        return np.array(output) if len(output) > 0 else np.empty((0, 5))

    def _match(self, detections):
        if len(self.trackers) == 0:
            return [], list(range(len(detections))), []

        track_bboxes = np.array([t.get_state() for t in self.trackers])
        det_bboxes = np.array([d[:4] for d in detections]) if len(detections) > 0 else np.empty((0, 4))

        iou_matrix = iou_batch(track_bboxes, det_bboxes)
        if np.any(np.isnan(iou_matrix)) or np.any(np.isinf(iou_matrix)):
            iou_matrix = np.nan_to_num(iou_matrix, nan=0.0, posinf=0.0, neginf=0.0)

        cost_matrix = 1 - iou_matrix
        cost_matrix = np.nan_to_num(cost_matrix, nan=1.0, posinf=1.0, neginf=1.0)

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_trackers = list(range(len(self.trackers)))
        unmatched_detections = list(range(len(detections)))

        for r, c in zip(row_indices, col_indices):
            if iou_matrix[r, c] >= self.iou_threshold:
                matched.append((r, c))
                if r in unmatched_trackers:
                    unmatched_trackers.remove(r)
                if c in unmatched_detections:
                    unmatched_detections.remove(c)

        return matched, unmatched_detections, unmatched_trackers

    def get_tracker_by_id(self, track_id):
        return self.confirmed_tracks.get(track_id, None)

    def get_all_tracks(self):
        return self.confirmed_tracks


# ====================== 徘徊检测器模块 ======================

class LoiteringDetector:
    def __init__(self, roi=None, time_threshold=10.0, entropy_threshold=0.6,
                 max_trajectory_length=200, memory_retention_time=1800.0):
        self.roi = roi
        self.time_threshold = time_threshold
        self.entropy_threshold = entropy_threshold
        self.memory_retention_time = memory_retention_time
        self.targets = {}

    def _is_in_roi(self, bbox):
        if self.roi is None:
            return True
        center_x = (bbox[0] + bbox[2]) / 2.0
        center_y = (bbox[1] + bbox[3]) / 2.0
        x1, y1, x2, y2 = self.roi
        return x1 <= center_x <= x2 and y1 <= center_y <= y2

    def _compute_entropy(self, trajectory):
        if len(trajectory) < 4:
            return 0.0
        directions = []
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            angle = np.arctan2(dy, dx)
            bin_idx = int((angle + np.pi) / (2 * np.pi) * 8) % 8
            directions.append(bin_idx)
        if len(directions) == 0:
            return 0.0
        hist = np.bincount(directions, minlength=8)
        prob = hist / np.sum(hist)
        prob = prob[prob > 0]
        entropy = -np.sum(prob * np.log2(prob)) / np.log2(8)
        return entropy

    def _compute_distance_traveled(self, trajectory):
        if len(trajectory) < 2:
            return 0.0
        total_dist = 0.0
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            total_dist += np.sqrt(dx*dx + dy*dy)
        return total_dist

    def _compute_displacement(self, trajectory):
        if len(trajectory) < 2:
            return 0.0
        start = trajectory[0]
        end = trajectory[-1]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        return np.sqrt(dx*dx + dy*dy)

    def _compute_loitering_score(self, trajectory, elapsed_time):
        if len(trajectory) < 4 or elapsed_time < 1.0:
            return 0.0
        distance = self._compute_distance_traveled(trajectory)
        displacement = self._compute_displacement(trajectory)
        detour_ratio = distance / (displacement + 1e-6)
        entropy = self._compute_entropy(trajectory)
        norm_time = min(elapsed_time / self.time_threshold, 2.0)
        score = (0.35 * min(detour_ratio / 5.0, 1.0) +
                 0.35 * entropy +
                 0.30 * norm_time)
        return min(score, 1.0)

    def update(self, track_id, bbox, current_time):
        in_roi = self._is_in_roi(bbox)

        if track_id in self.targets:
            target = self.targets[track_id]
            if current_time - target['last_update'] > self.memory_retention_time:
                del self.targets[track_id]

        if track_id not in self.targets:
            self.targets[track_id] = {
                'first_seen_time': current_time,
                'last_update': current_time,
                'trajectory': deque(maxlen=200),
                'warning_issued': False,
                'in_roi': in_roi,
                'roi_enter_time': current_time if in_roi else None,
                'total_roi_time': 0.0
            }
        else:
            self.targets[track_id]['last_update'] = current_time

        target = self.targets[track_id]

        center_x = (bbox[0] + bbox[2]) / 2.0
        center_y = (bbox[1] + bbox[3]) / 2.0
        target['trajectory'].append((center_x, center_y))

        prev_in_roi = target['in_roi']
        target['in_roi'] = in_roi

        if in_roi and not prev_in_roi:
            target['roi_enter_time'] = current_time
        elif not in_roi and prev_in_roi:
            if target['roi_enter_time'] is not None:
                target['total_roi_time'] += current_time - target['roi_enter_time']
                target['roi_enter_time'] = None

        roi_dwell_time = 0.0
        if in_roi and target['roi_enter_time'] is not None:
            roi_dwell_time = current_time - target['roi_enter_time']

        total_dwell_time = target['total_roi_time'] + roi_dwell_time

        loitering = False
        if (total_dwell_time >= self.time_threshold and
                len(target['trajectory']) >= 10):
            trajectory_list = list(target['trajectory'])
            score = self._compute_loitering_score(trajectory_list, total_dwell_time)
            if score >= self.entropy_threshold and not target['warning_issued']:
                loitering = True
                target['warning_issued'] = True
                print(f"[ALERT] Loitering detected! Track ID: {track_id}, "
                      f"Score: {score:.3f}, Dwell time: {total_dwell_time:.1f}s, "
                      f"Traj length: {len(trajectory_list)}")

        return loitering, in_roi

    def reset_target(self, track_id):
        if track_id in self.targets:
            del self.targets[track_id]

    def get_active_targets(self):
        return list(self.targets.keys())


# ====================== 主系统 ======================

class LoiteringDetectionSystem:
    def __init__(self, rknn_model_path='../model/yolov8n.rknn', roi=None,
                 time_threshold=10.0, entropy_threshold=0.6,
                 conf_threshold=0.5, device='npu', alert_hold_time=2.0,
                 memory_retention_time=1800.0,
                 input_size=(640, 640), class_num=80):
        print(f"Loading RKNN model from {rknn_model_path}...")
        if not os.path.exists(rknn_model_path):
            raise FileNotFoundError(f"RKNN model file not found: {rknn_model_path}")

        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(rknn_model_path)
        if ret != 0:
            raise RuntimeError(f"Load RKNN model failed, ret={ret}")

        ret = self.rknn.init_runtime()
        if ret != 0:
            raise RuntimeError(f"Init runtime failed, ret={ret}")
        print("RKNN model loaded and runtime initialized on NPU (rknn-toolkit-lite).")

        self.conf_threshold = conf_threshold
        self.alert_hold_time = alert_hold_time
        self.input_size = input_size
        self.class_num = class_num
        self.device = device

        # 跟踪器：提高 IoU 阈值以减少虚假轨迹
        self.tracker = SortTracker(max_age=30, min_hits=3, iou_threshold=0.5)

        self.loitering_detector = LoiteringDetector(
            roi=roi,
            time_threshold=time_threshold,
            entropy_threshold=entropy_threshold,
            memory_retention_time=memory_retention_time
        )

        self.prev_time = None
        self.alert_hold_until = {}

        self.collect_data = False
        self.track_records = {}
        self.current_frame_idx = 0

        self.http_enabled = False
        self.http_url = None
        self.http_timeout = 30

    def _preprocess(self, frame):
        orig_h, orig_w = frame.shape[:2]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.input_size)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img, (orig_w / self.input_size[0], orig_h / self.input_size[1])

    def _iou(self, box1, box2):
        """计算两个边界框的 IoU"""
        x1, y1, x2, y2 = box1
        x1_, y1_, x2_, y2_ = box2
        xi1 = max(x1, x1_)
        yi1 = max(y1, y1_)
        xi2 = min(x2, x2_)
        yi2 = min(y2, y2_)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area1 = (x2 - x1) * (y2 - y1)
        area2 = (x2_ - x1_) * (y2_ - y1_)
        union = area1 + area2 - inter
        return inter / (union + 1e-6)

    def _postprocess(self, outputs, scale):
        output = outputs[0]
        # 形状适配
        if output.ndim == 3:
            if output.shape[1] == 84:
                output = output.squeeze(0).T
            else:
                output = output.squeeze(0)
        else:
            if output.shape[0] == 84:
                output = output.T

        # 收集所有检测框
        raw_boxes = []
        for row in output:
            if len(row) < 4 + self.class_num:
                continue
            class_logits = row[4:4 + self.class_num]
            class_probs = 1.0 / (1.0 + np.exp(-class_logits))  # Sigmoid
            max_conf = np.max(class_probs)
            if max_conf < self.conf_threshold:
                continue
            cls_id = np.argmax(class_probs)
            x_c, y_c, w, h = row[:4]  # 已经是绝对像素坐标（相对于输入尺寸）
            # 缩放到原始图像尺寸
            x1 = (x_c - w / 2) * scale[0]
            y1 = (y_c - h / 2) * scale[1]
            x2 = (x_c + w / 2) * scale[0]
            y2 = (y_c + h / 2) * scale[1]
            # 裁剪到图像边界
            x1 = int(max(0, x1))
            y1 = int(max(0, y1))
            x2 = int(min(scale[0] * self.input_size[0], x2))
            y2 = int(min(scale[1] * self.input_size[1], y2))
            if x2 <= x1:
                x2 = x1 + 1
            if y2 <= y1:
                y2 = y1 + 1
            raw_boxes.append([x1, y1, x2, y2, float(max_conf), int(cls_id)])

        # 按置信度降序排序
        raw_boxes.sort(key=lambda x: x[4], reverse=True)

        # NMS（IoU 阈值 0.45）
        keep = []
        while raw_boxes:
            best = raw_boxes.pop(0)
            keep.append(best)
            raw_boxes = [box for box in raw_boxes if self._iou(best[:4], box[:4]) < 0.45]

        # 限制返回数量，避免过多目标
        boxes = keep[:20]  # 最大保留 20 个

        # 调试输出（每10帧）
        if self.current_frame_idx % 10 == 0:
            print(f"[DEBUG] Frame {self.current_frame_idx}: total boxes={len(boxes)}")
            if boxes:
                print(f"  Top box: {boxes[0][:5]}, conf={boxes[0][4]:.4f}")

        return boxes

    def process_frame(self, frame):
        current_time = time.time()

        if self.prev_time is None:
            self.prev_time = current_time
            delta_time = 1.0 / 30.0
        else:
            delta_time = current_time - self.prev_time
            if delta_time > 0.2:
                delta_time = 0.033
            self.prev_time = current_time

        img_pre, scale = self._preprocess(frame)
        outputs = self.rknn.inference(inputs=[img_pre])
        detections = self._postprocess(outputs, scale)

        tracked_objects = self.tracker.update(detections)
        current_track_ids = set()
        alert_triggered = False
        frame_objects_info = []

        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = obj
            bbox = (x1, y1, x2, y2)
            track_id = int(track_id)
            current_track_ids.add(track_id)

            loitering, in_roi = self.loitering_detector.update(track_id, bbox, current_time)

            if loitering:
                self.alert_hold_until[track_id] = current_time + self.alert_hold_time
                alert_triggered = True

            is_alert_visible = (track_id in self.alert_hold_until and
                                current_time <= self.alert_hold_until[track_id])

            frame_objects_info.append((track_id, bbox, loitering, in_roi, is_alert_visible))

            if in_roi:
                if is_alert_visible:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 0, 255), 3)
                    cv2.putText(frame, f"LOITERING ID:{track_id}",
                                (int(x1), int(y1)-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                else:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{track_id}",
                                (int(x1), int(y1)-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if self.collect_data:
            for track_id, bbox, loitering, in_roi, is_alert_visible in frame_objects_info:
                if track_id not in self.track_records:
                    self.track_records[track_id] = {
                        'start_frame': self.current_frame_idx,
                        'frames': [],
                        'event_recorded': False,
                        'event_start_frame': None
                    }
                self.track_records[track_id]['frames'].append({
                    'frame_idx': self.current_frame_idx,
                    'bbox': bbox,
                    'loitering': loitering,
                    'in_roi': in_roi
                })
                if loitering and not self.track_records[track_id]['event_recorded']:
                    self.track_records[track_id]['event_recorded'] = True
                    self.track_records[track_id]['event_start_frame'] = self.track_records[track_id]['start_frame']

        expired_ids = [tid for tid in self.alert_hold_until if tid not in current_track_ids]
        for tid in expired_ids:
            del self.alert_hold_until[tid]

        roi = self.loitering_detector.roi
        if roi is not None:
            x1, y1, x2, y2 = roi
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                          (255, 255, 0), 2)
            cv2.putText(frame, "ROI", (int(x1)+5, int(y1)+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        active_count = len([t for t in self.tracker.trackers if t.hits >= self.tracker.min_hits])
        cv2.putText(frame, f"Active Targets: {active_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame, alert_triggered

    def send_video_to_server(self, video_path, track_id=None):
        if not self.http_enabled or not self.http_url:
            return False
        if not os.path.exists(video_path):
            print(f"Video file not found: {video_path}")
            return False
        try:
            with open(video_path, 'rb') as f:
                files = {'file': (os.path.basename(video_path), f, 'video/mp4')}
                data = {'track_id': str(track_id) if track_id is not None else 'unknown'}
                response = requests.post(
                    self.http_url,
                    files=files,
                    data=data,
                    timeout=self.http_timeout
                )
            if response.status_code == 200:
                print(f"Successfully uploaded event video {video_path} to {self.http_url}")
                return True
            else:
                print(f"Upload failed with status {response.status_code}: {response.text[:100]}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"HTTP request error: {e}")
            return False

    def generate_event_clips(self, video_path, output_dir='./outputs/events', clip_duration=10.0):
        if not self.track_records:
            print("No track records found. Please run detection with collect_data=True first.")
            return
        events = []
        for tid, rec in self.track_records.items():
            if rec['event_recorded'] and rec['event_start_frame'] is not None:
                events.append({
                    'track_id': tid,
                    'start_frame': rec['event_start_frame'],
                    'frames_data': rec['frames']
                })
        if not events:
            print("No loitering events recorded.")
            return
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        os.makedirs(output_dir, exist_ok=True)
        for event in events:
            track_id = event['track_id']
            start_frame = event['start_frame']
            end_frame = min(start_frame + int(clip_duration * fps), total_frames - 1)
            if end_frame <= start_frame:
                print(f"Event for track {track_id} has no valid frames, skipped.")
                continue
            bbox_map = {item['frame_idx']: item['bbox'] for item in event['frames_data']}
            out_filename = f"event_track{track_id}_start{start_frame}.mp4"
            out_path = os.path.join(output_dir, out_filename)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
            if not out_writer.isOpened():
                print(f"Error: Cannot create video writer for {out_path}")
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for frame_idx in range(start_frame, end_frame + 1):
                ret, frame = cap.read()
                if not ret:
                    break
                bbox = bbox_map.get(frame_idx)
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 0, 255), 3)
                    cv2.putText(frame, f"LOITERING (event) ID:{track_id}",
                                (int(x1), int(y1)-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                out_writer.write(frame)
            out_writer.release()
            print(f"Generated event clip: {out_path} (frames {start_frame}-{end_frame})")
            if self.http_enabled:
                self.send_video_to_server(out_path, track_id)
        cap.release()
        print(f"All event clips generated in {output_dir}")

    def run_on_video(self, video_path, output_path=None, show=False,
                     generate_clips=True, clip_duration=10.0,
                     http_url=None, http_enabled=False):
        self.http_enabled = http_enabled
        self.http_url = http_url
        self.collect_data = True
        self.current_frame_idx = 0
        self.track_records.clear()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if output_path:
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        frame_count = 0
        total_alerts = 0
        print(f"Processing video (NPU with RKNNLite): {video_path}")
        print(f"FPS: {fps}, Resolution: {width}x{height}, Total frames: {total_frames}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            self.current_frame_idx = frame_count
            annotated_frame, alert = self.process_frame(frame)
            if alert:
                total_alerts += 1
            if out:
                out.write(annotated_frame)
            if show:
                cv2.imshow('Loitering Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames, alerts so far: {total_alerts}")
        cap.release()
        if out:
            out.release()
        if show:
            cv2.destroyAllWindows()
        print(f"Phase 1 completed. Total frames: {frame_count}, Total alerts: {total_alerts}")
        if generate_clips and self.track_records:
            print("Phase 2: Generating event clips and uploading...")
            if output_path:
                base_dir = os.path.dirname(output_path)
                events_output_dir = os.path.join(base_dir, 'events')
            else:
                events_output_dir = '../outputs/events'
            self.generate_event_clips(video_path, events_output_dir, clip_duration)
        elif generate_clips:
            print("No events recorded, skipping event clip generation.")
        self.collect_data = False

    def run_on_camera(self, camera_id=0):
        cap = cv2.VideoCapture(camera_id)
        print("Starting real-time detection (NPU with RKNNLite). Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated_frame, alert = self.process_frame(frame)
            cv2.imshow('Real-time Loitering Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    def __del__(self):
        if hasattr(self, 'rknn'):
            self.rknn.release()


# ====================== 命令行入口 ======================

def main():
    parser = argparse.ArgumentParser(description='徘徊检测系统 (RV1126B NPU with rknn-toolkit-lite)')
    parser.add_argument('--output-action', type=str, choices=['clear', 'keep'], default='clear',
                        help='outputs文件夹处理方式')
    parser.add_argument('--video-path', type=str, default='../data/1.mp4',
                        help='输入视频路径')
    parser.add_argument('--output-path', type=str, default='../outputs/result.mp4',
                        help='输出视频路径')
    parser.add_argument('--roi', type=int, nargs=4, default=[0, 0, 900, 600],
                        help='ROI区域坐标')
    parser.add_argument('--time-threshold', type=float, default=3.0,
                        help='逗留时间阈值（秒）')
    parser.add_argument('--entropy-threshold', type=float, default=0.55,
                        help='轨迹熵阈值')
    parser.add_argument('--conf-threshold', type=float, default=0.3,
                        help='检测置信度阈值')
    parser.add_argument('--device', type=str, default='npu', choices=['npu', 'cpu'],
                        help='运行设备（此处固定为 npu）')
    parser.add_argument('--alert-hold-time', type=float, default=3.0,
                        help='告警保持时间（秒）')
    parser.add_argument('--memory-retention-time', type=float, default=1800.0,
                        help='逗留时间保留时长（秒）')
    parser.add_argument('--no-clips', action='store_true',
                        help='不生成徘徊事件视频片段')
    parser.add_argument('--clip-duration', type=float, default=10.0,
                        help='事件视频片段时长（秒）')
    parser.add_argument('--http-url', type=str, default=None,
                        help='HTTP 服务器上传地址')
    parser.add_argument('--http-timeout', type=int, default=30,
                        help='HTTP 请求超时时间（秒）')
    parser.add_argument('--rknn-model', type=str, default='../model/yolov8n.rknn',
                        help='RKNN 模型文件路径')
    parser.add_argument('--class-num', type=int, default=80,
                        help='模型类别数（COCO为80，若为行人专用则设为1）')
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_path)
    if args.output_action == 'clear' and output_dir:
        if os.path.exists(output_dir):
            print(f"Clearing output directory: {output_dir}")
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        print(f"Recreated output directory: {output_dir}")
    else:
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"Created output directory: {output_dir}")

    system = LoiteringDetectionSystem(
        rknn_model_path=args.rknn_model,
        roi=args.roi,
        time_threshold=args.time_threshold,
        entropy_threshold=args.entropy_threshold,
        conf_threshold=args.conf_threshold,
        device=args.device,
        alert_hold_time=args.alert_hold_time,
        memory_retention_time=args.memory_retention_time,
        class_num=args.class_num
    )

    system.run_on_video(
        video_path=args.video_path,
        output_path=args.output_path,
        show=False,   # 不显示窗口（适合无显示器环境）
        generate_clips=not args.no_clips,
        clip_duration=args.clip_duration,
        http_url=args.http_url,
        http_enabled=(args.http_url is not None)
    )

if __name__ == "__main__":
    main()
