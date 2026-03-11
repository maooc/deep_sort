import numpy as np
import cv2
import torch
import torch.nn as nn
from ultralytics import YOLO


class ReIDExtractor:
    def __init__(self, model_name='osnet_x0_25', device=None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_name)
        self.model.eval()
        self.transform = self._get_transform()

    def _load_model(self, model_name):
        try:
            from torchreid.utils import load_pretrained_weights
            from torchreid.models import build_model
            model = build_model(name='osnet_x0_25', num_classes=1000)
            self.feature_dim = 512
        except ImportError:
            model = self._build_simple_reid()
            self.feature_dim = 256
        return model.to(self.device)

    def _build_simple_reid(self):
        return SimpleReIDNet()

    def _get_transform(self):
        from torchvision import transforms
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

    def extract(self, image, bbox):
        x1, y1, w, h = bbox
        x2, y2 = int(x1 + w), int(y1 + h)
        x1, y1 = int(x1), int(y1)
        
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return np.zeros(self.feature_dim, dtype=np.float32)
        
        crop = image[y1:y2, x1:x2]
        try:
            crop_tensor = self.transform(crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feature = self.model(crop_tensor)
                feature = feature.cpu().numpy().flatten()
                norm = np.linalg.norm(feature)
                if norm > 0:
                    feature /= norm
                return feature
        except Exception:
            return np.zeros(self.feature_dim, dtype=np.float32)

    def extract_batch(self, image, bboxes):
        features = []
        for bbox in bboxes:
            feat = self.extract(image, bbox)
            features.append(feat)
        return np.array(features)


class SimpleReIDNet(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, feature_dim)
        self.feature_dim = feature_dim

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class YOLOv8Detector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.5, 
                 iou_threshold=0.5, classes=None, device=None):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = self.model.names

    def detect(self, image):
        results = self.model(image, conf=self.conf_threshold, 
                            iou=self.iou_threshold, classes=self.classes,
                            device=self.device, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = boxes.conf[i].cpu().numpy()
                cls = int(boxes.cls[i].cpu().numpy())
                
                tlwh = np.array([xyxy[0], xyxy[1], 
                                xyxy[2] - xyxy[0], 
                                xyxy[3] - xyxy[1]])
                
                detections.append({
                    'bbox': tlwh,
                    'confidence': float(conf),
                    'class_id': cls,
                    'class_name': self.class_names[cls]
                })
        
        return detections


class YOLOv8DeepSORT:
    def __init__(self, yolo_model='yolov8n.pt', reid_model='osnet_x0_25',
                 conf_threshold=0.5, max_cosine_distance=0.3, 
                 nn_budget=100, max_age=30, n_init=3, ema_alpha=0.9,
                 separate_classes=True, classes=None, device=None):
        from .nn_matching import NearestNeighborDistanceMetric
        from .tracker import Tracker
        
        self.detector = YOLOv8Detector(
            model_path=yolo_model,
            conf_threshold=conf_threshold,
            classes=classes,
            device=device
        )
        
        self.reid_extractor = ReIDExtractor(
            model_name=reid_model,
            device=device
        )
        
        metric = NearestNeighborDistanceMetric(
            "cosine", max_cosine_distance, nn_budget
        )
        
        self.tracker = Tracker(
            metric, max_age=max_age, n_init=n_init,
            ema_alpha=ema_alpha, separate_classes=separate_classes
        )
        
        self.device = device

    def process_frame(self, image):
        detections_raw = self.detector.detect(image)
        
        from .detection import Detection
        detections = []
        
        for det in detections_raw:
            feature = self.reid_extractor.extract(image, det['bbox'])
            detection = Detection(
                tlwh=det['bbox'],
                confidence=det['confidence'],
                feature=feature,
                class_id=det['class_id'],
                class_name=det['class_name']
            )
            detections.append(detection)
        
        self.tracker.predict()
        self.tracker.update(detections)
        
        results = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            bbox = track.to_tlwh()
            results.append({
                'track_id': track.track_id,
                'bbox': bbox,
                'class_id': track.class_id,
                'class_name': track.class_name,
                'confidence': track.last_detection.confidence if track.last_detection else 0.0
            })
        
        return results

    def process_video(self, video_path, output_path=None, show=False, 
                      save_results=False, results_path=None):
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        all_results = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            results = self.process_frame(frame)
            
            for r in results:
                x, y, w, h = r['bbox']
                track_id = r['track_id']
                class_name = r['class_name']
                
                color = self._get_color(track_id)
                cv2.rectangle(frame, (int(x), int(y)), 
                            (int(x+w), int(y+h)), color, 2)
                cv2.putText(frame, f"{class_name}-{track_id}", 
                           (int(x), int(y)-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                if save_results:
                    all_results.append([
                        frame_idx, track_id, x, y, w, h, 
                        r['class_id'], r['confidence']
                    ])
            
            if writer:
                writer.write(frame)
            
            if show:
                cv2.imshow('DeepSORT', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_idx += 1
        
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        
        if save_results and results_path:
            np.savetxt(results_path, np.array(all_results), 
                      delimiter=',', fmt='%f')
        
        return all_results

    def _get_color(self, idx):
        idx = idx * 3
        color = ((37 * idx) % 255, (17 * idx) % 255, (29 * idx) % 255)
        return color
