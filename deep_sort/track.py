import numpy as np


class TrackState:
    Tentative = 1
    Confirmed = 2
    Deleted = 3


class Track:
    def __init__(self, mean, covariance, track_id, n_init, max_age,
                 feature=None, class_id=0, class_name=None, ema_alpha=0.9):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.state = TrackState.Tentative
        self.class_id = class_id
        self.class_name = class_name
        
        self._n_init = n_init
        self._max_age = max_age
        
        self.ema_alpha = ema_alpha
        self.ema_feature = None
        self.features = []
        if feature is not None:
            self.features.append(feature)
            self.ema_feature = feature.copy()

        self.history = []
        self.last_detection = None

    def to_tlwh(self):
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    def to_tlbr(self):
        ret = self.to_tlwh()
        ret[2:] = ret[:2] + ret[2:]
        return ret

    def predict(self, kf):
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf, detection):
        self.mean, self.covariance = kf.update(
            self.mean, self.covariance, detection.to_xyah())
        
        if detection.feature is not None:
            self.features.append(detection.feature)
            if self.ema_feature is None:
                self.ema_feature = detection.feature.copy()
            else:
                self.ema_feature = self.ema_alpha * self.ema_feature + \
                                   (1 - self.ema_alpha) * detection.feature
                norm = np.linalg.norm(self.ema_feature)
                if norm > 0:
                    self.ema_feature /= norm

        self.hits += 1
        self.time_since_update = 0
        self.last_detection = detection
        
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self):
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_tentative(self):
        return self.state == TrackState.Tentative

    def is_confirmed(self):
        return self.state == TrackState.Confirmed

    def is_deleted(self):
        return self.state == TrackState.Deleted
    
    def get_feature(self):
        if self.ema_feature is not None:
            return self.ema_feature
        elif len(self.features) > 0:
            return self.features[-1]
        return None
