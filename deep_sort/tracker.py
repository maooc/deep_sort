import numpy as np
from . import kalman_filter
from . import linear_assignment
from . import iou_matching
from .track import Track


class Tracker:
    def __init__(self, metric, max_iou_distance=0.7, max_age=30, n_init=3,
                 ema_alpha=0.9, separate_classes=True):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.ema_alpha = ema_alpha
        self.separate_classes = separate_classes

        self.kf = kalman_filter.KalmanFilter()
        self.tracks = []
        self._next_id = 1

    def predict(self):
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections):
        matches, unmatched_tracks, unmatched_detections = \
            self._match(detections)

        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(
                self.kf, detections[detection_idx])
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            self._initiate_track(detections[detection_idx])
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            feat = track.get_feature()
            if feat is not None:
                features.append(feat)
                targets.append(track.track_id)
            track.features = []
        
        if len(features) > 0:
            self.metric.partial_fit(
                np.asarray(features), np.asarray(targets), active_targets)

    def _match(self, detections):
        def gated_metric(tracks, dets, track_indices, detection_indices):
            features = []
            valid_detection_indices = []
            for i in detection_indices:
                if dets[i].feature is not None:
                    features.append(dets[i].feature)
                    valid_detection_indices.append(i)
            
            if len(features) == 0:
                return np.full((len(track_indices), len(detection_indices)), 
                              self.metric.matching_threshold + 1)
            
            features = np.array(features)
            targets = np.array([tracks[i].track_id for i in track_indices])
            
            cost_matrix = self.metric.distance(features, targets)
            
            full_cost_matrix = np.full((len(track_indices), len(detection_indices)), 
                                       self.metric.matching_threshold + 1)
            for row_idx, row in enumerate(cost_matrix):
                for col_idx, val in enumerate(row):
                    full_cost_matrix[row_idx, valid_detection_indices[col_idx]] = val
            
            cost_matrix = linear_assignment.gate_cost_matrix(
                self.kf, full_cost_matrix, tracks, dets, track_indices,
                detection_indices)

            return cost_matrix

        if self.separate_classes:
            return self._match_by_class(detections, gated_metric)
        else:
            return self._match_all(detections, gated_metric)

    def _match_by_class(self, detections, gated_metric):
        all_matches = []
        all_unmatched_tracks = set(range(len(self.tracks)))
        all_unmatched_detections = set(range(len(detections)))
        
        unique_classes = set(d.class_id for d in detections)
        unique_classes.update(t.class_id for t in self.tracks)
        
        for class_id in unique_classes:
            class_track_indices = [i for i, t in enumerate(self.tracks) 
                                  if t.class_id == class_id]
            class_detection_indices = [i for i, d in enumerate(detections) 
                                      if d.class_id == class_id]
            
            if len(class_track_indices) == 0 or len(class_detection_indices) == 0:
                continue
            
            confirmed_tracks = [i for i in class_track_indices 
                               if self.tracks[i].is_confirmed()]
            unconfirmed_tracks = [i for i in class_track_indices 
                                 if not self.tracks[i].is_confirmed()]

            matches_a, unmatched_tracks_a, unmatched_detections = \
                linear_assignment.matching_cascade(
                    gated_metric, self.metric.matching_threshold, self.max_age,
                    self.tracks, detections, confirmed_tracks, 
                    class_detection_indices)

            iou_track_candidates = unconfirmed_tracks + [
                k for k in unmatched_tracks_a 
                if self.tracks[k].time_since_update == 1]
            unmatched_tracks_a = [
                k for k in unmatched_tracks_a 
                if self.tracks[k].time_since_update != 1]
            
            matches_b, unmatched_tracks_b, unmatched_detections = \
                linear_assignment.min_cost_matching(
                    iou_matching.iou_cost, self.max_iou_distance, self.tracks,
                    detections, iou_track_candidates, unmatched_detections)

            class_matches = matches_a + matches_b
            class_unmatched = list(set(unmatched_tracks_a + unmatched_tracks_b))
            
            all_matches.extend(class_matches)
            all_unmatched_tracks -= set(m[0] for m in class_matches)
            all_unmatched_detections -= set(m[1] for m in class_matches)
        
        return all_matches, list(all_unmatched_tracks), list(all_unmatched_detections)

    def _match_all(self, detections, gated_metric):
        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        matches_a, unmatched_tracks_a, unmatched_detections = \
            linear_assignment.matching_cascade(
                gated_metric, self.metric.matching_threshold, self.max_age,
                self.tracks, detections, confirmed_tracks)

        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a 
            if self.tracks[k].time_since_update == 1]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a 
            if self.tracks[k].time_since_update != 1]
        matches_b, unmatched_tracks_b, unmatched_detections = \
            linear_assignment.min_cost_matching(
                iou_matching.iou_cost, self.max_iou_distance, self.tracks,
                detections, iou_track_candidates, unmatched_detections)

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def _initiate_track(self, detection):
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(Track(
            mean, covariance, self._next_id, self.n_init, self.max_age,
            detection.feature, detection.class_id, detection.class_name,
            self.ema_alpha))
        self._next_id += 1
