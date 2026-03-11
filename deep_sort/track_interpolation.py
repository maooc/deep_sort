import numpy as np
from collections import defaultdict


class TrackInterpolator:
    def __init__(self, max_gap=30, min_track_length=3):
        self.max_gap = max_gap
        self.min_track_length = min_track_length

    def interpolate_tracks(self, tracks_data):
        tracks_by_id = defaultdict(list)
        
        for detection in tracks_data:
            frame_id, track_id, x, y, w, h = detection[:6]
            class_id = detection[6] if len(detection) > 6 else 0
            confidence = detection[7] if len(detection) > 7 else 1.0
            tracks_by_id[track_id].append({
                'frame_id': int(frame_id),
                'bbox': [x, y, w, h],
                'class_id': class_id,
                'confidence': confidence
            })
        
        for track_id in tracks_by_id:
            tracks_by_id[track_id].sort(key=lambda x: x['frame_id'])
        
        interpolated_tracks = []
        
        for track_id, track_data in tracks_by_id.items():
            if len(track_data) < self.min_track_length:
                interpolated_tracks.extend([
                    [d['frame_id'], track_id] + d['bbox'] + 
                    [d['class_id'], d['confidence']]
                    for d in track_data
                ])
                continue
            
            interpolated = self._interpolate_single_track(track_data, track_id)
            interpolated_tracks.extend(interpolated)
        
        interpolated_tracks.sort(key=lambda x: (x[0], x[1]))
        
        return interpolated_tracks

    def _interpolate_single_track(self, track_data, track_id):
        result = []
        n = len(track_data)
        
        i = 0
        while i < n:
            result.append([
                track_data[i]['frame_id'], 
                track_id
            ] + track_data[i]['bbox'] + [
                track_data[i]['class_id'],
                track_data[i]['confidence']
            ])
            
            if i < n - 1:
                gap = track_data[i+1]['frame_id'] - track_data[i]['frame_id']
                
                if 1 < gap <= self.max_gap:
                    interpolated = self._linear_interpolate(
                        track_data[i], track_data[i+1], track_id
                    )
                    result.extend(interpolated)
            
            i += 1
        
        return result

    def _linear_interpolate(self, start, end, track_id):
        interpolated = []
        
        start_frame = start['frame_id']
        end_frame = end['frame_id']
        gap = end_frame - start_frame
        
        start_bbox = np.array(start['bbox'])
        end_bbox = np.array(end['bbox'])
        
        for frame_offset in range(1, gap):
            alpha = frame_offset / gap
            interp_bbox = start_bbox * (1 - alpha) + end_bbox * alpha
            
            confidence = start['confidence'] * (1 - alpha) + end['confidence'] * alpha
            
            interpolated.append([
                start_frame + frame_offset,
                track_id,
                interp_bbox[0], interp_bbox[1], interp_bbox[2], interp_bbox[3],
                start['class_id'],
                confidence
            ])
        
        return interpolated

    def smooth_tracks(self, tracks_data, window_size=5):
        tracks_by_id = defaultdict(list)
        
        for detection in tracks_data:
            frame_id, track_id = detection[0], detection[1]
            tracks_by_id[track_id].append(detection)
        
        for track_id in tracks_by_id:
            tracks_by_id[track_id].sort(key=lambda x: x[0])
        
        smoothed_tracks = []
        
        for track_id, track_data in tracks_by_id.items():
            if len(track_data) < window_size:
                smoothed_tracks.extend(track_data)
                continue
            
            smoothed = self._smooth_single_track(track_data, window_size)
            smoothed_tracks.extend(smoothed)
        
        smoothed_tracks.sort(key=lambda x: (x[0], x[1]))
        
        return smoothed_tracks

    def _smooth_single_track(self, track_data, window_size):
        smoothed = []
        n = len(track_data)
        half_window = window_size // 2
        
        for i in range(n):
            start_idx = max(0, i - half_window)
            end_idx = min(n, i + half_window + 1)
            
            window = track_data[start_idx:end_idx]
            
            avg_bbox = np.mean([d[2:6] for d in window], axis=0)
            
            smoothed.append([
                track_data[i][0],
                track_data[i][1],
                avg_bbox[0], avg_bbox[1], avg_bbox[2], avg_bbox[3],
                track_data[i][6] if len(track_data[i]) > 6 else 0,
                track_data[i][7] if len(track_data[i]) > 7 else 1.0
            ])
        
        return smoothed

    def post_process(self, tracks_data, interpolate=True, smooth=True):
        result = tracks_data
        
        if interpolate:
            result = self.interpolate_tracks(result)
        
        if smooth:
            result = self.smooth_tracks(result)
        
        return result
