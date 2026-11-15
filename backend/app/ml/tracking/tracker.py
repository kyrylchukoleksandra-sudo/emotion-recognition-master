"""
Multi-Object Tracking (SORT) algorithm with Appearance Re-ID for video processing.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


class FaceTracker:
    """
    Професійний алгоритм Multi-Object Tracking (SORT) із Appearance Re-ID.
    Використовує Угорський алгоритм для глобального вирішення конфліктів ID 
    та гістограми кольорів для реідентифікації облич після оклюзій (перекриттів).
    """
    def __init__(self, max_disappeared=45, max_distance=400):
        self.next_face_id = 0
        self.tracks = {}  # {id: {'center': np.array, 'hist': np.array, 'disappeared': int}}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, frame_rgb, current_faces):
        if not current_faces:
            for f_id in list(self.tracks.keys()):
                self.tracks[f_id]['disappeared'] += 1
                if self.tracks[f_id]['disappeared'] > self.max_disappeared:
                    del self.tracks[f_id]
            return []

        det_centers = []
        det_hists = []
        
        for face in current_faces:
            det_centers.append(face['center'])
            x, y, w, h = [int(v) for v in face['bbox']]
            h_img, w_img = frame_rgb.shape[:2]
            
            crop = frame_rgb[max(0, y):min(h_img, y+h+int(h*0.2)), max(0, x):min(w_img, x+w)]
            if crop.size > 0:
                hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                det_hists.append(hist.flatten())
            else:
                det_hists.append(np.zeros((256,), dtype=np.float32))

        det_centers = np.array(det_centers)

        if not self.tracks:
            assigned = []
            for i, face in enumerate(current_faces):
                self.tracks[self.next_face_id] = {
                    'center': det_centers[i],
                    'hist': det_hists[i],
                    'disappeared': 0
                }
                assigned.append((self.next_face_id, face))
                self.next_face_id += 1
            return assigned

        track_ids = list(self.tracks.keys())
        track_centers = np.array([self.tracks[tid]['center'] for tid in track_ids])
        track_hists = [self.tracks[tid]['hist'] for tid in track_ids]

        cost_matrix = np.zeros((len(track_ids), len(current_faces)))
        for i, tid in enumerate(track_ids):
            for j, det in enumerate(current_faces):
                dist = np.linalg.norm(track_centers[i] - det_centers[j])
                hist_dist = cv2.compareHist(track_hists[i], det_hists[j], cv2.HISTCMP_BHATTACHARYYA)
                cost_matrix[i, j] = dist + (hist_dist * 350)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        assigned = []
        assigned_tracks = set()
        assigned_dets = set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < self.max_distance:
                tid = track_ids[r]
                self.tracks[tid]['center'] = det_centers[c]
                self.tracks[tid]['hist'] = det_hists[c]
                self.tracks[tid]['disappeared'] = 0
                assigned.append((tid, current_faces[c]))
                assigned_tracks.add(tid)
                assigned_dets.add(c)

        for i, face in enumerate(current_faces):
            if i not in assigned_dets:
                self.tracks[self.next_face_id] = {
                    'center': det_centers[i],
                    'hist': det_hists[i],
                    'disappeared': 0
                }
                assigned.append((self.next_face_id, face))
                self.next_face_id += 1

        for i, tid in enumerate(track_ids):
            if tid not in assigned_tracks:
                self.tracks[tid]['disappeared'] += 1
                if self.tracks[tid]['disappeared'] > self.max_disappeared:
                    del self.tracks[tid]

        return assigned