from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    max_features: int = 4000
    max_dimension: int = 1280
    ratio_threshold: float = 0.75
    min_matches: int = 10
    min_inlier_ratio: float = 0.4
    ransac_threshold: float = 4.0
    min_coverage: float = 0.02
    min_similarity: float = 0.35
    max_reference_views: int = 16
    reference_scale_step: float = 1.3

    def __post_init__(self):
        if not all(np.isfinite(value) for value in vars(self).values()):
            raise ValueError("Параметры должны быть конечными числами")
        if self.max_features < 4 or self.max_dimension < 32:
            raise ValueError("max_features >= 4, max_dimension >= 32")
        if not 0 < self.ratio_threshold < 1:
            raise ValueError("ratio_threshold должен быть между 0 и 1")
        if self.min_matches < 4 or self.ransac_threshold <= 0:
            raise ValueError("min_matches >= 4, ransac_threshold > 0")
        if not 0 < self.min_inlier_ratio <= 1 or not 0 <= self.min_coverage <= 1:
            raise ValueError("Некорректные пороги inlier_ratio или coverage")
        if not 0 <= self.min_similarity <= 1:
            raise ValueError("min_similarity между 0 и 1")
        if self.max_reference_views < 1 or self.reference_scale_step <= 1:
            raise ValueError("max_reference_views >= 1, reference_scale_step > 1")


@dataclass
class ReferenceView:
    points: np.ndarray
    descriptors: np.ndarray
    scale: float
    frame_index: int


@dataclass
class Detection:
    corners: np.ndarray | None = None
    keypoints: int = 0
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage: float = 0.0
    reprojection_error: float | None = None
    elapsed_ms: float = 0.0
    reason: str = "no_descriptors"
    method: str = "sift"
    similarity: float | None = None
    reference_views: int = 1
    model_keypoints: int = 0
    homography: np.ndarray | None = field(default=None, repr=False)
    source_points: np.ndarray | None = field(default=None, repr=False)
    frame_points: np.ndarray | None = field(default=None, repr=False)

    @property
    def found(self):
        return self.corners is not None


def validate_corners(corners, frame_shape):
    points = np.asarray(corners, dtype=np.float32)
    height, width = frame_shape[:2]
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Границы должны быть 4 конечными парами x,y")
    if (points < 0).any() or (points[:, 0] > width - 1).any() or (points[:, 1] > height - 1).any():
        raise ValueError("Границы выходят за пределы кадра")
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 64:
        raise ValueError("Нужен выпуклый четырёхугольник площадью >= 64 px")
    return points


class PlanarObjectTracker:
    def __init__(self, first_frame, corners=None, config=None):
        self.config = config or DetectorConfig()
        self.sift = cv2.SIFT_create(nfeatures=self.config.max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        height, width = first_frame.shape[:2]
        if corners is None:
            corners = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        self.initial_corners = validate_corners(corners, first_frame.shape)

        x, y, w, h = cv2.boundingRect(self.initial_corners)
        self.offset = np.array([x, y], dtype=np.float32)
        self.reference_corners = self.initial_corners - self.offset

        template = first_frame[y:y + h, x:x + w]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(self.reference_corners).astype(np.int32), 255)
        self.reference_points, self.reference_descriptors = self._features(template, mask)
        if self.reference_descriptors is None or len(self.reference_points) < self.config.min_matches:
            raise ValueError("Мало ключевых точек на первом кадре — выбери более текстурный объект")

        self.reference_views = [
            ReferenceView(self.reference_points, self.reference_descriptors, 1.0, 0)
        ]
        self.model_points = self.reference_points
        self.model_descriptors = self.reference_descriptors
        self.frame_index = 0
        self.reference_area = cv2.contourArea(self.reference_corners)

        scale = min(1.0, 160 / max(w, h))
        self.appearance_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        self.appearance_scale = np.diag([
            self.appearance_size[0] / w,
            self.appearance_size[1] / h,
            1.0,
        ])
        self.appearance_reference = cv2.resize(
            cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
            self.appearance_size,
            interpolation=cv2.INTER_AREA,
        )
        self.appearance_mask = cv2.resize(
            mask, self.appearance_size, interpolation=cv2.INTER_NEAREST
        )

        self.previous_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self.active_source = self.reference_points.copy()
        self.active_points = self.reference_points + self.offset

    def _features(self, frame, mask=None):
        height, width = frame.shape[:2]
        scale = min(1.0, self.config.max_dimension / max(height, width))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask)
        points = np.array([point.pt for point in keypoints], dtype=np.float32).reshape(-1, 2)
        if len(points):
            points *= np.array(
                [width / gray.shape[1], height / gray.shape[0]], dtype=np.float32
            )
        return points, descriptors

    def initial_detection(self):
        count = len(self.reference_points)
        return Detection(
            self.initial_corners.copy(),
            count, count, count, 1.0, 1.0, 0.0,
            reason="reference", method="reference",
            similarity=1.0, model_keypoints=count,
        )

    def detect(self, frame):
        start = perf_counter()
        self.frame_index += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        result = self._detect(frame)
        if result.found and not self._verify_appearance(gray, result):
            result.corners = None
            result.reason = "appearance_mismatch"

        if not result.found:
            flow = self._track_flow(gray)
            if flow is not None and flow.found:
                if self._verify_appearance(gray, flow):
                    result = flow
                else:
                    result.reason = "appearance_mismatch"

        if result.found:
            self._update_points(gray, result)
            self._update_reference_views(result, frame.shape)
        else:
            self.active_source = np.empty((0, 2), dtype=np.float32)
            self.active_points = np.empty((0, 2), dtype=np.float32)

        self.previous_gray = gray
        result.reference_views = len(self.reference_views)
        result.model_keypoints = len(self.model_points)
        result.elapsed_ms = (perf_counter() - start) * 1000
        return result

    def _update_reference_views(self, result, frame_shape):
        if self.config.max_reference_views == 1 or result.method != "sift":
            return
        if (
            result.similarity < max(0.55, self.config.min_similarity)
            or result.inlier_ratio < 0.6
            or result.inliers < max(12, self.config.min_matches)
        ):
            return

        height, width = frame_shape[:2]
        if (
            (result.corners < 1).any()
            or (result.corners[:, 0] >= width - 1).any()
            or (result.corners[:, 1] >= height - 1).any()
        ):
            return

        scale = np.sqrt(cv2.contourArea(result.corners) / self.reference_area)
        distance = min(
            abs(np.log(scale / view.scale)) for view in self.reference_views
        )
        if distance < np.log(self.config.reference_scale_step):
            return

        points, descriptors = self.current_features
        if descriptors is None:
            return

        selected = np.array([
            cv2.pointPolygonTest(result.corners, tuple(map(float, point)), True) > 3
            for point in points
        ])
        indices = np.flatnonzero(selected)
        if len(indices) < self.config.min_matches:
            return
        if len(indices) > 500:
            indices = indices[np.linspace(0, len(indices) - 1, 500, dtype=int)]

        source = cv2.perspectiveTransform(
            points[indices, None], np.linalg.inv(result.homography)
        ).reshape(-1, 2)
        valid = np.array([
            cv2.pointPolygonTest(self.reference_corners, tuple(map(float, point)), False) >= 0
            for point in source
        ])
        if valid.sum() < self.config.min_matches:
            return

        view = ReferenceView(
            source[valid], descriptors[indices][valid].copy(),
            float(scale), self.frame_index,
        )
        if len(self.reference_views) >= self.config.max_reference_views:
            self.reference_views.pop(1)
        self.reference_views.append(view)
        self.model_points = np.vstack([view.points for view in self.reference_views])
        self.model_descriptors = np.vstack([view.descriptors for view in self.reference_views])

    def _track_flow(self, gray):
        if len(self.active_points) < self.config.min_matches:
            return None
        if gray.shape != self.previous_gray.shape:
            return None

        parameters = dict(
            winSize=(31, 31),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        current, status, error = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, self.active_points[:, None], None, **parameters
        )
        if current is None or status is None or error is None:
            return None

        current = current.reshape(-1, 2)
        height, width = gray.shape
        valid = (
            status.ravel().astype(bool)
            & np.isfinite(current).all(axis=1)
            & (error.ravel() < 40)
        )
        valid &= (current[:, 0] >= 0) & (current[:, 0] < width)
        valid &= (current[:, 1] >= 0) & (current[:, 1] < height)
        if valid.sum() < self.config.min_matches:
            return None

        source = self.active_source[valid]
        previous = self.active_points[valid]
        current = current[valid]

        backward, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.previous_gray, current[:, None], None, **parameters
        )
        if backward is None or status is None:
            return None
        valid = status.ravel().astype(bool) & (
            np.linalg.norm(backward.reshape(-1, 2) - previous, axis=1) < 1.5
        )
        source, current = source[valid], current[valid]

        result = Detection(
            keypoints=len(current), matches=len(current),
            method="optical_flow", reason="few_matches",
        )
        if len(current) < self.config.min_matches:
            return result
        return self._estimate(source, current, gray.shape, result)

    def _verify_appearance(self, gray, result):
        transform = self.appearance_scale @ np.linalg.inv(result.homography)
        patch = cv2.warpPerspective(gray, transform, self.appearance_size)
        visible = cv2.warpPerspective(
            np.full(gray.shape, 255, dtype=np.uint8), transform, self.appearance_size
        )
        mask = (self.appearance_mask > 0) & (visible > 250)
        if mask.sum() < 64:
            return False

        reference = self.appearance_reference[mask].astype(np.float32)
        current = patch[mask].astype(np.float32)
        reference -= reference.mean()
        current -= current.mean()
        denominator = float(np.linalg.norm(reference) * np.linalg.norm(current))
        result.similarity = (
            float(np.dot(reference, current) / denominator) if denominator > 1e-6 else 0.0
        )
        return result.similarity >= self.config.min_similarity

    def _update_points(self, gray, result):
        self.active_source = result.source_points.copy()
        self.active_points = result.frame_points.copy()
        if len(self.active_points) >= 200:
            return

        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(result.corners).astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((7, 7), dtype=np.uint8))
        for point in self.active_points:
            cv2.circle(mask, tuple(np.rint(point).astype(int)), 5, 0, -1)

        extra = cv2.goodFeaturesToTrack(
            gray, maxCorners=250 - len(self.active_points),
            qualityLevel=0.01, minDistance=5, mask=mask, blockSize=5,
        )
        if extra is None:
            return

        reference = cv2.perspectiveTransform(
            extra, np.linalg.inv(result.homography)
        ).reshape(-1, 2)
        valid = np.array([
            cv2.pointPolygonTest(self.reference_corners, tuple(map(float, point)), False) >= 0
            for point in reference
        ])
        self.active_source = np.vstack((self.active_source, reference[valid]))
        self.active_points = np.vstack((self.active_points, extra.reshape(-1, 2)[valid]))

    def _detect(self, frame):
        points, descriptors = self._features(frame)
        self.current_features = points, descriptors
        result = Detection(keypoints=len(points))
        if descriptors is None or len(descriptors) < 2:
            return result

        pairs = self.matcher.knnMatch(self.model_descriptors, descriptors, k=2)
        candidates = [
            pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < self.config.ratio_threshold * pair[1].distance
        ]

        unique = {}
        for match in sorted(candidates, key=lambda item: item.distance):
            unique.setdefault(match.trainIdx, match)
        matches = list(unique.values())
        result.matches = len(matches)
        result.reason = "few_matches"
        if result.matches < self.config.min_matches:
            return result

        source = np.float32([self.model_points[match.queryIdx] for match in matches])
        target = np.float32([points[match.trainIdx] for match in matches])
        return self._estimate(source, target, frame.shape, result)

    def _estimate(self, source, target, frame_shape, result):
        homography, mask = cv2.findHomography(
            source, target, cv2.RANSAC,
            self.config.ransac_threshold, maxIters=3000, confidence=0.995,
        )
        result.reason = "homography_failed"
        if homography is None or mask is None or not np.isfinite(homography).all():
            return result

        inliers = mask.ravel().astype(bool)
        result.inliers = int(inliers.sum())
        result.inlier_ratio = result.inliers / result.matches
        result.reason = "few_inliers"
        if result.inliers < self.config.min_matches or result.inlier_ratio < self.config.min_inlier_ratio:
            return result

        result.coverage = (
            cv2.contourArea(cv2.convexHull(source[inliers])) / self.reference_area
        )
        result.reason = "small_coverage"
        if result.coverage < self.config.min_coverage:
            return result

        projected = cv2.perspectiveTransform(
            source[inliers, None], homography
        ).reshape(-1, 2)
        result.reprojection_error = float(
            np.linalg.norm(projected - target[inliers], axis=1).mean()
        )

        homogeneous = np.column_stack((self.reference_corners, np.ones(4))) @ homography.T
        denominators = homogeneous[:, 2]
        result.reason = "invalid_projection"
        if not ((denominators > 1e-8).all() or (denominators < -1e-8).all()):
            return result

        corners = (homogeneous[:, :2] / denominators[:, None]).astype(np.float32)
        height, width = frame_shape[:2]
        if not np.isfinite(corners).all() or np.abs(corners).max() > max(height, width) * 20:
            return result

        area = cv2.contourArea(corners)
        if not cv2.isContourConvex(corners) or not 64 <= area <= height * width * 4:
            return result

        screen = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        visible_area, _ = cv2.intersectConvexConvex(corners, screen)
        if visible_area < max(64, area * 0.1):
            return result

        result.corners = corners
        result.homography = homography
        result.source_points = source[inliers]
        result.frame_points = target[inliers]
        result.reason = "found"
        return result