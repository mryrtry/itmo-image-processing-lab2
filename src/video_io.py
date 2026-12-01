import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tracker import PlanarObjectTracker, validate_corners

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def select_corners(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, 1200 / width, 800 / height)
    preview = cv2.resize(frame, (round(width * scale), round(height * scale)))

    points = []
    window = "Select 4 corners in order | Enter: accept | R: reset | Esc: cancel"

    def on_mouse(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    try:
        while True:
            image = preview.copy()
            for index, point in enumerate(points):
                cv2.circle(image, point, 5, (0, 255, 0), -1)
                cv2.putText(image, str(index + 1), (point[0] + 8, point[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if len(points) > 1:
                cv2.polylines(image, [np.int32(points)], len(points) == 4, (0, 255, 0), 2)

            cv2.imshow(window, image)
            key = cv2.waitKey(20) & 0xFF

            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Выбор объекта отменён")
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                factors = np.float32([
                    width / preview.shape[1],
                    height / preview.shape[0],
                ])
                return validate_corners(np.float32(points) * factors, frame.shape)
    finally:
        cv2.destroyWindow(window)


def draw_detection(frame, detection, label, frame_index):
    image = frame.copy()
    color = (60, 220, 80) if detection.found else (70, 80, 240)
    status = "FOUND" if detection.found else "LOST"
    text = f"{status} | frame {frame_index} | {detection.method} | inliers {detection.inliers}/{detection.matches}"

    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (24, 24, 24), -1)
    cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1, cv2.LINE_AA)

    if detection.found:
        corners = np.rint(detection.corners).astype(np.int32)
        cv2.polylines(image, [corners], True, color, 3, cv2.LINE_AA)
        x, y = corners[0]
        x = int(np.clip(x, 0, max(0, image.shape[1] - 100)))
        y = int(max(0, min(image.shape[0] - 8, max(54, y - 12))))
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)
    return image


def process_video(input_path, output_dir, config,
                  label="Object", corners=None, select=False, show=False,
                  overwrite=False, fallback_fps=30.0):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "video": output_dir / f"{input_path.stem}_tracked.mp4",
        "csv": output_dir / f"{input_path.stem}_tracking.csv",
        "summary": output_dir / f"{input_path.stem}_summary.json",
    }

    for path in paths.values():
        if path.resolve() == input_path:
            raise ValueError("Выходной файл совпадает с исходным видео")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Файл уже существует: {path}. Используйте --overwrite")

    capture = cv2.VideoCapture(str(input_path))
    writer = None

    try:
        if not capture.isOpened():
            raise ValueError(f"Не удалось открыть видео: {input_path}")

        ok, first_frame = capture.read()
        if not ok:
            raise ValueError(f"В видео нет доступных кадров: {input_path}")

        height, width = first_frame.shape[:2]
        if select:
            corners = select_corners(first_frame)

        started = perf_counter()
        tracker = PlanarObjectTracker(first_frame, corners, config)

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps_source = "metadata"
        if not np.isfinite(fps) or fps <= 0:
            fps = fallback_fps
            fps_source = "fallback"

        output_size = (width + width % 2, height + height % 2)
        writer = cv2.VideoWriter(
            str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size
        )
        if not writer.isOpened():
            raise ValueError("Не удалось создать MP4: кодек mp4v недоступен")

        metrics = [
            "found", "reason", "method", "keypoints", "matches", "inliers",
            "inlier_ratio", "coverage", "similarity", "reference_views",
            "model_keypoints", "reprojection_error", "elapsed_ms",
        ]
        corner_fields = [f"{axis}{i}" for i in range(1, 5) for axis in ("x", "y")]
        fieldnames = ["frame", "timestamp_s", *metrics, *corner_fields]

        frame_index = 0
        found_frames = 0
        detection_times = []
        errors = []
        methods = {}
        stopped_early = False
        frame = first_frame

        with paths["csv"].open("w", newline="", encoding="utf-8") as stream:
            log = csv.DictWriter(stream, fieldnames=fieldnames)
            log.writeheader()

            while True:
                result = tracker.initial_detection() if frame_index == 0 else tracker.detect(frame)

                found_frames += int(result.found)
                if frame_index:
                    detection_times.append(result.elapsed_ms)
                if result.found and result.reprojection_error is not None and frame_index:
                    errors.append(result.reprojection_error)
                methods[result.method] = methods.get(result.method, 0) + int(result.found)

                row = {name: getattr(result, name) for name in metrics}
                row["found"] = int(result.found)
                row.update(frame=frame_index, timestamp_s=frame_index / fps)
                if result.found:
                    row.update(zip(corner_fields, result.corners.ravel().tolist()))
                log.writerow(row)

                image = draw_detection(frame, result, label, frame_index)
                if output_size != (width, height):
                    image = cv2.copyMakeBorder(
                        image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT
                    )
                writer.write(image)

                frame_index += 1
                if show:
                    cv2.imshow("Object tracking | Q / Esc: stop", image)
                    if cv2.waitKey(max(1, round(1000 / fps))) & 0xFF in (27, ord("q")):
                        stopped_early = True
                        break

                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise ValueError("Размер кадра изменился внутри видео")

        writer.release()
        writer = None
        elapsed = perf_counter() - started

        summary = {
            "input": str(input_path),
            "outputs": {key: str(path) for key, path in paths.items()},
            "width": width,
            "height": height,
            "output_width": output_size[0],
            "output_height": output_size[1],
            "source_fps": fps,
            "fps_source": fps_source,
            "frames": frame_index,
            "found_frames": found_frames,
            "lost_frames": frame_index - found_frames,
            "detection_rate": found_frames / frame_index,
            "reference_frame_included": True,
            "reference_keypoints": len(tracker.reference_points),
            "reference_corners": tracker.initial_corners.tolist(),
            "reference_views": [
                {"frame": view.frame_index, "scale": view.scale, "keypoints": len(view.points)}
                for view in tracker.reference_views
            ],
            "model_keypoints": len(tracker.model_points),
            "found_by_method": methods,
            "mean_detection_ms": float(np.mean(detection_times)) if detection_times else None,
            "p95_detection_ms": float(np.percentile(detection_times, 95)) if detection_times else None,
            "mean_reprojection_error_px": float(np.mean(errors)) if errors else None,
            "total_seconds": elapsed,
            "processing_fps": frame_index / elapsed,
            "stopped_early": stopped_early,
            "config": vars(config),
        }
        paths["summary"].write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()