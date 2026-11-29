
import cv2
from pathlib import Path

from detector import ORBDetector


ROOT_DIR = Path(__file__).parent.parent
VIDEO_DIR = ROOT_DIR / "data" / "input"
OUTPUT_DIR = ROOT_DIR / "results" / "orb_detection"


def process_video(video_path, detector):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Ошибка открытия: {video_path.name}")
        return

    success, frame = cap.read()
    cap.release()

    if not success:
        print(f"Не удалось прочитать кадр: {video_path.name}")
        return

    keypoints, descriptors = detector.detect(frame)

    result = detector.draw_keypoints(frame, keypoints)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{video_path.stem}_orb.png"

    cv2.imwrite(str(output_path), result)

    descriptor_count = (
        len(descriptors) if descriptors is not None else 0
    )

    print(f"\nВидео: {video_path.name}")
    print(f"Количество ключевых точек: {len(keypoints)}")
    print(f"Количество дескрипторов: {descriptor_count}")
    print(f"Результат: {output_path}")


def main():
    detector = ORBDetector(nfeatures=1000)

    videos = sorted(VIDEO_DIR.glob("*.avi"))

    for video in videos:
        process_video(video, detector)

    print("\nОбнаружение ключевых точек завершено.")


if __name__ == "__main__":
    main()
