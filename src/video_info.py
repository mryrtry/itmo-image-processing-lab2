from pathlib import Path

import cv2

VIDEO_DIR = Path(__file__).parent.parent / "data" / "input"


def analyze_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"\nОшибка открытия: {video_path.name}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = frame_count / fps if fps > 0 else 0

    print(f"\nВидео: {video_path.name}")
    print(f"Разрешение: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Количество кадров: {frame_count}")
    print(f"Продолжительность: {duration:.2f} сек.")
    print(f"Размер файла: {video_path.stat().st_size / 1024:.2f} KB")

    # Проверяем чтение первого кадра
    success, frame = cap.read()
    print(f"Первый кадр прочитан: {'Да' if success else 'Нет'}")

    if success:
        print(f"Размер первого кадра: {frame.shape}")

    cap.release()


def main():
    videos = sorted(VIDEO_DIR.glob("*.avi"))

    if not videos:
        print("Видео не найдены!")
        return

    print("АНАЛИЗ ИСХОДНЫХ ВИДЕО")
    print("=" * 50)

    for video in videos:
        analyze_video(video)

    print("\n" + "=" * 50)
    print("Анализ завершён.")


if __name__ == "__main__":
    main()
