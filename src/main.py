import argparse
from pathlib import Path

import numpy as np

from tracker import DetectorConfig
from video_io import VIDEO_EXTENSIONS, process_video


def make_parser():
    parser = argparse.ArgumentParser(
        description="Трекинг плоского объекта по SIFT, оптическому потоку и гомографии"
    )

    parser.add_argument("input", type=Path, help="Видео или папка с видео")
    parser.add_argument("--output", type=Path, default=Path("output"),
                        help="Папка результатов (по умолчанию output)")

    region = parser.add_mutually_exclusive_group()

    region.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Прямоугольная область на первом кадре")

    region.add_argument("--corners", nargs=8, type=float,
                        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
                        help="Четыре угла по периметру объекта на первом кадре")

    region.add_argument("--select", action="store_true",
                        help="Выбрать четыре угла мышью для каждого видео")

    parser.add_argument("--show", action="store_true",
                        help="Показывать видео во время обработки")

    parser.add_argument("--label", default="Object",
                        help="Подпись рамки (латиницей)")

    parser.add_argument("--max-features", type=int, default=4000)
    parser.add_argument("--max-dimension", type=int, default=1280)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--min-matches", type=int, default=10)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.4)
    parser.add_argument("--ransac-threshold", type=float, default=4.0)
    parser.add_argument("--min-coverage", type=float, default=0.02)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--max-reference-views", type=int, default=16,
                        help="Максимум образцов разных масштабов; 1 отключает пополнение")
    parser.add_argument("--reference-scale-step", type=float, default=1.3,
                        help="Минимальное отношение масштабов соседних образцов")
    parser.add_argument("--fallback-fps", type=float, default=30.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)

    try:
        config = DetectorConfig(
            max_features=args.max_features,
            max_dimension=args.max_dimension,
            ratio_threshold=args.ratio,
            min_matches=args.min_matches,
            min_inlier_ratio=args.min_inlier_ratio,
            ransac_threshold=args.ransac_threshold,
            min_coverage=args.min_coverage,
            min_similarity=args.min_similarity,
            max_reference_views=args.max_reference_views,
            reference_scale_step=args.reference_scale_step,
        )

        if not np.isfinite(args.fallback_fps) or args.fallback_fps <= 0:
            raise ValueError("fallback-fps должен быть положительным числом")
        if not args.label or not args.label.isascii() or not args.label.isprintable():
            raise ValueError("Подпись должна быть латиницей без спецсимволов")

        corners = (
            np.array(args.corners, dtype=np.float32).reshape(4, 2)
            if args.corners else None
        )
        if args.roi:
            x, y, width, height = args.roi
            if width < 2 or height < 2:
                raise ValueError("ROI слишком мал")
            corners = np.float32([
                [x, y], [x + width - 1, y],
                [x + width - 1, y + height - 1], [x, y + height - 1],
            ])

        input_path = args.input
        if input_path.is_dir():
            videos = sorted(
                path for path in input_path.iterdir()
                if path.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not videos:
                raise ValueError("В папке нет видео")
            for video in videos:
                process_video(
                    video, args.output / video.stem, config,
                    label=args.label, corners=corners, select=args.select,
                    show=args.show, overwrite=args.overwrite,
                    fallback_fps=args.fallback_fps,
                )
        else:
            process_video(
                input_path, args.output, config,
                label=args.label, corners=corners, select=args.select,
                show=args.show, overwrite=args.overwrite,
                fallback_fps=args.fallback_fps,
            )
    except Exception as exc:
        print(f"error: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()