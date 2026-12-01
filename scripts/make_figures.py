from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGDIR = RESULTS / "figures"


def save_frame_panel(video_path, out_path, title):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 4:
        cap.release()
        return False
    idxs = [int(total * f) for f in (0.05, 0.35, 0.65, 0.95)]
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append((idx, frame))
    cap.release()
    if not frames:
        return False

    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 3.2))
    if len(frames) == 1:
        axes = [axes]
    for ax, (idx, frame) in zip(axes, frames):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"кадр {idx}", fontsize=11)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


def save_tracking_plot(csv_path, out_path, title):
    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)

    ax1.fill_between(df["frame"], 0, df["found"], color="#4C72B0", alpha=0.4, step="mid")
    ax1.plot(df["frame"], df["found"], color="#4C72B0", linewidth=0.8)
    ax1.set_ylim(-0.1, 1.2)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["потерян", "найден"])
    ax1.set_ylabel("статус")
    ax1.grid(True, alpha=0.3)
    found = int(df["found"].sum())
    ax1.set_title(f"{title} — найдено {found} из {len(df)} кадров "
                  f"({found / len(df) * 100:.1f}%)")

    ax2.plot(df["frame"], df["matches"], color="#55A868", linewidth=0.7,
             alpha=0.6, label="matches")
    ax2.plot(df["frame"], df["inliers"], color="#DD8452", linewidth=1.1,
             label="inliers")
    ax2.plot(df["frame"], df["similarity"] * 30, color="#C44E52",
             linewidth=0.8, alpha=0.7, label="similarity × 30")
    ax2.set_xlabel("кадр")
    ax2.set_ylabel("количество / коэффициент")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for sub in sorted(RESULTS.iterdir()):
        if not sub.is_dir() or sub.name == "figures":
            continue
        summary = next(sub.glob("*_summary.json"), None)
        if summary is None:
            continue
        video = next(sub.glob("*_tracked.mp4"), None)
        csv = next(sub.glob("*_tracking.csv"), None)

        name = sub.name
        if video:
            out = FIGDIR / f"{name}_frames.png"
            if save_frame_panel(video, out, name):
                print(f"saved: {out}")
        if csv:
            out = FIGDIR / f"{name}_plot.png"
            save_tracking_plot(csv, out, name)
            print(f"saved: {out}")


if __name__ == "__main__":
    main()