import json
from pathlib import Path


def pct(x):
    return f"{x * 100:.1f}%"


def ms(x):
    return f"{x:.2f}" if x is not None else "—"


def px(x):
    return f"{x:.3f}" if x is not None else "—"


def main():
    root = Path("results")
    rows = []
    for path in sorted(root.glob("*/*_summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        fb = d.get("found_by_method", {})
        rows.append({
            "name": path.parent.name,
            "frames": d["frames"],
            "found": d["found_frames"],
            "lost": d["lost_frames"],
            "rate": pct(d["detection_rate"]),
            "sift": fb.get("sift", 0) + fb.get("reference", 0),
            "lk": fb.get("optical_flow", 0),
            "mean_ms": ms(d.get("mean_detection_ms")),
            "p95_ms": ms(d.get("p95_detection_ms")),
            "reproj": px(d.get("mean_reprojection_error_px")),
            "views": len(d.get("reference_views", [])),
        })

    if not rows:
        print("no summaries found in results/")
        return

    headers = ["Видео", "Кадров", "Найдено", "Потеряно", "Detection rate",
               "SIFT", "LK", "Mean ms", "P95 ms", "Reproj err px", "Ref views"]
    keys = ["name", "frames", "found", "lost", "rate", "sift", "lk",
            "mean_ms", "p95_ms", "reproj", "views"]

    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()