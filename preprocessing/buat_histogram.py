import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def plot_comparison_histogram(
    roi_path: Path,
    clahe_path: Path,
    bilateral_path: Path,
    save_path: Path,
    frame_no: int = 15,
    folder_label: str = "",
):
    """Membuat grafik perbandingan histogram 3 tahap tanpa menampilkan gambar citra."""
    img_roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
    img_clahe = cv2.imread(str(clahe_path), cv2.IMREAD_GRAYSCALE)
    img_bilateral = cv2.imread(str(bilateral_path), cv2.IMREAD_GRAYSCALE)

    if img_roi is None or img_clahe is None or img_bilateral is None:
        print(f"[-] Gagal membaca salah satu file untuk: {roi_path.name}")
        return False

    stages = [
        ("1. Sebelum Diproses (ROI)", img_roi, "#4A5568"),
        ("2. Sesudah CLAHE", img_clahe, "#2B6CB0"),
        ("3. Sesudah Bilateral Filtering", img_bilateral, "#2F855A"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    subtitle = f"{folder_label} - " if folder_label else ""
    fig.suptitle(
        f"Perbandingan Histogram Intensitas Piksel pada Frame {frame_no} ({subtitle}{roi_path.name})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for col, (label, img, color) in enumerate(stages):
        ax_hist = axes[col]
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        ax_hist.fill_between(range(256), hist, color=color, alpha=0.35)
        ax_hist.plot(range(256), hist, color=color, linewidth=1.2)
        ax_hist.set_title(label, fontsize=11, fontweight="bold")
        ax_hist.set_xlim([0, 255])
        ax_hist.set_xlabel("Intensitas Piksel (0 - 255)", fontsize=10)
        ax_hist.set_ylabel("Jumlah Piksel" if col == 0 else "", fontsize=10)
        ax_hist.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=300)
    plt.close(fig)
    return True


def generate_histogram_for_frame(target_frame_no: int = 15):
    roi_dir = BASE_DIR / "dataset" / "roi_frames"
    clahe_dir = BASE_DIR / "preprocessing" / "hasil_clahe"
    bilateral_dir = BASE_DIR / "preprocessing" / "hasil_bilateral"
    output_dir = BASE_DIR / "preprocessing" / "hasil_histogram"

    if not roi_dir.exists():
        print(f"Folder ROI tidak ditemukan: {roi_dir}")
        return

    valid_ext = (".tif", ".tiff")
    all_tiff = sorted(
        f for f in roi_dir.rglob("*") if f.is_file() and f.suffix.lower() in valid_ext
    )

    if not all_tiff:
        print(f"Tidak ada file TIFF ditemukan di: {roi_dir}")
        return

    folders = {}
    for f in all_tiff:
        folders.setdefault(f.parent, []).append(f)

    target_stem = f"frame_{target_frame_no:04d}"
    total_saved = 0

    for folder_path, files in sorted(folders.items()):
        rel_folder = folder_path.relative_to(roi_dir)

        matches = [f for f in files if f.stem == target_stem]
        if matches:
            roi_file = matches[0]
        else:
            print(f"[!] {target_stem} tidak ditemukan di '{rel_folder}', dilewati.")
            continue

        rel_file = roi_file.relative_to(roi_dir)
        clahe_file = clahe_dir / rel_file
        bilateral_file = bilateral_dir / rel_file

        if not clahe_file.exists() or not bilateral_file.exists():
            print(f"[!] Pasangan file belum lengkap untuk: {rel_file}")
            continue

        out_file = (output_dir / rel_file).with_name(f"hist_{roi_file.stem}.png")

        if plot_comparison_histogram(
            roi_file,
            clahe_file,
            bilateral_file,
            out_file,
            frame_no=target_frame_no,
            folder_label=str(rel_folder),
        ):
            print(f"[OK] Tersimpan: {out_file.relative_to(BASE_DIR)}")
            total_saved += 1

    print(
        f"\nSelesai! {total_saved} grafik histogram untuk Frame {target_frame_no} berhasil disimpan di: {output_dir}"
    )


if __name__ == "__main__":
    generate_histogram_for_frame(target_frame_no=15)