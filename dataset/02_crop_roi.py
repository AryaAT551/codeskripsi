import cv2
import numpy as np
from pathlib import Path


def detect_color_format(img: np.ndarray) -> str:
    """Mendeteksi apakah citra bertipe Grayscale atau RGB (BGR di OpenCV)."""
    if img.ndim == 2:
        return "Grayscale"

    if img.ndim == 3 and img.shape[2] == 1:
        return "Grayscale"

    if img.ndim == 3 and img.shape[2] >= 3:
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        # Menangkap citra grayscale yang tersimpan dalam format 3 channel (mis. JPG)
        if np.array_equal(b, g) and np.array_equal(g, r):
            return "Grayscale (3-channel)"
        return "RGB"

    return f"Tidak diketahui (shape: {img.shape})"


def process_roi_for_dataset():
    current_dir = Path(__file__).resolve().parent
    input_folder = current_dir / "frames"
    output_folder = current_dir / "roi_frames"
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Memeriksa seluruh isi folder di: {input_folder}")

    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.jfif'}
    image_paths = [
        f for f in input_folder.rglob('*')
        if f.is_file() and f.suffix.lower() in valid_extensions
    ]

    if not image_paths:
        print(f"\nTIDAK ADA GAMBAR DITEMUKAN DI FOLDER: {input_folder}")
        return
    print(f"Ditemukan {len(image_paths)} gambar. Memulai Crop ROI\n")

    CROP_RATIO = 0.20
    success_count = 0
    format_counts = {"Grayscale": 0, "RGB": 0, "Lainnya": 0}

    for img_path in image_paths:
        # IMREAD_UNCHANGED menjaga jumlah channel asli file
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)

        if img is None:
            print(f"[-] Gagal membaca file: {img_path.name}")
            continue

        img_format = detect_color_format(img)
        if img_format.startswith("Grayscale"):
            format_counts["Grayscale"] += 1
        elif img_format == "RGB":
            format_counts["RGB"] += 1
        else:
            format_counts["Lainnya"] += 1

        h, w = img.shape[:2]
        crop_w = int(w * CROP_RATIO)
        roi_center = img[0:h, crop_w : w - crop_w]

        relative_path = img_path.relative_to(input_folder)
        save_path = output_folder / relative_path
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), roi_center)
        print(
            f"menyimpan ke roi_frames: {relative_path} "
            f"[{img_format}] "
            f"({w}x{h} -> {roi_center.shape[1]}x{roi_center.shape[0]})"
        )
        success_count += 1

    print(
        f"\nSelesai! {success_count} gambar berhasil diproses "
        f"(Grayscale: {format_counts['Grayscale']}, RGB: {format_counts['RGB']}, "
        f"Lainnya: {format_counts['Lainnya']}) dan disimpan di: {output_folder}"
    )


if __name__ == "__main__":
    process_roi_for_dataset()
