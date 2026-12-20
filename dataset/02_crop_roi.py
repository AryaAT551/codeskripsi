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
        # Menangkap citra grayscale yang tersimpan dalam format 3 channel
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

    # Hanya mengambil file TIFF
    valid_extensions = {'.tif', '.tiff'}
    image_paths = [
        f for f in input_folder.rglob('*')
        if f.is_file() and f.suffix.lower() in valid_extensions
    ]

    if not image_paths:
        print(f"\nTIDAK ADA GAMBAR TIFF DITEMUKAN DI FOLDER: {input_folder}")
        return
    print(f"Ditemukan {len(image_paths)} gambar TIFF. Memulai Crop ROI\n")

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

        # Crop ROI (tetap sama persis seperti kode awal)
        h, w = img.shape[:2]
        crop_w = int(w * CROP_RATIO)
        roi_center = img[0:h, crop_w : w - crop_w]

        # Pastikan hasil akhir berformat Grayscale (1 channel)
        if roi_center.ndim == 3 and roi_center.shape[2] >= 3:
            roi_center = cv2.cvtColor(roi_center, cv2.COLOR_BGR2GRAY)
        elif roi_center.ndim == 3 and roi_center.shape[2] == 1:
            roi_center = roi_center.squeeze(axis=2)

        # [TAMBAHAN] Normalisasi ke 8-bit (0-255) agar TIFF tidak hitam jika inputnya bukan uint8
        if roi_center.dtype != np.uint8:
            roi_center = cv2.normalize(
                roi_center, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

        out_format = detect_color_format(roi_center)

        # Pastikan output disimpan sebagai .tiff
        relative_path = img_path.relative_to(input_folder)
        save_path = (output_folder / relative_path).with_suffix('.tiff')
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), roi_center)
        print(
            f"menyimpan ke roi_frames: {save_path.relative_to(output_folder)} "
            f"[Input: {img_format} -> Output: {out_format}] "
            f"({w}x{h} -> {roi_center.shape[1]}x{roi_center.shape[0]})"
        )
        success_count += 1

    print(
        f"\nSelesai! {success_count} gambar TIFF berhasil diproses "
        f"(Input Grayscale: {format_counts['Grayscale']}, RGB: {format_counts['RGB']}, "
        f"Lainnya: {format_counts['Lainnya']}) dan disimpan sebagai TIFF Grayscale di: {output_folder}"
    )


if __name__ == "__main__":
    process_roi_for_dataset()