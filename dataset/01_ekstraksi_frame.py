import os
import glob
import cv2
import numpy as np  # [TAMBAHAN]
import cinereader as cr


def extract_frames():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    video_folder = os.path.join(current_dir, "video")
    output_base_folder = os.path.join(current_dir, "frames")

    video_paths = glob.glob(os.path.join(video_folder, "*.cine"))

    if not video_paths:
        print(
            f"[ERROR] Tidak ditemukan file video (.cine) di dalam folder: {video_folder}"
        )
        return

    print(f"Ditemukan {len(video_paths)} file .cine.")
    print("Memulai ekstraksi ke format TIFF dan pengecekan dimensi citra\n")

    for video_path in video_paths:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_output_folder = os.path.join(output_base_folder, video_name)

        os.makedirs(video_output_folder, exist_ok=True)
        
        try:
            metadata = cr.read_metadata(video_path)
            _, images, _ = cr.read(
                video_path,
                start=metadata.FirstImageNo,
                count=metadata.ImageCount,
            )
        except Exception as e:
            print(
                f"[ERROR] Gagal membuka atau membaca file .cine: {video_path}. Error: {e}"
            )
            continue

        frame_count = 0
        dimension_reference = None
        dimension_consistent = True
        converted_to_grayscale = False
        saved_format_info = ""

        for frame in images:

            height, width = frame.shape[:2]
            orig_channels = 1 if frame.ndim == 2 else frame.shape[2]

            if orig_channels == 3:
                channel_info = "RGB (3 Kanal)"
            elif orig_channels == 1:
                channel_info = "Grayscale (1 Kanal)"
            else:
                channel_info = f"{orig_channels} Kanal"

            # Konversi ke grayscale jika inputnya 3 kanal (RGB/BGR)
            if orig_channels == 3:
                frame_to_save = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                converted_to_grayscale = True
            else:
                frame_to_save = frame

            # [TAMBAHAN] Normalisasi ke 8-bit (0-255) agar TIFF tidak terlihat hitam di Windows Photos
            if frame_to_save.dtype != np.uint8:
                frame_to_save = cv2.normalize(
                    frame_to_save, None, 0, 255, cv2.NORM_MINMAX
                ).astype(np.uint8)

            post_height, post_width = frame_to_save.shape[:2]
            post_channels = (
                1 if frame_to_save.ndim == 2 else frame_to_save.shape[2]
            )
            current_dimension = (post_width, post_height, post_channels)

            # Tentukan keterangan format TIFF yang disimpan
            if post_channels == 1:
                saved_format_info = "Grayscale (1 Kanal)"
            elif post_channels == 3:
                saved_format_info = "RGB (3 Kanal)"
            else:
                saved_format_info = f"{post_channels} Kanal"

            if dimension_reference is None:
                dimension_reference = current_dimension
                print(f"\nVideo Cine '{video_name}':")
                print(f"  - Dimensi citra       : {width} x {height} piksel")
                print(f"  - Format awal (.cine) : {channel_info}")
                print(f"  - Format hasil (.tiff): {saved_format_info} - {post_width} x {post_height} piksel")

            elif current_dimension != dimension_reference:
                dimension_consistent = False
                print(
                    f"[PERINGATAN] Frame ke-{frame_count} pada video "
                    f"'{video_name}' memiliki dimensi berbeda: "
                    f"{post_width} x {post_height}, kanal = {post_channels}"
                )

            # Simpan dengan ekstensi .tiff
            frame_name = f"frame_{frame_count:04d}.tiff"
            frame_path = os.path.join(video_output_folder, frame_name)

            if cv2.imwrite(frame_path, frame_to_save):
                frame_count += 1
            else:
                print(f"[ERROR] Gagal menyimpan frame: {frame_path}")

        if converted_to_grayscale:
            print(
                f"Input RGB terdeteksi. Berhasil dikonversi dan disimpan sebagai TIFF {saved_format_info}."
            )
        else:
            print(
                f"Input Grayscale terdeteksi. Berhasil disimpan sebagai TIFF {saved_format_info}."
            )

        print(
            f"Video '{video_name}': {frame_count} frame (.tiff) berhasil disimpan dalam format {saved_format_info}."
        )

        if dimension_consistent:
            print("Status dimensi: Konsisten.")
        else:
            print("Status dimensi: Tidak konsisten.")

        print("-" * 50)


if __name__ == "__main__":
    extract_frames()