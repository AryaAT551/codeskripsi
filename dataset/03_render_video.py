import os
import glob
import cv2


def render_videos():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    frames_base_folder = os.path.join(current_dir, "frames")
    video_output_folder = os.path.join(current_dir, "video")

    subfolders = [f.path for f in os.scandir(frames_base_folder) if f.is_dir()]

    if not subfolders:
        print(f"[ERROR] Tidak ditemukan folder di: {frames_base_folder}")
        return

    fps = 30

    for folder in subfolders:
        video_name = os.path.basename(folder)
        daftar_gambar = sorted(glob.glob(os.path.join(folder, "*.jpg")))[:251]

        if not daftar_gambar:
            continue

        frame_pertama = cv2.imread(daftar_gambar[0])
        tinggi, lebar = frame_pertama.shape[:2]

        output_path = os.path.join(video_output_folder, f"{video_name}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (lebar, tinggi))

        for file_gambar in daftar_gambar:
            img = cv2.imread(file_gambar)
            if img is not None:
                video_writer.write(img)

        video_writer.release()
        print(f"[BERHASIL] {len(daftar_gambar)} frame -> {output_path}")


if __name__ == "__main__":
    render_videos()