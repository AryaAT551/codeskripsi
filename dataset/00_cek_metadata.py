import os
import cinereader as cr


def cek_metadata(video_path):
  if not os.path.exists(video_path):
    print(f"File tidak ditemukan: {video_path}")
    return

  meta = cr.read_metadata(video_path)

  nama_file = os.path.basename(video_path)
  ukuran_mb = os.path.getsize(video_path) / (1024 * 1024)
  lebar, tinggi = meta.ImWidth, meta.ImHeight  
  total_frame = int(meta.ImageCount)

  fps = float(meta.FrameRate)  # 25000.0 fps
  dt_detik = 1.0 / fps  # 0.00004 detik
  dt_ms = dt_detik * 1000.0  # 0.04 ms (40 mikrodetik)
  durasi_detik = (total_frame - 1) * dt_detik  # 0.0100 detik
  durasi_ms = durasi_detik * 1000.0  # 10.00 ms

  print("=== VERIFIKASI METADATA FILE PHANTOM (.CINE) ===")
  print(f"Nama File      : {nama_file}")
  print(f"Ukuran File    : {ukuran_mb:.2f} MB")
  print(f"Resolusi Citra : {lebar} x {tinggi} piksel")
  print("-" * 52)
  print(f"Capture Rate   : {fps:,.1f} fps")
  print(f"Interval (dt)  : {dt_ms:.4f} ms ({dt_detik * 1e6:.0f} mikrodetik/frame)")
  print(f"Durasi Rekam   : {durasi_detik:.4f} detik ({durasi_ms:.2f} ms)")
  print(
      f"Total Frame    : {total_frame} frame ({fps:,.0f} fps x"
      f" {durasi_detik:.4f} dtk + 1 frame awal)"
  )
  print("=" * 52)


if __name__ == "__main__":
  path_cine = r"d:\codeskripsi (dipake)\dataset\video\B100_10.cine"
  cek_metadata(path_cine)