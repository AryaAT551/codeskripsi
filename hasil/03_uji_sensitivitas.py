import os
import glob
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt


def improved_bilateral_filter_fast(img, d=5, sigma_s=3.0, sigma_r=30.0):
    img_float = img.astype(np.float32)
    h, w = img_float.shape
    pad = d // 2
    padded_img = np.pad(img_float, pad, mode='reflect')

    windows = np.lib.stride_tricks.sliding_window_view(padded_img, (d, d))
    center_val = windows[:, :, pad, pad][..., None, None]

    y_grid, x_grid = np.mgrid[-pad:pad+1, -pad:pad+1]
    omega_s = np.exp(-(x_grid**2 + y_grid**2) / (2.0 * (sigma_s ** 2)))

    total_window_pixels = d * d
    threshold_similar = sigma_r / 3.0

    diff = np.abs(windows - center_val)
    is_similar = diff < threshold_similar
    non_similar_count = np.sum(~is_similar, axis=(-2, -1))

    tau = np.zeros((h, w), dtype=np.float32)
    cond = non_similar_count >= (total_window_pixels / 3.0)

    if np.any(cond):
        valid_counts = np.sum(is_similar, axis=(-2, -1))
        has_valid = cond & (valid_counts > 0)

        masked_sum = np.sum(np.where(is_similar, windows, 0.0), axis=(-2, -1))
        mean_val = np.divide(masked_sum, valid_counts, out=np.zeros_like(masked_sum), where=valid_counts > 0)

        max_val = np.max(np.where(is_similar, windows, -np.inf), axis=(-2, -1))
        min_val = np.min(np.where(is_similar, windows, np.inf), axis=(-2, -1))

        c_2d = windows[:, :, pad, pad]
        phi = c_2d - mean_val

        tau = np.where(has_valid & (phi > 0), max_val - c_2d, tau)
        tau = np.where(has_valid & (phi < 0), min_val - c_2d, tau)

    omega_r = np.exp(-((windows - center_val - tau[..., None, None]) ** 2) / (2.0 * (sigma_r ** 2)))
    weights = omega_s * omega_r
    weight_sum = np.sum(weights, axis=(-2, -1))
    weighted_val = np.sum(weights * windows, axis=(-2, -1))

    output_img = np.where(weight_sum > 0, weighted_val / weight_sum, windows[:, :, pad, pad])
    return np.clip(output_img, 0, 255).astype(np.uint8)


def calculate_mse(image_ref, image_proc):
    ref = image_ref.astype(np.float64)
    proc = image_proc.astype(np.float64)
    err = np.sum((ref - proc) ** 2)
    return err / float(ref.size)


def calculate_psnr(image_ref, image_proc):
    mse = calculate_mse(image_ref, image_proc)
    if mse == 0:
        return float('inf')
    max_y = float(np.max(image_ref))
    if max_y == 0:
        return 0.0
    return 10.0 * np.log10((max_y ** 2) / mse)


def calculate_entropy(image):
    if image is None:
        return 0.0
    hist, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
    i_l = hist / float(image.size)
    i_l = i_l[i_l > 0]
    return float(-np.sum(i_l * np.log2(i_l)))


def get_sorted_images(folder_path):
    if not os.path.exists(folder_path):
        return []
    valid_exts = (
        '*.tif', '*.tiff', '*.TIF', '*.TIFF',
        '*.png', '*.jpg', '*.jpeg', '*.bmp', '*.JPG', '*.PNG'
    )
    files = []
    for root, _, _ in os.walk(folder_path):
        for ext in valid_exts:
            files.extend(glob.glob(os.path.join(root, ext)))
    files.sort()
    return files


def save_txt_report(output_dir, label, metric_name, unit, results):
    os.makedirs(output_dir, exist_ok=True)
    avg_val = np.mean(list(results.values())) if results else 0.0
    clean_name = label.lower().replace(" ", "_").replace("=", "_")
    txt_path = os.path.join(output_dir, f"hasil_{metric_name.lower()}_{clean_name}.txt")

    with open(txt_path, 'w') as f:
        f.write(f"   HASIL EVALUASI {metric_name.upper()} - {label.upper()}\n")
        f.write("==================================================\n\n")
        f.write(f"Total Frame Evaluasi : {len(results)}\n")
        f.write(f"Rata-rata {metric_name:<10} : {avg_val:.4f} {unit}\n\n")
        f.write("--------------------------------------------------\n")
        f.write(f"{'No.':<5} | {'Nama File Frame':<25} | {metric_name:<10}\n")
        f.write("--------------------------------------------------\n")
        for idx, (fname, val) in enumerate(results.items(), start=1):
            f.write(f"{idx:<5} | {fname:<25} | {val:.4f}\n")
        f.write("--------------------------------------------------\n")
        f.write(f"RATA-RATA {metric_name.upper()}: {avg_val:.4f} {unit}\n")
        f.write("--------------------------------------------------\n")


def plot_multi_bar_chart(series_dict, title, ylabel, unit_suffix, output_file):
    first_key = next(iter(series_dict))
    common_files = sorted(list(series_dict[first_key][0].keys()))
    n_frames = len(common_files)

    if n_frames == 0:
        print(f"Tidak ada frame untuk grafik: {title}")
        return

    x = np.arange(n_frames)
    width = 0.85
    bottom_vals = np.zeros(n_frames, dtype=float)

    fig, ax = plt.subplots(figsize=(13, 6.5))

    for label, (res_dict, bar_color, line_color, line_style) in series_dict.items():
        vals = np.array([res_dict[f] for f in common_files], dtype=float)
        avg_val = np.mean(vals)

        # Stacked Bar Chart (warna pastel/lembut agar tidak mencolok)
        ax.bar(
            x, vals, width, bottom=bottom_vals,
            label=f"Batang {label}", color=bar_color, alpha=0.70, linewidth=0, zorder=2
        )
        bottom_vals += vals

        # Garis rata-rata (warna gelap kontras + outline putih + gaya garis berbeda)
        ax.axhline(y=avg_val, color='white', linestyle='-', linewidth=3.4, zorder=4)
        ax.axhline(
            y=avg_val,
            color=line_color,
            linestyle=line_style,
            linewidth=1.8,
            zorder=5,
            label=f"Rata-rata {label} ({avg_val:.2f}{unit_suffix})"
        )

    ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
    ax.set_xlabel('Frame', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=48)

    ax.set_xlim(-1, n_frames)
    ticks = np.arange(0, n_frames + 1, 10)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], rotation=0)

    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, 1.14),
        ncol=3,
        fontsize=8.5,
        frameon=True
    )
    ax.grid(axis='y', linestyle=':', alpha=0.5, zorder=1)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    if not (base_dir / "dataset" / "roi_frames").exists():
        base_dir = base_dir.parent

    ref_dir = base_dir / "dataset" / "roi_frames"
    out_root = base_dir / "hasil" / "output_sensitivitas"
    out_txt_dir = out_root / "laporan_txt"
    os.makedirs(out_root, exist_ok=True)

    ref_files = get_sorted_images(str(ref_dir))
    images = [(os.path.basename(f), cv2.imread(f, cv2.IMREAD_GRAYSCALE)) for f in ref_files]
    images = [(fname, img) for fname, img in images if img is not None]

    # (label, clipLimit, warna_batang_soft, warna_garis_kontras, gaya_garis)
    clahe_configs = [
        ("clipLimit = 1.0", 1.0, "#81E6D9", "#1A365D", "--"),   # Batang Mint, Garis Biru Dongker
        ("clipLimit = 2.0", 2.0, "#63B3ED", "#6B46C1", "-."),   # Batang Biru Muda, Garis Ungu Tua
        ("clipLimit = 4.0", 4.0, "#FBD38D", "#9B2C2C", ":"),    # Batang Oranye Muda, Garis Merah Marun
    ]

    clahe_psnr_series = {}
    clahe_entropy_series = {}

    for label, clip_val, bar_color, line_color, line_style in clahe_configs:
        clahe = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
        psnr_res = {}
        ent_res = {}

        for fname, img in images:
            proc = clahe.apply(img)
            psnr_res[fname] = calculate_psnr(img, proc)
            ent_res[fname] = calculate_entropy(proc)

        clahe_psnr_series[label] = (psnr_res, bar_color, line_color, line_style)
        clahe_entropy_series[label] = (ent_res, bar_color, line_color, line_style)

        save_txt_report(str(out_txt_dir), f"CLAHE_{label}", "PSNR", "dB", psnr_res)
        save_txt_report(str(out_txt_dir), f"CLAHE_{label}", "Entropy", "bits", ent_res)
        print(f"CLAHE {label} -> Rata-rata PSNR: {np.mean(list(psnr_res.values())):.2f} dB | Entropy: {np.mean(list(ent_res.values())):.2f}")

    plot_multi_bar_chart(
        clahe_psnr_series,
        "Uji Sensitivitas PSNR Per Frame: Variasi Parameter CLAHE",
        "PSNR (dB)",
        " dB",
        str(out_root / "1_grafik_psnr_clahe.png")
    )

    plot_multi_bar_chart(
        clahe_entropy_series,
        "Uji Sensitivitas Entropy Per Frame: Variasi Parameter CLAHE",
        "Entropy",
        "",
        str(out_root / "2_grafik_entropy_clahe.png")
    )

    # (label, sigmaColor, warna_batang_soft, warna_garis_kontras, gaya_garis)
    bilateral_configs = [
        ("sigmaColor = 15.0", 15.0, "#9AE6B4", "#1A365D", "--"), # Batang Hijau Soft, Garis Biru Dongker
        ("sigmaColor = 30.0", 30.0, "#90CDF4", "#6B46C1", "-."), # Batang Biru Soft, Garis Ungu Tua
        ("sigmaColor = 60.0", 60.0, "#FEB2B2", "#9C4221", ":"),  # Batang Merah Soft, Garis Cokelat Tua
    ]

    bilat_psnr_series = {}
    bilat_entropy_series = {}

    for label, sr_val, bar_color, line_color, line_style in bilateral_configs:
        psnr_res = {}
        ent_res = {}

        for fname, img in images:
            proc = improved_bilateral_filter_fast(img, d=5, sigma_s=3.0, sigma_r=sr_val)
            psnr_res[fname] = calculate_psnr(img, proc)
            ent_res[fname] = calculate_entropy(proc)

        bilat_psnr_series[label] = (psnr_res, bar_color, line_color, line_style)
        bilat_entropy_series[label] = (ent_res, bar_color, line_color, line_style)

        save_txt_report(str(out_txt_dir), f"Bilateral_{label}", "PSNR", "dB", psnr_res)
        save_txt_report(str(out_txt_dir), f"Bilateral_{label}", "Entropy", "bits", ent_res)
        print(f"Bilateral {label} -> Rata-rata PSNR: {np.mean(list(psnr_res.values())):.2f} dB | Entropy: {np.mean(list(ent_res.values())):.2f}")

    plot_multi_bar_chart(
        bilat_psnr_series,
        "Uji Sensitivitas PSNR Per Frame: Variasi Parameter Bilateral Filter",
        "PSNR (dB)",
        " dB",
        str(out_root / "3_grafik_psnr_bilateral.png")
    )

    plot_multi_bar_chart(
        bilat_entropy_series,
        "Uji Sensitivitas Entropy Per Frame: Variasi Parameter Bilateral Filter",
        "Entropy",
        "",
        str(out_root / "4_grafik_entropy_bilateral.png")
    )

    print("Selesai! Ke-4 grafik berhasil dibuat.")