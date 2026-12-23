import cv2
import numpy as np

# Daftar referensi warna dalam ruang warna HSV (Hue: 0-179, Sat: 0-255, Val: 0-255)
COLOR_RANGES = {
    "Hitam": ([0, 0, 0], [179, 255, 50]),
    "Putih": ([0, 0, 200], [179, 40, 255]),
    "Abu-abu": ([0, 0, 51], [179, 40, 199]),
    "Merah": ([0, 70, 50], [10, 255, 255]),
    "Merah Tua": ([170, 70, 50], [179, 255, 255]),
    "Oranye": ([11, 70, 50], [25, 255, 255]),
    "Kuning": ([26, 70, 50], [34, 255, 255]),
    "Hijau": ([35, 70, 50], [85, 255, 255]),
    "Biru": ([86, 70, 50], [130, 255, 255]),
    "Ungu": ([131, 70, 50], [169, 255, 255]),
}

def extract_dominant_color(image_bgr: np.ndarray, mask: np.ndarray = None) -> str:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    if mask is not None:
        # Ambil hanya piksel yang berada di dalam mask objek hasil MMDetection
        pixels = hsv[mask > 0]
    else:
        # Fallback: ambil area tengah gambar jika mask belum tersedia
        h, w, _ = hsv.shape
        crop = hsv[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
        pixels = crop.reshape(-1, 3)

    if len(pixels) == 0:
        return "Tidak Diketahui"

    best_color = "Lainnya"
    max_count = 0

    for color_name, (lower, upper) in COLOR_RANGES.items():
        lower_np = np.array(lower, dtype=np.uint8)
        upper_np = np.array(upper, dtype=np.uint8)
        in_range = np.all((pixels >= lower_np) & (pixels <= upper_np), axis=1)
        count = int(np.sum(in_range))

        if count > max_count:
            max_count = count
            best_color = color_name

    return "Merah" if best_color == "Merah Tua" else best_color