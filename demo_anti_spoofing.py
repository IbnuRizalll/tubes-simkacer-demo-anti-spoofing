#!/usr/bin/env python3
"""Demo deteksi serangan presentasi wajah (face anti-spoofing) tiga lapis.

Tugas Besar Sistem Keamanan Cerdas — Bab IV Improvement.
Kelompok: Ibnu Rizal Mutaqim (2311102067), Rizky Perlinta Sembiring
(2311102061), Ahmad Titana Nanda Pramudya (2311102042), Jeky Sebayang
(103112430160). S1 Teknik Informatika, Telkom University Purwokerto.

Cara kerja (implementasi sederhana terinspirasi paper yang direview
kelompok, bukan reimplementasi penuh papernya; lihat REFERENSI.md):

Lapis 1 - Tekstur patch berwarna (gagasan PatchNet, CVPR 2022, dan
    analisis tekstur warna Boulkenafet dkk.):
    Crop wajah dibagi menjadi patch 4x4 tanpa distorsi. Tiap patch
    dihitung entropi histogram LBP pada kanal Y, Cb, Cr (YCbCr) dan
    variansi Laplacian-nya, lalu diambil mediannya. Skor itu dikurangi
    penalti moire: pola piksel layar dan raster cetak menimbulkan puncak
    periodik kuat pada spektrum frekuensi (FFT), sedangkan kulit asli
    spektrumnya menyebar. Tanpa penalti ini foto layar justru bertekstur
    kaya dan skornya mendekati wajah asli.

Lapis 2 - Gerak temporal (gagasan TSS, Pattern Recognition Letters 2022):
    ROI wajah antar frame disejajarkan dengan korelasi fase sebelum
    selisihnya dihitung, sehingga goyangan tangan yang menggeser
    seluruh foto tidak terhitung sebagai gerak wajah. Skor gerak adalah
    perubahan isi ROI yang tersisa setelah penjajaran: gerak mikro dan
    kedipan wajah asli tetap terbaca, foto yang digoyang atau dipegang
    diam hampir tidak menghasilkan perubahan. ROI juga diakumulasi
    menjadi citra rata-rata temporal sebagai pratinjau.

Lapis 3 - Identitas wajah (SFace, OpenCV Zoo):
    Kalibrasi tombol k sekaligus mendaftarkan embedding wajah subjek.
    Wajah di depan kamera dibandingkan kemiripannya (cosine similarity)
    dengan embedding terdaftar. Lapis ini menjawab "wajah siapa",
    melengkapi dua lapis anti-spoofing yang menjawab "wajah hidup atau
    medium serangan": wajah asli orang lain lolos lapis 1-2 tetapi
    gagal di lapis ini, foto wajah subjek sendiri gagal di lapis 1.
    Ambang kemiripan 0,363 adalah ambang cosine yang direkomendasikan
    OpenCV Zoo untuk SFace. Sebelum kalibrasi lapis ini belum aktif.

Keputusan DITERIMA hanya jika ketiga lapis lolos. Hasil tiap percobaan
dicatat ke hasil/pencatatan.csv untuk dihitung APCER/BPCER-nya dengan
hitung_metrik.py (metrik ISO/IEC 30107-3).

Tombol saat jendela demo aktif:
    k   kalibrasi ambang tekstur + daftarkan identitas (tahan 3 detik)
    1   percobaan skenario wajah asli
    2   percobaan skenario foto cetak
    3   percobaan skenario replay layar
    s   simpan screenshot ke folder hasil/
    q   keluar

Contoh menjalankan:
    python demo_anti_spoofing.py --nama Ibnu
"""

import argparse
import csv
import os
import time
from collections import deque

import cv2
import numpy as np

SKENARIO = {"1": "wajah_asli", "2": "foto_cetak", "3": "replay_layar"}
DURASI_UJI = 4.0
DURASI_KALIBRASI = 6.0
LEBAR_PANEL = 360

# palet tampilan (BGR): latar gelap netral, hijau diterima, merah ditolak
LATAR = (32, 30, 28)
TEKS = (240, 240, 240)
TEKS_REDUP = (170, 170, 170)
HIJAU = (90, 200, 90)
MERAH = (70, 70, 230)
KUNING = (60, 200, 240)
GARIS = (80, 78, 75)


# ---------------------------------------------------------------- lapis 1
def histogram_lbp(gray):
    """Histogram Local Binary Pattern 8 tetangga (256 bin, ternormalisasi)."""
    tengah = gray[1:-1, 1:-1]
    kode = np.zeros(tengah.shape, dtype=np.uint8)
    tetangga = [
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:],
        gray[1:-1, 2:], gray[2:, 2:], gray[2:, 1:-1],
        gray[2:, :-2], gray[1:-1, :-2],
    ]
    for i, t in enumerate(tetangga):
        kode |= ((t >= tengah).astype(np.uint8) << i)
    hist = np.bincount(kode.ravel(), minlength=256).astype(np.float64)
    return hist / max(hist.sum(), 1)


def entropi(hist):
    p = hist[hist > 0]
    return float(-(p * np.log2(p)).sum())


def penalti_moire(wajah_bgr):
    """Penalti pola periodik medium presentasi dari spektrum FFT.

    Piksel layar dan raster cetak menghasilkan puncak frekuensi yang
    menonjol pada cincin frekuensi tinggi; kulit asli tidak. Penalti
    nol untuk spektrum menyebar dan membesar mengikuti ketajaman puncak.
    """
    gray = cv2.cvtColor(cv2.resize(wajah_bgr, (256, 256)),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray -= gray.mean()
    jendela = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
    spektrum = np.abs(np.fft.fftshift(np.fft.fft2(gray * jendela)))
    y, x = np.mgrid[0:256, 0:256]
    r = np.sqrt((x - 128) ** 2 + (y - 128) ** 2)
    nilai = spektrum[(r > 24) & (r < 120)]
    rasio = np.percentile(nilai, 99.9) / (np.median(nilai) + 1e-6)
    return float(max(0.0, np.log10(rasio) - 0.55) * 3.0)


def fitur_debug(wajah_bgr):
    """Fitur mentah crop wajah untuk kalibrasi pembeda medium presentasi."""
    wajah_bgr = cv2.resize(wajah_bgr, (256, 256))
    ycbcr = cv2.cvtColor(wajah_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(wajah_bgr, cv2.COLOR_BGR2HSV)
    gray = ycbcr[:, :, 0]
    return {
        "ent_Y": round(float(entropi(histogram_lbp(gray))), 3),
        "ent_Cr": round(float(entropi(histogram_lbp(ycbcr[:, :, 1]))), 3),
        "ent_Cb": round(float(entropi(histogram_lbp(ycbcr[:, :, 2]))), 3),
        "std_Cr": round(float(ycbcr[:, :, 1].std()), 2),
        "std_Cb": round(float(ycbcr[:, :, 2].std()), 2),
        "lap_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "sat_mean": round(float(hsv[:, :, 1].mean()), 1),
        "sat_std": round(float(hsv[:, :, 1].std()), 1),
        "glare": round(float((gray > 240).mean()), 4),
        "penalti_moire": round(penalti_moire(wajah_bgr), 3),
    }


def skor_tekstur_patch(wajah_bgr, grid=4):
    """Skor tekstur median antar patch dari kanal Y, Cb, Cr.

    Makin tinggi makin kaya tekstur mikronya. Mengembalikan juga skor
    tiap patch (grid x grid) untuk divisualkan sebagai peta patch.
    """
    wajah_bgr = cv2.resize(wajah_bgr, (256, 256))
    ycbcr = cv2.cvtColor(wajah_bgr, cv2.COLOR_BGR2YCrCb)
    h, w = ycbcr.shape[:2]
    ph, pw = h // grid, w // grid
    if ph < 8 or pw < 8:
        return 0.0, np.zeros((grid, grid))
    peta = np.zeros((grid, grid))
    for r in range(grid):
        for c in range(grid):
            patch = ycbcr[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            e = np.mean([entropi(histogram_lbp(patch[:, :, k]))
                         for k in range(3)])                    # 0..8 bit
            tajam = cv2.Laplacian(patch[:, :, 0], cv2.CV_64F).var()
            peta[r, c] = e + min(np.log1p(tajam) / 4.0, 2.0)
    hsv = cv2.cvtColor(wajah_bgr, cv2.COLOR_BGR2HSV)
    sat = float(hsv[:, :, 1].mean())
    lap = float(cv2.Laplacian(ycbcr[:, :, 0], cv2.CV_64F).var())
    skor = float(np.median(peta)) \
        + 3.0 * np.log(max(sat, 1.0) / 50.0) \
        + 0.25 * np.log(max(lap, 1.0) / 60.0)
    return skor, peta


# ---------------------------------------------------------------- lapis 2
class PelacakGerak:
    """Skor gerak temporal + akumulasi citra ROI ala TSS."""

    def __init__(self, jendela_detik=DURASI_UJI):
        self.jendela = jendela_detik
        self.riwayat = deque()       # (waktu, diff_roi, pusat)
        self.roi_sebelumnya = None
        self.akumulasi = None        # rata-rata berjalan ROI berwarna
        self.jumlah_akumulasi = 0

    def reset(self):
        self.riwayat.clear()
        self.roi_sebelumnya = None
        self.akumulasi = None
        self.jumlah_akumulasi = 0

    def perbarui(self, wajah_bgr, pusat):
        roi = cv2.resize(wajah_bgr, (96, 96))
        gray = cv2.GaussianBlur(
            cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0
        ).astype(np.float32)
        diff = 0.0
        if self.roi_sebelumnya is not None:
            (dx, dy), _ = cv2.phaseCorrelate(self.roi_sebelumnya, gray)
            sejajar = cv2.warpAffine(
                self.roi_sebelumnya,
                np.float32([[1, 0, dx], [0, 1, dy]]), (96, 96),
                borderMode=cv2.BORDER_REPLICATE)
            diff = min(float(np.abs(gray - sejajar)[8:-8, 8:-8].mean()), 4.0)
        self.roi_sebelumnya = gray
        if self.akumulasi is None:
            self.akumulasi = roi.astype(np.float32)
            self.jumlah_akumulasi = 1
        else:
            self.jumlah_akumulasi += 1
            self.akumulasi += (roi.astype(np.float32) - self.akumulasi) \
                / self.jumlah_akumulasi
        sekarang = time.time()
        self.riwayat.append((sekarang, diff, pusat))
        while self.riwayat and sekarang - self.riwayat[0][0] > self.jendela:
            self.riwayat.popleft()

    def skor(self):
        if len(self.riwayat) < 5:
            return 0.0
        diffs = np.array([d for _, d, _ in self.riwayat])
        return float(diffs.mean())

    def citra_akumulasi(self):
        if self.akumulasi is None:
            return None
        return np.clip(self.akumulasi, 0, 255).astype(np.uint8)


class PelacakKedip:
    """Kedipan dari patch mata landmark YuNet: rasio piksel gelap mata."""
    def __init__(self):
        self.riwayat = deque()
    def reset(self):
        self.riwayat.clear()
    def perbarui(self, frame, b):
        x, y, w, h = b[0], b[1], b[2], b[3]
        nilai = []
        for ex, ey in ((b[4], b[5]), (b[6], b[7])):
            r = max(int(w * 0.09), 4)
            patch = frame[max(int(ey)-r,0):int(ey)+r, max(int(ex)-r,0):int(ex)+r]
            if patch.size:
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                nilai.append(float((gray < np.percentile(gray, 25)).mean()))
        if nilai:
            self.riwayat.append((time.time(), float(np.mean(nilai))))
            while self.riwayat and time.time() - self.riwayat[0][0] > DURASI_UJI:
                self.riwayat.popleft()
    def jumlah_kedip(self):
        if len(self.riwayat) < 10:
            return 0
        t = np.array([a for a, _ in self.riwayat])
        v = np.array([n for _, n in self.riwayat])
        if len(v) >= 5:
            v = np.convolve(v, np.ones(5) / 5, mode='same')
        ambang = np.median(v) - 1.0 * np.std(v)
        kedip, di_bawah, terakhir = 0, False, -1.0
        for waktu, n in zip(t, v):
            if n < ambang and not di_bawah and waktu - terakhir > 0.3:
                kedip += 1; di_bawah = True; terakhir = waktu
            elif n >= ambang:
                di_bawah = False
        return kedip

class PelacakRPPG:
    """Sinyal denyut rPPG: kanal hijau ROI dahi/pipi, FFT 0,7-3 Hz."""
    def __init__(self):
        self.riwayat = deque()
    def reset(self):
        self.riwayat.clear()
    def perbarui(self, crop):
        h, w = crop.shape[:2]
        roi = crop[int(h*0.08):int(h*0.28), int(w*0.3):int(w*0.7)]
        if roi.size:
            self.riwayat.append((time.time(), roi.reshape(-1,3).mean(axis=0)))
            while self.riwayat and time.time() - self.riwayat[0][0] > 10:
                self.riwayat.popleft()
    def skor(self):
        if len(self.riwayat) < 30:
            return 0.0
        t = np.array([a for a, _ in self.riwayat]); rgb = np.array([b for _, b in self.riwayat], dtype=float)
        rgb = rgb / np.maximum(rgb.mean(axis=0), 1e-9)
        s1 = rgb[:,1] - rgb[:,0]; s2 = rgb[:,1] + rgb[:,0] - 2*rgb[:,2]
        v = s1 + (np.std(s1) / max(np.std(s2),1e-9)) * s2
        if t[-1] - t[0] < 3:
            return 0.0
        fs = 30.0
        t_baru = np.arange(t[0], t[-1], 1 / fs)
        v = np.interp(t_baru, t, v)
        t = t_baru
        v = v - np.polyval(np.polyfit(t - t[0], v, 1), t - t[0])
        spektrum = np.abs(np.fft.rfft(v * np.hanning(len(v))))
        freq = np.fft.rfftfreq(len(v), 1 / fs)
        pita = (freq >= 0.7) & (freq <= 3.0)
        if not pita.any() or spektrum[~pita].size == 0:
            return 0.0
        return float(spektrum[pita].max() / (np.median(spektrum[~pita]) + 1e-9))

# ---------------------------------------------------------------- tampilan
def bar_skor(kanvas, x, y, lebar, skor, ambang, maksimum, lolos):
    """Bar skor dengan penanda posisi ambang."""
    cv2.rectangle(kanvas, (x, y), (x + lebar, y + 14), GARIS, 1)
    isi = int(lebar * min(skor / maksimum, 1.0))
    cv2.rectangle(kanvas, (x, y), (x + isi, y + 14),
                  HIJAU if lolos else MERAH, -1)
    xa = x + int(lebar * min(ambang / maksimum, 1.0))
    cv2.line(kanvas, (xa, y - 3), (xa, y + 17), KUNING, 2)


def gambar_tampilan(frame, kotak, peta_patch, skor_t, ambang_t, skor_g,
                    ambang_g, skor_i, ambang_i, status, warna_status,
                    progres, riwayat, citra_akumulasi, fps):
    """Susun kanvas: video di kiri, panel skor di kanan."""
    h, w = frame.shape[:2]
    kanvas = np.full((h, w + LEBAR_PANEL, 3), LATAR, np.uint8)
    kanvas[:, :w] = frame
    px = w + 18
    lebar_bar = LEBAR_PANEL - 36

    if kotak:
        x, y, bw, bh = kotak
        cv2.rectangle(kanvas, (x, y), (x + bw, y + bh), warna_status, 2)
        # grid patch 4x4 di atas wajah, meniru pembagian patch PatchNet
        for i in range(1, 4):
            cv2.line(kanvas, (x + bw * i // 4, y),
                     (x + bw * i // 4, y + bh), (255, 255, 255), 1)
            cv2.line(kanvas, (x, y + bh * i // 4),
                     (x + bw, y + bh * i // 4), (255, 255, 255), 1)
        label = status
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(kanvas, (x, y - th - 12), (x + tw + 12, y),
                      warna_status, -1)
        cv2.putText(kanvas, label, (x + 6, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)

    y = 40
    cv2.putText(kanvas, "ANTI-SPOOFING EMPAT LAPIS", (px, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEKS, 2)
    y += 22
    cv2.putText(kanvas, "TUBES Sistem Keamanan Cerdas", (px, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEKS_REDUP, 1)
    y += 38
    cv2.putText(kanvas, status, (px, y), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                warna_status, 3)
    y += 24
    if progres is not None:
        cv2.rectangle(kanvas, (px, y), (px + lebar_bar, y + 8), GARIS, 1)
        cv2.rectangle(kanvas, (px, y),
                      (px + int(lebar_bar * progres), y + 8), KUNING, -1)
    y += 26

    for judul, skor, ambang, maks in (
            ("Lapis 1 - Tekstur patch (PatchNet)", skor_t, ambang_t, 9.0),
            ("Lapis 2 - Gerak temporal (TSS)", skor_g, ambang_g, 4.0),
            ("Lapis 3 - Identitas wajah (SFace)", skor_i, ambang_i, 1.0)):
        lolos = skor >= ambang
        cv2.putText(kanvas, judul, (px, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, TEKS, 1)
        y += 18
        bar_skor(kanvas, px, y, lebar_bar, skor, ambang, maks, lolos)
        y += 28
        cv2.putText(kanvas,
                    f"skor {skor:.2f}  ambang {ambang:.2f}  "
                    f"{'LOLOS' if lolos else 'GAGAL'}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    HIJAU if lolos else MERAH, 1)
        y += 28

    if citra_akumulasi is not None:
        # pratinjau akumulasi temporal di kanan blok riwayat
        ax = px + lebar_bar - 72
        if y + 90 < h - 60:
            cv2.putText(kanvas, "Akumulasi TSS", (ax - 6, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEKS, 1)
            kecil = cv2.resize(citra_akumulasi, (72, 72))
            kanvas[y + 8:y + 80, ax:ax + 72] = kecil
            cv2.rectangle(kanvas, (ax, y + 8), (ax + 72, y + 80), GARIS, 1)

    if riwayat:
        cv2.putText(kanvas, "Keputusan terakhir", (px, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEKS, 1)
        y += 20
        for teks, diterima in riwayat[-5:]:
            cv2.putText(kanvas, teks, (px, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, HIJAU if diterima else MERAH, 1)
            y += 18

    cv2.putText(kanvas, f"FPS {fps:.0f}", (px, h - 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEKS_REDUP, 1)
    cv2.putText(kanvas, "k kalibrasi | 1 asli 2 foto 3 replay",
                (px, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEKS_REDUP, 1)
    cv2.putText(kanvas, "s screenshot | q keluar", (px, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEKS_REDUP, 1)
    return kanvas


# ------------------------------------------------------------------- utama
def catat_hasil(baris, folder="hasil"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "pencatatan.csv")
    baru = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris.keys()))
        if baru:
            w.writeheader()
        w.writerow(baris)
    return path


def main():
    ap = argparse.ArgumentParser(description="Demo anti-spoofing tiga lapis")
    ap.add_argument("--nama", default="subjek", help="nama subjek uji")
    ap.add_argument("--kamera", type=int, default=0, help="indeks kamera")
    ap.add_argument("--ambang-tekstur", type=float, default=7.6,
                    help="ambang awal skor tekstur (kalibrasi dengan tombol k)")
    ap.add_argument("--ambang-gerak", type=float, default=0.35,
                    help="ambang skor gerak temporal")
    ap.add_argument("--ambang-rppg", type=float, default=3.0,
                    help="ambang SNR sinyal denyut rPPG")
    ap.add_argument("--ambang-identitas", type=float, default=0.363,
                    help="ambang cosine similarity SFace (rekomendasi OpenCV Zoo)")
    ap.add_argument("--debug", action="store_true",
                    help="cetak fitur mentah tiap percobaan untuk kalibrasi")
    args = ap.parse_args()

    # Deteksi wajah YuNet (OpenCV Zoo). Haar cascade tidak dipakai karena
    # CascadeClassifier dihapus pada OpenCV 5; YuNet jalan di OpenCV 4.8+.
    model = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "models", "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(model):
        raise SystemExit(f"Model deteksi wajah tidak ditemukan: {model}")
    detektor = cv2.FaceDetectorYN.create(model, "", (640, 480),
                                         score_threshold=0.7,
                                         nms_threshold=0.3, top_k=5000)
    model_sface = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models",
                               "face_recognition_sface_2021dec_int8.onnx")
    if not os.path.exists(model_sface):
        raise SystemExit(f"Model pengenalan wajah tidak ditemukan: "
                         f"{model_sface}")
    pengenal = cv2.FaceRecognizerSF.create(model_sface, "")
    kamera = cv2.VideoCapture(args.kamera)
    if not kamera.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Coba --kamera 1.")

    ambang_tekstur = args.ambang_tekstur
    pelacak = PelacakGerak()
    pelacak_kedip = PelacakKedip()
    pelacak_rppg = PelacakRPPG()
    mode = "pantau"           # pantau | kalibrasi | uji
    skenario_uji = None
    mulai_mode = 0.0
    sampel_kalibrasi, sampel_tekstur_uji, sampel_fitur_uji = [], [], []
    sampel_embedding, sampel_identitas_uji = [], []
    embedding_terdaftar = None
    riwayat = []
    fps, t_frame = 0.0, time.time()

    print("Demo berjalan. k=kalibrasi, 1/2/3=percobaan, s=screenshot, q=keluar")
    while True:
        ok, frame = kamera.read()
        if not ok:
            break
        sekarang = time.time()
        fps = 0.9 * fps + 0.1 / max(sekarang - t_frame, 1e-6)
        t_frame = sekarang

        detektor.setInputSize((frame.shape[1], frame.shape[0]))
        _, wajah = detektor.detect(frame)
        skor_t, skor_g, skor_i, kotak, peta = 0.0, 0.0, 0.0, None, None
        embedding = None
        if wajah is not None and len(wajah):
            # baris YuNet: x, y, w, h, 5 titik landmark, skor
            b = max(wajah, key=lambda r: r[2] * r[3])
            x, y, w, h = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            x, y = max(x, 0), max(y, 0)
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)
            kotak = (x, y, w, h)
            crop = frame[y:y + h, x:x + w]
            skor_t, peta = skor_tekstur_patch(crop)
            pelacak.perbarui(crop, (x + w / 2, y + h / 2))
            pelacak_kedip.perbarui(frame, b)
            pelacak_rppg.perbarui(crop)
            skor_g = pelacak.skor()
            wajah_selaras = pengenal.alignCrop(frame, b)
            embedding = pengenal.feature(wajah_selaras).flatten()
            embedding = embedding / max(np.linalg.norm(embedding), 1e-9)
            if embedding_terdaftar is not None:
                skor_i = float(np.dot(embedding, embedding_terdaftar))

        progres = None
        if mode == "kalibrasi":
            progres = min((sekarang - mulai_mode) / DURASI_KALIBRASI, 1.0)
            if kotak:
                sampel_kalibrasi.append(skor_t)
                if embedding is not None:
                    sampel_embedding.append(embedding)
            if progres >= 1.0 and sampel_kalibrasi:
                baseline = float(np.median(sampel_kalibrasi))
                sebaran = float(np.percentile(sampel_kalibrasi, 10))
                ambang_tekstur = min(baseline * 0.90, sebaran * 0.98)
                if sampel_embedding:
                    rata = np.median(sampel_embedding, axis=0)
                    embedding_terdaftar = rata / max(
                        np.linalg.norm(rata), 1e-9)
                print(f"Kalibrasi selesai. Baseline tekstur wajah asli "
                      f"{baseline:.2f}, ambang dipasang {ambang_tekstur:.2f}. "
                      f"Identitas {args.nama} terdaftar.")
                mode = "pantau"
        elif mode == "uji":
            progres = min((sekarang - mulai_mode) / DURASI_UJI, 1.0)
            if kotak:
                sampel_tekstur_uji.append(skor_t)
                sampel_identitas_uji.append(skor_i)
                if args.debug:
                    sampel_fitur_uji.append(fitur_debug(crop))
            if progres >= 1.0:
                skor_t_uji = (float(np.median(sampel_tekstur_uji))
                              if sampel_tekstur_uji else 0.0)
                skor_i_uji = (float(np.median(sampel_identitas_uji))
                              if sampel_identitas_uji else 0.0)
                identitas_lolos = (embedding_terdaftar is None
                                   or skor_i_uji >= args.ambang_identitas)
                kedip = pelacak_kedip.jumlah_kedip()
                skor_rppg = pelacak_rppg.skor()
                gerak_lolos = skor_g >= args.ambang_gerak and kedip >= 1
                diterima = (skor_t_uji >= ambang_tekstur
                            and gerak_lolos
                            and skor_rppg >= args.ambang_rppg
                            and identitas_lolos)
                keputusan = "DITERIMA" if diterima else "DITOLAK"
                path = catat_hasil({
                    "waktu": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "subjek": args.nama,
                    "skenario": skenario_uji,
                    "skor_tekstur": round(skor_t_uji, 3),
                    "ambang_tekstur": round(ambang_tekstur, 3),
                    "skor_gerak": round(skor_g, 3),
                    "ambang_gerak": args.ambang_gerak,
                    "kemiripan_identitas": round(skor_i_uji, 3),
                    "ambang_identitas": args.ambang_identitas,
                    "jumlah_kedip": kedip,
                    "skor_rppg": round(skor_rppg, 3),
                    "ambang_rppg": args.ambang_rppg,
                    "keputusan": keputusan,
                })
                riwayat.append((f"{skenario_uji}: {keputusan}", diterima))
                if args.debug and sampel_fitur_uji:
                    kunci = sampel_fitur_uji[0].keys()
                    median = {k: round(float(np.median(
                        [f[k] for f in sampel_fitur_uji])), 3) for k in kunci}
                    print(f"[debug {skenario_uji}] {median}")
                print(f"[{skenario_uji}] tekstur {skor_t_uji:.2f} "
                      f"(ambang {ambang_tekstur:.2f}), gerak {skor_g:.2f} "
                      f"(ambang {args.ambang_gerak:.2f}), kedip {kedip}x, "
                      f"rPPG {skor_rppg:.2f} (ambang {args.ambang_rppg:.2f}), identitas "
                      f"{skor_i_uji:.3f} (ambang "
                      f"{args.ambang_identitas:.3f}) -> {keputusan} "
                      f"tercatat di {path}")
                mode = "pantau"
                pelacak.reset(); pelacak_kedip.reset(); pelacak_rppg.reset()

        diterima = bool(kotak) and skor_t >= ambang_tekstur \
            and skor_g >= args.ambang_gerak \
            and (embedding_terdaftar is None
                 or skor_i >= args.ambang_identitas)
        if mode == "kalibrasi":
            status, warna = "KALIBRASI", KUNING
        elif mode == "uji":
            status, warna = f"UJI: {skenario_uji}", KUNING
        elif not kotak:
            status, warna = "WAJAH TIDAK TERDETEKSI", TEKS_REDUP
        else:
            status = "DITERIMA" if diterima else "DITOLAK"
            warna = HIJAU if diterima else MERAH

        kanvas = gambar_tampilan(
            frame, kotak, peta, skor_t, ambang_tekstur, skor_g,
            args.ambang_gerak, skor_i, args.ambang_identitas, status,
            warna, progres, riwayat,
            pelacak.citra_akumulasi(), fps)
        cv2.imshow("Demo Anti-Spoofing Empat Lapis", kanvas)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("k"):
            mode, mulai_mode = "kalibrasi", sekarang
            sampel_kalibrasi, sampel_embedding = [], []
        elif tombol < 128 and chr(tombol) in SKENARIO:
            mode, mulai_mode = "uji", sekarang
            skenario_uji = SKENARIO[chr(tombol)]
            sampel_tekstur_uji, sampel_fitur_uji = [], []
            sampel_identitas_uji = []
            pelacak.reset(); pelacak_kedip.reset(); pelacak_rppg.reset()
        elif tombol == ord("s"):
            os.makedirs("hasil", exist_ok=True)
            nama = time.strftime("hasil/screenshot_%Y%m%d_%H%M%S.png")
            cv2.imwrite(nama, kanvas)
            print("Screenshot tersimpan:", nama)

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
