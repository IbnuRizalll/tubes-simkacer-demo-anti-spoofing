#!/usr/bin/env python3
"""Demo deteksi serangan presentasi wajah (face anti-spoofing) dua lapis.

Tugas Besar Sistem Keamanan Cerdas — Bab IV Improvement.
Kelompok: Ibnu Rizal Mutaqim (2311102067), Rizky Perlinta Sembiring
(2311102061), Ahmad Titana Nanda Pramudya (2311102042), Jeky Sebayang
(103112430160). S1 Teknik Informatika, Telkom University Purwokerto.

Cara kerja (implementasi sederhana yang terinspirasi dua paper yang
direview kelompok, bukan reimplementasi penuh papernya):

Lapis 1 - Tekstur patch (gagasan PatchNet, CVPR 2022):
    Crop wajah dibagi menjadi patch 4x4. Tiap patch dihitung entropi
    histogram LBP dan variansi Laplacian-nya, lalu diambil mediannya.
    Kulit wajah asli punya tekstur mikro yang kaya; permukaan foto
    cetak dan layar telepon cenderung lebih rata atau berpola teratur,
    sehingga skor teksturnya berbeda.

Lapis 2 - Gerak temporal (gagasan TSS, Pattern Recognition Letters 2022):
    Selama jendela evaluasi, perubahan isi ROI wajah antar frame dan
    pergeseran pusat wajah diakumulasi. Wajah asli menghasilkan gerak
    mikro dan kedipan; foto cetak yang dipegang diam hampir tidak
    menghasilkan perubahan selain noise kamera.

Keputusan DITERIMA hanya jika kedua lapis lolos. Hasil tiap percobaan
dicatat ke hasil/pencatatan.csv untuk dihitung APCER/BPCER-nya dengan
hitung_metrik.py.

Tombol saat jendela demo aktif:
    k   kalibrasi ambang tekstur dari wajah asli (hadapkan wajah asli,
        tekan k, tahan 3 detik)
    1   mulai percobaan skenario wajah asli
    2   mulai percobaan skenario foto cetak
    3   mulai percobaan skenario replay layar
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
DURASI_UJI = 4.0        # detik jendela evaluasi tiap percobaan
DURASI_KALIBRASI = 3.0  # detik pengambilan baseline wajah asli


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


def skor_tekstur_patch(wajah_gray, grid=4):
    """Skor tekstur median antar patch. Makin tinggi makin kaya teksturnya."""
    h, w = wajah_gray.shape
    ph, pw = h // grid, w // grid
    if ph < 8 or pw < 8:
        return 0.0
    skor = []
    for r in range(grid):
        for c in range(grid):
            patch = wajah_gray[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            e = entropi(histogram_lbp(patch))               # 0..8 bit
            tajam = cv2.Laplacian(patch, cv2.CV_64F).var()  # ketajaman lokal
            skor.append(e + min(np.log1p(tajam) / 4.0, 2.0))
    return float(np.median(skor))


# ---------------------------------------------------------------- lapis 2
class PelacakGerak:
    """Akumulasi perubahan ROI wajah dan pergeseran pusat wajah."""

    def __init__(self, jendela_detik=DURASI_UJI):
        self.jendela = jendela_detik
        self.riwayat = deque()  # (waktu, diff_roi, pusat)
        self.roi_sebelumnya = None

    def reset(self):
        self.riwayat.clear()
        self.roi_sebelumnya = None

    def perbarui(self, wajah_gray, pusat):
        roi = cv2.resize(wajah_gray, (64, 64)).astype(np.float32)
        diff = 0.0
        if self.roi_sebelumnya is not None:
            diff = float(np.abs(roi - self.roi_sebelumnya).mean())
        self.roi_sebelumnya = roi
        sekarang = time.time()
        self.riwayat.append((sekarang, diff, pusat))
        while self.riwayat and sekarang - self.riwayat[0][0] > self.jendela:
            self.riwayat.popleft()

    def skor(self):
        """Skor gerak: rata-rata perubahan ROI + simpangan pusat wajah."""
        if len(self.riwayat) < 5:
            return 0.0
        diffs = np.array([d for _, d, _ in self.riwayat])
        pusat = np.array([p for _, _, p in self.riwayat], dtype=np.float64)
        geser = float(np.sqrt((pusat.std(axis=0) ** 2).sum()))
        return float(diffs.mean() + geser / 10.0)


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
    ap = argparse.ArgumentParser(description="Demo anti-spoofing dua lapis")
    ap.add_argument("--nama", default="subjek", help="nama subjek uji")
    ap.add_argument("--kamera", type=int, default=0, help="indeks kamera")
    ap.add_argument("--ambang-tekstur", type=float, default=5.2,
                    help="ambang awal skor tekstur (kalibrasi dengan tombol k)")
    ap.add_argument("--ambang-gerak", type=float, default=1.2,
                    help="ambang skor gerak temporal")
    args = ap.parse_args()

    detektor = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    kamera = cv2.VideoCapture(args.kamera)
    if not kamera.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Coba --kamera 1.")

    ambang_tekstur = args.ambang_tekstur
    pelacak = PelacakGerak()
    mode = "pantau"           # pantau | kalibrasi | uji
    skenario_uji = None
    mulai_mode = 0.0
    sampel_kalibrasi = []
    sampel_tekstur_uji = []

    print("Demo berjalan. k=kalibrasi, 1/2/3=percobaan, s=screenshot, q=keluar")
    while True:
        ok, frame = kamera.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        wajah = detektor.detectMultiScale(gray, 1.1, 5, minSize=(90, 90))

        skor_t, skor_g, kotak = 0.0, 0.0, None
        if len(wajah):
            x, y, w, h = max(wajah, key=lambda b: b[2] * b[3])
            kotak = (x, y, w, h)
            crop = gray[y:y + h, x:x + w]
            skor_t = skor_tekstur_patch(crop)
            pelacak.perbarui(crop, (x + w / 2, y + h / 2))
            skor_g = pelacak.skor()

        sekarang = time.time()
        if mode == "kalibrasi" and kotak:
            sampel_kalibrasi.append(skor_t)
            if sekarang - mulai_mode >= DURASI_KALIBRASI and sampel_kalibrasi:
                baseline = float(np.median(sampel_kalibrasi))
                ambang_tekstur = baseline * 0.82
                print(f"Kalibrasi selesai. Baseline tekstur wajah asli "
                      f"{baseline:.2f}, ambang dipasang {ambang_tekstur:.2f}.")
                mode = "pantau"
        elif mode == "uji":
            if kotak:
                sampel_tekstur_uji.append(skor_t)
            if sekarang - mulai_mode >= DURASI_UJI:
                skor_t_uji = (float(np.median(sampel_tekstur_uji))
                              if sampel_tekstur_uji else 0.0)
                lolos_t = skor_t_uji >= ambang_tekstur
                lolos_g = skor_g >= args.ambang_gerak
                keputusan = "DITERIMA" if (lolos_t and lolos_g) else "DITOLAK"
                path = catat_hasil({
                    "waktu": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "subjek": args.nama,
                    "skenario": skenario_uji,
                    "skor_tekstur": round(skor_t_uji, 3),
                    "ambang_tekstur": round(ambang_tekstur, 3),
                    "skor_gerak": round(skor_g, 3),
                    "ambang_gerak": args.ambang_gerak,
                    "keputusan": keputusan,
                })
                print(f"[{skenario_uji}] tekstur {skor_t_uji:.2f} "
                      f"(ambang {ambang_tekstur:.2f}), gerak {skor_g:.2f} "
                      f"(ambang {args.ambang_gerak:.2f}) -> {keputusan} "
                      f"tercatat di {path}")
                mode = "pantau"
                pelacak.reset()

        # ------------------------------------------------ tampilan
        lolos_t = skor_t >= ambang_tekstur
        lolos_g = skor_g >= args.ambang_gerak
        diterima = bool(kotak) and lolos_t and lolos_g
        warna = (0, 180, 0) if diterima else (0, 0, 220)
        if kotak:
            x, y, w, h = kotak
            cv2.rectangle(frame, (x, y), (x + w, y + h), warna, 2)
        status = "DITERIMA" if diterima else "DITOLAK"
        if mode == "kalibrasi":
            status = "KALIBRASI: hadapkan wajah asli..."
        elif mode == "uji":
            sisa = max(0.0, DURASI_UJI - (sekarang - mulai_mode))
            status = f"UJI {skenario_uji}: {sisa:.1f} detik"
        cv2.putText(frame, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, warna, 2)
        cv2.putText(frame,
                    f"Lapis 1 tekstur : {skor_t:.2f} / ambang "
                    f"{ambang_tekstur:.2f} {'LOLOS' if lolos_t else 'GAGAL'}",
                    (16, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame,
                    f"Lapis 2 gerak   : {skor_g:.2f} / ambang "
                    f"{args.ambang_gerak:.2f} {'LOLOS' if lolos_g else 'GAGAL'}",
                    (16, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, "k kalibrasi | 1 asli 2 foto 3 replay | s foto | q keluar",
                    (16, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)
        cv2.imshow("Demo Anti-Spoofing Dua Lapis", frame)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("k"):
            mode, mulai_mode, sampel_kalibrasi = "kalibrasi", sekarang, []
        elif tombol < 128 and chr(tombol) in SKENARIO:
            mode, mulai_mode = "uji", sekarang
            skenario_uji = SKENARIO[chr(tombol)]
            sampel_tekstur_uji = []
            pelacak.reset()
        elif tombol == ord("s"):
            os.makedirs("hasil", exist_ok=True)
            nama = time.strftime("hasil/screenshot_%Y%m%d_%H%M%S.png")
            cv2.imwrite(nama, frame)
            print("Screenshot tersimpan:", nama)

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
