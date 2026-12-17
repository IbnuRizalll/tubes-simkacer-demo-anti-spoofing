# Demo Anti-Spoofing Dua Lapis — Tugas Besar Sistem Keamanan Cerdas

Demo Bab IV (Improvement) Tugas Besar Sistem Keamanan Cerdas, S1 Teknik
Informatika, Telkom University Purwokerto.

Kelompok: Ibnu Rizal Mutaqim (2311102067), Rizky Perlinta Sembiring
(2311102061), Ahmad Titana Nanda Pramudya (2311102042), Jeky Sebayang
(103112430160).

## Latar belakang

Kelompok mereview 8 paper face anti-spoofing (2022–2024), di antaranya
PatchNet (CVPR 2022) yang mengenali serangan dari tekstur patch wajah,
dan TSS (Pattern Recognition Letters 2022) yang memanfaatkan informasi
temporal antar frame. Demo ini menggabungkan gagasan keduanya dalam
implementasi sederhana yang berjalan langsung di webcam laptop, lalu
dievaluasi dengan metrik standar PAD ISO/IEC 30107-3, yaitu APCER dan
BPCER. Implementasi ini bukan reimplementasi penuh kedua paper, melainkan
pendekatan praktis berskala demo: fitur tekstur klasik dan gerak temporal
sederhana, tanpa pelatihan model deep learning.

## Cara kerja

**Lapis 1 — Tekstur patch berwarna (gagasan PatchNet).** Crop wajah
dibagi menjadi patch 4x4 tanpa distorsi. Tiap patch dihitung entropi
histogram LBP pada kanal Y, Cb, Cr dan variansi Laplacian-nya, lalu
diambil mediannya, lalu ditambah suku saturasi warna dan ketajaman
Laplacian. Pada data kalibrasi kelompok, saturasi wajah asli sekitar 100
berbanding 66-74 pada foto dan 42-70 pada replay layar, karena medium
cetak dan layar memantulkan warna lebih pucat daripada kulit asli.
Grid patch digambar langsung di atas wajah pada tampilan.

**Lapis 2 — Gerak temporal (gagasan TSS).** Selama jendela evaluasi
4 detik, ROI wajah disejajarkan terhadap pusat kotak wajah dan
diakumulasi menjadi citra rata-rata temporal (ditampilkan sebagai
pratinjau di panel), sedangkan skor gerak dihitung dari perubahan isi
ROI setelah penjajaran korelasi fase antar frame, sehingga goyangan
tangan tidak terhitung sebagai gerak wajah. Wajah asli menghasilkan gerak mikro
dan kedipan; foto cetak yang dipegang diam hampir tidak menghasilkan
perubahan selain noise kamera.

Keputusan **DITERIMA** hanya jika ketiga lapis lolos ambangnya: tekstur,
gerak, dan identitas wajah (embedding SFace yang didaftarkan saat
kalibrasi, ambang cosine similarity 0,363 rekomendasi OpenCV Zoo).
Wajah asli orang lain ditolak lapis identitas. Skor ketiga
lapis ditampilkan langsung di layar agar perilaku sistem bisa diamati
saat presentasi.

## Cara menjalankan

```bash
pip install -r requirements.txt
python demo_anti_spoofing.py --nama Ibnu
```

Tombol saat jendela demo aktif:

| Tombol | Fungsi |
|---|---|
| `k` | Kalibrasi ambang tekstur dari wajah asli (tahan 3 detik) |
| `1` | Percobaan skenario wajah asli |
| `2` | Percobaan skenario foto cetak |
| `3` | Percobaan skenario replay layar |
| `s` | Simpan screenshot ke folder `hasil/` |
| `q` | Keluar |

Kalibrasi (`k`) penting dilakukan di ruangan dan pencahayaan yang sama
dengan saat pengujian, karena skor tekstur dipengaruhi cahaya dan kamera.

## Protokol pengujian

1. Siapkan foto cetak wajah tiap anggota dan video wajah tiap anggota di
   telepon untuk skenario replay.
2. Kalibrasi ambang tekstur dengan wajah asli (`k`).
3. Tiap anggota menjalankan 3 skenario (wajah asli, foto cetak, replay
   layar), masing-masing minimal 5 kali percobaan, dengan `--nama`
   sesuai subjeknya.
4. Selama jendela uji 4 detik, subjek berperilaku wajar: wajah asli
   menatap kamera dan berkedip alami; foto cetak dipegang diam di depan
   kamera; video replay diputar memenuhi bingkai wajah.
5. Ambil screenshot tiap skenario (`s`) untuk dokumentasi laporan.
6. Hitung metrik dari pencatatan otomatis:

```bash
python hitung_metrik.py
```

Hasil tiap percobaan tercatat otomatis di `hasil/pencatatan.csv`
(waktu, subjek, skenario, skor ketiga lapis, ambang, keputusan).

## Metrik

- **APCER** — proporsi serangan yang salah diterima sebagai wajah asli,
  dihitung per jenis serangan dan gabungan.
- **BPCER** — proporsi wajah asli yang salah ditolak.

Keduanya mengikuti ISO/IEC 30107-3. Makin kecil keduanya, makin baik.

## Keterbatasan yang diakui

- Ambang tekstur sensitif terhadap pencahayaan dan kualitas kamera,
  sehingga wajib kalibrasi di lokasi pengujian.
- Foto cetak yang sengaja digoyang dapat menghasilkan skor gerak,
  sehingga lapis gerak saja tidak cukup; penahannya adalah lapis tekstur.
- Deteksi wajah memakai YuNet (OpenCV Zoo, model disertakan di
  folder `models/`), yang dapat gagal pada sudut wajah sangat miring
  atau cahaya sangat rendah. Haar cascade tidak dipakai karena
  dihapus pada OpenCV 5.
- Jumlah subjek dan percobaan berskala demo kelas, bukan evaluasi
  berskala dataset seperti pada paper yang direview.

## Struktur berkas

- `demo_anti_spoofing.py` — aplikasi demo webcam tiga lapis beserta panel skornya.
- `PANDUAN.md` — penjelasan cara kerja, panduan instalasi, kalibrasi, protokol pengujian, dan diskusi rancangan.
- `REFERENSI.md` — referensi cara kerja dan tampilan, beserta batas penyederhanaannya.
- `docs/diagram_alur.png` — diagram alur sistem untuk laporan dan presentasi.
- `hitung_metrik.py` — penghitung APCER/BPCER dari pencatatan.
- `requirements.txt` — dependensi (`opencv-python`, `numpy`).
- `hasil/` — pencatatan percobaan dan screenshot (dibuat saat demo jalan).
