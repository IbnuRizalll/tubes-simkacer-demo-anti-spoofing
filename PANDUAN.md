# Penjelasan dan Panduan Demo Anti-Spoofing Dua Lapis

Dokumen ini untuk anggota kelompok: penjelasan cara kerja demo untuk
dipahami dan dipresentasikan, plus panduan menjalankan pengujian sampai
hasilnya siap masuk Bab IV laporan.

## 1. Demo ini apa

Demo ini adalah implementasi Improvement kelompok: deteksi serangan
presentasi wajah (*presentation attack*) tiga lapis yang berjalan langsung
di webcam laptop. Sistem memutuskan wajah di depan kamera **DITERIMA**
sebagai wajah asli atau **DITOLAK** sebagai serangan, berdasarkan dua
pemeriksaan yang harus sama-sama lolos:

- **Lapis 1, tekstur patch** — memeriksa permukaan wajah.
- **Lapis 2, gerak temporal** — memeriksa perubahan wajah selama
  4 detik.

Dua lapis anti-spoofing ini menggabungkan gagasan dua paper yang direview kelompok, ditambah lapis ketiga pengenalan identitas:
PatchNet (paper 1) dan TSS (paper 2). Rujukan lengkap dan batas
penyederhanaannya ada di [REFERENSI.md](REFERENSI.md), diagram alurnya
di [docs/diagram_alur.png](docs/diagram_alur.png).

## 2. Cara kerja

### 2.1 Deteksi wajah

Setiap frame webcam diproses model YuNet (OpenCV Zoo, berkasnya ada di
folder `models/`) untuk menemukan kotak wajah. Kotak terbesar yang
diambil, lalu isinya dipotong (*crop*) menjadi ROI wajah. Semua
pemeriksaan berikutnya bekerja pada crop ini, bukan seluruh frame,
supaya latar ruangan tidak ikut dinilai.

### 2.2 Lapis 1: tekstur patch (gagasan PatchNet)

PatchNet menunjukkan bahwa karakteristik medium presentasi terekam pada
potongan kecil wajah: kulit asli, kertas cetak, dan layar telepon
memantulkan cahaya dan menyimpan tekstur mikro yang berbeda. Demo ini
mengambil gagasan itu dalam bentuk fitur klasik:

1. Crop wajah dibagi menjadi patch 4x4 tanpa distorsi. Grid-nya
   digambar di atas wajah pada tampilan.
2. Tiap patch diubah ke ruang warna YCbCr, lalu dihitung entropi
   histogram LBP (*Local Binary Pattern*) pada kanal Y, Cb, dan Cr.
   LBP mengodekan pola tekstur lokal; entropinya tinggi bila pola
   teksturnya beragam. Kanal warna ikut dihitung karena gamut warna
   medium cetak dan layar lebih terbatas daripada kulit asli
   (Boulkenafet dkk.).
3. Ditambah ketajaman lokal dari variansi Laplacian kanal Y.
4. Skor tekstur adalah **median** skor seluruh patch, supaya satu patch
   yang kebetulan berisi mata atau bayangan tidak mendominasi.
5. Skor itu ditambah suku **saturasi warna** dan **ketajaman**
   (variansi Laplacian). Alasannya dari data kalibrasi 17 Desember
   2026: saturasi rata-rata wajah asli sekitar 100 berbanding
   66-74 pada foto dan 42-70 pada replay layar pada dua sesi
   kalibrasi. Medium cetak dan layar memantulkan warna lebih pucat
   daripada kulit asli, jadi suku saturasi berbobot paling besar;
   suku ketajaman Laplacian berbobot kecil karena foto yang
   didekatkan ke kamera bisa setajam wajah asli. Penalti moire FFT yang sempat
   dicoba dibuang karena pada webcam nyata penaltinya sama besar
   (sekitar 3,6) untuk wajah asli maupun serangan.

Wajah asli menghasilkan skor tekstur tinggi, foto dan replay layar
lebih rendah. Skor dibandingkan dengan ambang hasil kalibrasi
(lihat 3.3), ambang awalnya 7,6.

### 2.3 Lapis 2: gerak temporal (gagasan TSS)

TSS mengakumulasi frame video yang sudah disejajarkan menjadi satu
citra yang mengodekan penampilan dan dinamika temporal. Demo ini
mengambil gagasan akumulasinya:

1. ROI wajah tiap frame diubah ke ukuran tetap 96x96 dan dihaluskan
   untuk menekan noise kamera.
2. ROI antar frame disejajarkan dengan korelasi fase sebelum
   selisihnya dihitung, sehingga goyangan tangan yang menggeser
   seluruh foto tidak terhitung sebagai gerak wajah.
3. ROI diakumulasi menjadi citra rata-rata berjalan, ditampilkan
   sebagai pratinjau **Akumulasi TSS** di panel.
4. Skor gerak adalah rata-rata perubahan isi ROI setelah penjajaran
   selama jendela evaluasi 4 detik, dengan ambang awal 0,35.

Wajah asli menghasilkan gerak mikro, kedipan, dan perubahan ekspresi
kecil, sehingga skor geraknya tinggi. Foto cetak yang dipegang diam
hampir tidak menghasilkan perubahan selain noise kamera.

### 2.4 Keputusan

**DITERIMA** hanya jika skor tekstur dan skor gerak sama-sama mencapai
ambangnya. Satu lapis gagal saja, keputusan **DITOLAK**. Penggabungan
tekstur statis dan gerak temporal ini mengikuti temuan LBP-TOP bahwa
informasi ruang dan waktu bersama lebih kuat daripada salah satunya.

Warna kotak wajah dan status mengikuti keputusan: hijau diterima,
merah ditolak, kuning saat kalibrasi atau jendela uji berjalan. Panel
kanan menampilkan bar skor tiap lapis dengan penanda ambang berwarna
kuning, status LOLOS/GAGAL, bilah progres jendela uji, pratinjau
akumulasi temporal, riwayat keputusan terakhir, dan FPS.

## 3. Panduan menjalankan

### 3.1 Instalasi (Windows)

```powershell
git clone https://github.com/IbnuRizalll/tubes-simkacer-demo-anti-spoofing.git
cd tubes-simkacer-demo-anti-spoofing
pip install -r requirements.txt
python demo_anti_spoofing.py --nama Ibnu
```

Ganti `--nama` dengan nama subjek yang sedang diuji. Bila memakai
virtual environment, panggil python-nya dengan path relatif dan tanda
`&`, misalnya `& ".\.venv\Scripts\python.exe" demo_anti_spoofing.py --nama Ibnu`.
Path absolut yang mengandung spasi wajib diapit tanda kutip di
PowerShell. Bila kamera tidak terbuka, coba `--kamera 1`.

Catatan versi: demo jalan di OpenCV 4.8 sampai 5.x. Deteksi wajah
memakai YuNet karena Haar cascade (`CascadeClassifier`) dihapus pada
OpenCV 5.

### 3.2 Tombol

| Tombol | Fungsi |
|---|---|
| `k` | Kalibrasi ambang tekstur dari wajah asli (3 detik) |
| `1` | Percobaan skenario wajah asli |
| `2` | Percobaan skenario foto cetak |
| `3` | Percobaan skenario replay layar |
| `s` | Simpan screenshot tampilan ke folder `hasil/` |
| `q` | Keluar |

### 3.3 Kalibrasi (wajib sebelum pengujian)

Skor tekstur dipengaruhi pencahayaan ruangan dan kamera, jadi ambang
tidak boleh memakai angka bawaan begitu saja.

1. Duduk di posisi dan pencahayaan yang sama dengan saat pengujian.
2. Hadapkan wajah ke kamera sampai kotak wajah muncul dan status
   terbaca.
3. Tekan `k`, tahan wajah tetap di depan kamera 3 detik.
4. Ambang tekstur terpasang otomatis sebesar 90% dari baseline wajah
   asli. Nilai baseline dan ambangnya tercetak di terminal.

Kalibrasi ulang bila ruangan, posisi duduk, atau pencahayaan berubah,
dan untuk tiap subjek uji.

### 3.4 Protokol pengujian kelompok

Siapkan untuk tiap anggota: foto cetak wajahnya dan video wajahnya di
telepon. Pengujian dilakukan di ruangan dan pencahayaan yang sama untuk
semua subjek.

1. Jalankan demo dengan `--nama` subjek.
2. Kalibrasi (`k`) dengan wajah asli subjek.
3. Skenario wajah asli: tekan `1`, subjek menatap kamera dan berperilaku
   wajar selama jendela uji 4 detik. Ulangi minimal 5 kali.
4. Skenario foto cetak: tekan `2`, foto cetak dipegang diam di depan
   kamera menggantikan wajah, jaraknya kira-kira sama dengan posisi
   wajah asli. Ulangi minimal 5 kali.
5. Skenario replay layar: tekan `3`, video wajah diputar di telepon
   memenuhi bingkai, telepon dipegang diam di depan kamera. Ulangi
   minimal 5 kali.
6. Ambil screenshot tiap skenario dengan tombol `s` untuk dokumentasi
   laporan.
7. Ganti subjek, ulangi dari langkah 1.

Tiap percobaan tercatat otomatis ke `hasil/pencatatan.csv`: waktu,
subjek, skenario, skor tekstur, ambang tekstur, skor gerak, ambang
gerak, dan keputusan. Jangan mengubah isi CSV secara manual; hasil apa
adanya yang dilaporkan, termasuk percobaan yang gagal.

### 3.5 Menghitung APCER dan BPCER

```powershell
python hitung_metrik.py
```

Keluarannya: jumlah percobaan per skenario, **APCER** per jenis
serangan dan gabungan (proporsi serangan yang salah diterima), serta
**BPCER** (proporsi wajah asli yang salah ditolak), mengikuti
ISO/IEC 30107-3. Angka inilah yang masuk tabel hasil Bab IV, disertai
diagram alur, screenshot tiga skenario, dan pembahasan keterbatasan.

## 4. Membaca hasil dan keterbatasan

- Skor tekstur wajah asli pada uji awal di laptop Ibnu (16 Desember
  2026, malam, pencahayaan kamar) adalah 6,27 terhadap ambang awal
  5,20. Angka ini hanya contoh satu subjek satu ruangan, bukan hasil
  pengujian kelompok.
- Foto yang dipegang tangan tetap dapat lolos lapis gerak karena
  goyangan menyisakan perubahan setelah penjajaran; penahannya adalah
  lapis tekstur. Ini keterbatasan yang
  diakui di laporan, bukan disembunyikan.
- Ambang tekstur sensitif terhadap cahaya. Ruangan yang berubah terang
  atau gelap di tengah pengujian mengharuskan kalibrasi ulang.
- Jumlah subjek dan percobaan berskala demo kelas. Hasilnya tidak
  sebanding dengan angka paper yang diuji pada dataset benchmark
  ribuan citra, dan memang tidak diklaim demikian.
- Cakupan serangan demo adalah serangan 2D: foto cetak dan replay
  video. Serangan topeng (3D) tidak diuji karena topeng yang baik
  meniru tekstur dan bentuk wajah asli, sehingga satu kamera RGB
  tidak cukup; paper Suppress and Rebalance menanganinya dengan
  modalitas tambahan depth dan inframerah. Ini batas cakupan yang
  dinyatakan apa adanya, bukan kegagalan yang disembunyikan.

## 5. Diskusi rancangan

- **Alasan tiga lapis.** Tiap lapis menutup kelemahan lapis lain.
  Lapis identitas (SFace) menjawab "wajah siapa": kalibrasi sekaligus
  mendaftarkan embedding wajah subjek, dan wajah asli orang lain
  ditolak karena kemiripan cosine-nya di bawah ambang 0,363
  (rekomendasi OpenCV Zoo), walaupun lolos dua lapis anti-spoofing.
  Lapis ini di luar cakupan anti-spoofing murni dan menunjukkan
  penggabungan anti-spoofing dengan pengenalan wajah pada sistem
  nyata.
  Tekstur saja dapat dikelabui cetakan berkualitas tinggi; gerak saja
  dapat dikelabui video replay dan foto yang digoyang. Penggabungan
  informasi ruang dan waktu juga merupakan temuan LBP-TOP.
- **Alasan tanpa pelatihan model deep learning.** Improvement
  dirancang sebagai usulan pengembangan yang dianalisis dengan data
  primer kelompok. Fitur klasik dan ambang terkalibrasi membuat sistem
  dapat dijalankan langsung, dijelaskan langkahnya, dan dievaluasi
  dengan APCER/BPCER pada data rekaman sendiri. Pelatihan CNN
  membutuhkan dataset besar dan hasilnya tidak terverifikasi dalam
  waktu pengerjaan.
- **Alasan ambang dikalibrasi.** Skor tekstur bergantung pada kamera
  dan pencahayaan. Kalibrasi dari wajah asli di lokasi yang sama
  membuat ambang menyesuaikan kondisi pengujian, sejalan dengan
  penentuan ambang pada data pengembangan dalam literatur PAD.
- **Kelemahan utama.** Sensitivitas cahaya, foto yang digoyang untuk
  lapis gerak, dan skala pengujian yang kecil. Ketiganya dibahas pada
  Bab IV beserta arah pengembangannya, misalnya tantangan gerak acak
  (*challenge-response*) dan fitur warna yang lebih kaya.
- **Cakupan serangan.** Risiko serangan presentasi meliputi foto,
  video, dan topeng. Topeng merupakan serangan 3D yang meniru bentuk
  dan tekstur wajah asli, sehingga satu webcam RGB tidak memiliki
  informasi kedalaman untuk membedakannya secara andal; itulah alasan
  paper Suppress and Rebalance memakai depth dan inframerah. Sistem
  ini dibatasi pada serangan 2D yang paling umum dan dapat diuji
  dengan data primer sendiri, dan batas tersebut dinyatakan sebagai
  arah pengembangan.
