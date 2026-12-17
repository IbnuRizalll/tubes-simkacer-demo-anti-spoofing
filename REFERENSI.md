# Referensi Rancangan Demo

Demo ini dirancang dari referensi berikut. Kolom terakhir menjelaskan
bagian mana yang diambil ke implementasi kelompok, supaya jelas batas
antara gagasan paper dan penyederhanaan demo.

## Cara kerja

| Referensi | Gagasan utama | Yang diambil ke demo |
|---|---|---|
| Wang, Lu, Yang & Lai (2022), *PatchNet: A Simple Face Anti-Spoofing Framework via Fine-Grained Patch Recognition*, CVPR 2022, arXiv:2203.14325 | Anti-spoofing dirumuskan sebagai pengenalan tipe patch: patch dipotong dari wajah tanpa distorsi, dan karakteristik lokal medium presentasi (perangkat penangkap + bahan penyaji, mis. kertas cetak atau layar) terekam pada patch tersebut. | Wajah dibagi patch 4x4 tanpa mengubah aspek; skor tekstur dihitung per patch lalu diambil mediannya. Grid patch juga digambar di atas wajah pada tampilan. |
| Muhammad, Yu & Komulainen (2022), *Self-supervised 2D face presentation attack detection via temporal sequence sampling*, Pattern Recognition Letters 156, 15–22, DOI 10.1016/j.patrec.2022.03.001 | TSS menghilangkan gerak afin antar frame lalu mengakumulasi frame klip video menjadi satu citra RGB yang mengodekan penampilan dan dinamika temporal, termasuk tanda noise dan efek moiré medium serangan. | ROI wajah disejajarkan antar frame dengan korelasi fase dan diakumulasi menjadi citra rata-rata temporal yang ditampilkan di panel; skor gerak dihitung dari perubahan ROI setelah penjajaran selama jendela evaluasi. |
| Boulkenafet, Komulainen & Hadid (2015), *Face Anti-Spoofing Based on Color Texture Analysis*, arXiv:1511.06316 | Tekstur warna (LBP pada kanal luminansi dan krominansi YCbCr/HSV) membedakan wajah asli dan palsu lebih baik daripada grayscale, karena gamut warna medium cetak/layar terbatas dibanding kulit asli. | Skor tekstur patch dihitung dari entropi histogram LBP pada tiga kanal Y, Cb, Cr, bukan grayscale saja, ditambah suku saturasi HSV: pada data kalibrasi kelompok saturasi wajah asli 104,6 berbanding 47,8 pada foto dan 42,0 pada replay layar. |
| Wen, Han & Jain (2015), *Face Spoof Detection with Image Distortion Analysis*, IEEE Transactions on Information Forensics and Security 10(4), DOI 10.1109/TIFS.2015.2400395 | Serangan foto dan replay menimbulkan distorsi khas: pantulan spekular permukaan kertas/layar, keburaman, distorsi kromatisitas, dan keragaman warna yang terbatas akibat resolusi warna printer/layar. Empat fitur distorsi itu diklasifikasikan dengan SVM. | Suku ketajaman variansi Laplacian pada skor tekstur (keburaman medium serangan: 141 pada wajah asli berbanding sekitar 60 pada foto dan replay pada data kalibrasi kelompok) dan pembacaan fitur pantulan (glare) pada mode debug. |
| Kim dkk. (2022), *Face Biometric Spoof Detection Method Using a Remote Photoplethysmography Signal*, Sensors 22(8), 3070, DOI 10.3390/s22083070 | Sinyal rPPG, perubahan warna kulit halus mengikuti denyut jantung, diekstrak dari video RGB biasa; foto tidak memilikinya dan replay berkualitas tinggi pun sulit menirunya secara utuh. | Belum diimplementasikan; dicatat sebagai arah pengembangan lapis ketiga karena membutuhkan jendela pengamatan lebih panjang dan subjek relatif diam. |
| de Freitas Pereira dkk. (2012), *LBP-TOP based countermeasure against face spoofing attacks* | Deskriptor LBP dari tiga bidang ortogonal menggabungkan informasi ruang dan waktu dalam satu deskriptor tekstur; serangan foto dan video terdeteksi lebih baik daripada tekstur statis saja. | Pembenaran penggabungan lapis anti-spoofing: tekstur statis (ruang) dan gerak temporal (waktu) dipakai bersama. |
| Zhong dkk. (2021), *SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition*, IEEE Transactions on Image Processing 30, 2587-2598; model OpenCV Zoo `face_recognition_sface_2021dec_int8.onnx` | Embedding wajah 128 dimensi; dua wajah orang yang sama ber-cosine similarity tinggi. OpenCV Zoo merekomendasikan ambang cosine 0,363. | Lapis 3 identitas: kalibrasi mendaftarkan embedding median subjek, kemiripan wajah di depan kamera dibandingkan terhadap ambang 0,363. |
| ISO/IEC 30107-3 | Standar pengujian presentation attack detection: metrik APCER (serangan yang salah diterima) dan BPCER (wajah asli yang salah ditolak), dilaporkan per jenis serangan. | Protokol uji tiga skenario (wajah asli, foto cetak, replay layar) dan perhitungan APCER/BPCER di `hitung_metrik.py`. |

## Tampilan

Pola tampilan mengikuti demo liveness detection pada umumnya:

- Kotak wajah berkode warna dengan label status di atasnya: hijau untuk
  diterima (REAL), merah untuk ditolak (FAKE), kuning saat kalibrasi
  atau jendela uji berjalan.
- Panel samping berisi indikator skor tiap lapis terhadap ambangnya
  (bar skor dengan penanda ambang), status LOLOS/GAGAL per lapis,
  bilah progres jendela evaluasi, riwayat keputusan terakhir, dan FPS,
  supaya penguji dapat melihat alasan keputusan, bukan hanya hasilnya.
- Pratinjau kecil citra akumulasi temporal ROI sebagai bukti visual
  lapis gerak, meniru visualisasi citra hasil TSS pada papernya.
- Grid patch 4x4 digambar di atas wajah untuk menunjukkan pembagian
  patch lapis tekstur secara eksplisit saat presentasi.

## Batas penyederhanaan

Paper-paper di atas memakai jaringan saraf yang dilatih pada dataset
benchmark (OULU-NPU, CASIA-FASD, Replay-Attack, MSU-MFSD). Demo kelompok
sengaja memakai fitur klasik (LBP, Laplacian, perbedaan frame) dan ambang
yang dikalibrasi di lokasi, tanpa pelatihan model, agar dapat dijalankan
langsung di webcam laptop dan dijelaskan langkahnya saat presentasi.
Konsekuensinya, akurasi demo tidak sebanding dengan angka paper dan
sensitif terhadap pencahayaan; keterbatasan ini dibahas apa adanya di
Bab IV laporan.
