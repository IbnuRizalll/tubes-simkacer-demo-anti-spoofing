#!/usr/bin/env python3
"""Hitung APCER dan BPCER dari hasil/pencatatan.csv.

APCER (Attack Presentation Classification Error Rate):
    proporsi serangan yang salah diterima sebagai wajah asli.
    Dihitung per jenis serangan dan gabungan.
BPCER (Bona Fide Presentation Classification Error Rate):
    proporsi wajah asli yang salah ditolak.
Kedua metrik mengikuti ISO/IEC 30107-3, standar yang sama dengan yang
dipakai paper-paper face anti-spoofing yang direview kelompok.

Contoh: python hitung_metrik.py
"""

import csv
import os
import sys
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join("hasil", "pencatatan.csv")


def main():
    if not os.path.exists(PATH):
        raise SystemExit(f"Berkas {PATH} belum ada. Jalankan demo dulu.")
    with open(PATH, newline="", encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    if not baris:
        raise SystemExit("Pencatatan masih kosong.")

    total = defaultdict(int)
    diterima = defaultdict(int)
    for b in baris:
        total[b["skenario"]] += 1
        if b["keputusan"] == "DITERIMA":
            diterima[b["skenario"]] += 1

    print(f"Total percobaan: {len(baris)}\n")
    print(f"{'Skenario':<16}{'Percobaan':>10}{'Diterima':>10}{'Ditolak':>9}")
    for skenario in ("wajah_asli", "foto_cetak", "replay_layar"):
        if total[skenario]:
            print(f"{skenario:<16}{total[skenario]:>10}"
                  f"{diterima[skenario]:>10}"
                  f"{total[skenario] - diterima[skenario]:>9}")

    print()
    serangan = [s for s in ("foto_cetak", "replay_layar") if total[s]]
    for s in serangan:
        print(f"APCER {s:<14}: {diterima[s]}/{total[s]} "
              f"= {diterima[s] / total[s] * 100:.1f}%")
    if serangan:
        tot_s = sum(total[s] for s in serangan)
        tot_d = sum(diterima[s] for s in serangan)
        print(f"APCER gabungan      : {tot_d}/{tot_s} = {tot_d / tot_s * 100:.1f}%")
    if total["wajah_asli"]:
        ditolak_asli = total["wajah_asli"] - diterima["wajah_asli"]
        print(f"BPCER wajah asli    : {ditolak_asli}/{total['wajah_asli']} "
              f"= {ditolak_asli / total['wajah_asli'] * 100:.1f}%")


if __name__ == "__main__":
    main()
