# Peta Tekanan Dinamis untuk Pengeboran *Infill*

Kode, data sintetis, dan skrip reproduksi untuk paper **"Peta Tekanan Dinamis Berbasis Fisika Reservoir dan *Machine Learning* untuk Pengeboran *Infill*"**. Paper ini disusun untuk Paper Competition IDEAS 2026 oleh tim **markisaP** (Nurafiq Ahmad, Faizal Fahreyzy, Laksamana Putra Yulistiono, Teknik Geofisika).

> **Penting.**
> - Seluruh data teknis di repositori ini **sintetis**, dibangkitkan dari simulator yang dijelaskan di paper. Tidak ada data lapangan nyata.
> - Seluruh angka biaya, durasi, dan distribusi adalah **asumsi**.
> - Hasil adalah bukti konsep, **bukan** rekomendasi operasi lapangan.

## Ringkasan gagasan

Di lapangan tua, tekanan pori sudah berubah akibat produksi (deplesi) dan injeksi (kenaikan tekanan). Peta tekanan dinamis menggabungkan tiga hal:

1. **Baseline Eaton** dari log sonik, yaitu tekanan awal.
2. **Superposisi difusi sumber garis** dari riwayat produksi dan injeksi, yaitu perubahan tekanan.
3. **Koreksi residual** *Random Forest* atau XGBoost yang dipelajari dari sumur tetangga.

Setiap sumur baru menambah data latih. Model diuji secara berurutan: sumur ke-*n* hanya diprediksi dari sumur 1 sampai *n*−1.

## Hasil utama (lapangan kontrol, 30 sumur uji)

| Model | MAE (SG) | Sumur ber-*kick* | NPT total (hari) | NPT seksi layak (hari) |
|---|---|---|---|---|
| Eaton statis | 0,057 | 10 | 50,0 | 24,5 |
| Fisika | 0,018 | 8 | 41,0 | 3,0 |
| RF hibrida | 0,011 | 0 | 39,0 | 7,0 |
| XGB hibrida | 0,011 | 2 | 40,0 | 6,0 |
| Oracle (acuan sempurna) | 0 | 0 | 41,0 | 0 |

**Batas penggunaan yang penting:** pada skenario patahan yang tidak dikenal model **dan** label tekanan yang jarang, model hibrida memunculkan indikator *kick* lebih banyak (RF 20, XGB 21 dari 30 sumur) daripada Eaton statis (14). Rincian ditulis ke `results/tabel/tabel_hasil_semua_skenario.csv` setelah `run_all.py` dijalankan, dan dibahas pada Gambar 5 paper.

**Ekonomi (asumsi):** sistem layak bila menghemat lebih dari sekitar **24 menit waktu rig per sumur**.

## Struktur repositori

```
config/parameter.toml        PARAMETER YANG BOLEH DIUBAH (dengan satuan dan rentang wajar)
src/ptd/konstanta_tetap.py   JANGAN DIUBAH: konstanta, geometri acuan, protokol evaluasi
src/ptd/fisika.py            Eaton, superposisi difusi, skenario eksponen dan patahan
src/ptd/model.py             Model Fisika dan hibrida RF/XGBoost, label jarang
src/ptd/keputusan.py         Aturan mud weight, indikator kick/loss/sticking, NPT
src/ptd/skenario.py          Evaluasi berurutan, learning curve, diagnosis loss
src/ptd/ekonomi.py           NPV, payback, titik impas, emisi
src/ptd/monte_carlo.py       Monte Carlo 10.000 realisasi
src/ptd/federasi.py          Simulasi federated learning tiga regional
src/ptd/visual/              Plot hasil model (dibangkitkan dari CSV hasil)
data/                        Data sintetis, kamus data, rencana pilot, matriks risiko
tests/                       Uji otomatis dan angka acuan paper
notebooks/demo.ipynb         Demo interaktif: ubah parameter, lihat dampaknya
```

Folder `results/` tidak disimpan di repositori. Folder ini dibuat oleh `run_all.py` dan berisi `tabel/` (tabel yang dikutip paper), `detail/` (prediksi per titik, hasil per sumur, Monte Carlo per iterasi), serta `gambar/` (plot hasil).

## Cara menjalankan

Kebutuhan: Python 3.13.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py                 # seluruh hasil (sekitar 20–40 menit, termasuk Monte Carlo)
python run_all.py --tanpa-mc      # lebih cepat, tanpa Monte Carlo
python run_all.py --gambar        # hanya buat ulang gambar dari CSV
python -m pytest -q               # uji otomatis
```

Bila konfigurasi sama dengan paper, `run_all.py` mencocokkan hasilnya dengan angka paper (`tests/acuan/`) dan menulis status ke `results/VERIFIKASI.txt`.

## Mengubah parameter

1. Ubah nilai di **`config/parameter.toml`**. Setiap baris berisi satuan dan rentang wajar. Contoh yang bisa diubah:
   - sifat reservoir dan bobot lapisan,
   - ketidaksempurnaan prior,
   - kedalaman casing, pita, margin, ECD, dan batas *overbalance*,
   - durasi NPT,
   - hiperparameter RF/XGBoost,
   - semua asumsi ekonomi dan rentang Monte Carlo,
   - posisi patahan.
2. Jalankan `python run_all.py`. Karena konfigurasi berbeda dari paper, lapangan sintetis dibangkitkan ulang dan hasil ditulis ke `results/eksperimen/` dengan label **bukan angka paper**.
3. Kembalikan ke nilai paper dengan `git checkout config/parameter.toml`.

**Jangan mengubah `src/ptd/konstanta_tetap.py`.** Berkas ini memuat:
- konstanta fisika,
- seed acak,
- geometri lapangan acuan,
- protokol evaluasi berurutan,
- daftar fitur yang menjamin tidak ada kebocoran data.

Uji `test_konstanta` akan gagal bila berkas ini berubah.

## Pemetaan paper ke berkas

Setelah `run_all.py` dijalankan, plot hasil berada di `results/gambar/` (PNG 300 dpi dan PDF). Gambar 1 (diagram arsitektur) merupakan ilustrasi konsep paper dan tidak dibuat dari kode ini.

| Di paper | Berkas | Fungsi pembuat (`src/ptd/visual/`) |
|---|---|---|
| Gambar 2 Profil sumur uji W40 | `gambar_04_profil_W40` | `gambar.py: g04_profil` |
| Gambar 3 Peta tekanan dinamis (produk akhir) | `gambar_05_peta_tekanan_dinamis` | `g05_peta_hasil` |
| Gambar 4 Hasil lapangan kontrol | `gambar_06_hasil_kontrol` | `g05_hasil` |
| Gambar 5 Uji ketahanan | `gambar_07_uji_ketahanan` | `g07_ketahanan` |
| Gambar 6 Keekonomian | `gambar_08_ekonomi` | `g08_ekonomi` |
| Gambar A.1 Lapangan sintetis | `gambar_02_lapangan_sintetis` | `g02_lapangan` |
| Gambar A.2 Perubahan tekanan acuan | `gambar_03_peta_perubahan_tekanan` | `g03_peta` |
| Gambar B.1 Evaluasi berurutan | `lampiran_01_evaluasi_berurutan` | `l01_berurutan` |
| Gambar B.2 Kurva belajar | `lampiran_08_kurva_belajar` | `g06_belajar` |
| Gambar C.1 CDF NPV | `lampiran_02_cdf_npv` | `l02_cdf` |
| Gambar C.2 Tornado Spearman | `lampiran_03_tornado_spearman` | `l03_tornado` |
| Gambar C.3 Sensitivitas NPT awal | `lampiran_07_sensitivitas_baseline_npt` | `l07_baseline` |
| Gambar D.1 Jadwal pilot | `lampiran_05_jadwal_pilot` | `l05_gantt` |
| Gambar E.1 Matriks risiko | `lampiran_06_matriks_risiko` | `l06_risiko` |
| Gambar F.1 Federated learning | `lampiran_04_federasi` | `l04_federasi` |
| Tabel hasil | `results/tabel/*.csv` | `run_all.py` |

## Keterbatasan

- Satu lapangan sintetis.
- Simulator dan prediktor berbagi keluarga persamaan.
- Desain casing tetap.
- Indikator kejadian bersifat deterministik.
- Patahan dimodelkan dengan sumber bayangan (bukan simulator reservoir).
- Laju sumur konstan.
- Federated learning berupa simulasi satu proses tanpa agregasi aman.

Uraian lengkap ada di paper.

## Lisensi dan sitasi

- **Kode:** lisensi MIT (`LICENSE`).
- **Data:** CC BY 4.0 (`LICENSE-DATA.md`).
- **Sitasi:** gunakan berkas `CITATION.cff` (tombol "Cite this repository" di GitHub).
- **Repositori:** https://github.com/ffahreyzy-maker/peta-tekanan-dinamis-ideas2026
