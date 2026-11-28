"""
###########################################################################
#  JANGAN DIUBAH                                                          #
#                                                                         #
#  Berkas ini berisi konstanta fisika, geometri lapangan sintetis acuan,  #
#  dan protokol evaluasi yang menjadi dasar angka di paper.               #
#  Mengubah isi berkas ini membuat hasil tidak lagi sebanding dengan      #
#  paper, dan uji tests/test_konstanta.py akan gagal.                     #
#                                                                         #
#  Parameter yang BOLEH diubah ada di config/parameter.toml.              #
###########################################################################

Setiap konstanta diberi alasan mengapa harus tetap.
"""
import numpy as np

# --- Konstanta fisika (alasan: nilai fisis baku) -------------------------
GRAVITASI = 9.80665                 # m/s^2
MPA_PER_M_PER_SG = GRAVITASI / 1000  # tekanan (MPa) = 0,00980665 × kedalaman (m) × SG
PPG_PER_SG = 8.345404                # 1 SG = 8,345404 ppg
DETIK_PER_HARI = 86400
MD_KE_M2 = 9.869233e-16              # 1 milidarcy dalam m^2
GRADIEN_HIDROSTATIK_SG = 1.03        # air formasi sintetis
EKSPONEN_EATON_PRIOR = 3.0           # eksponen sonik Eaton yang dipakai prediktor
JARAK_REGULARISASI_M = 100.0         # mencegah singularitas tepat di sumur

# --- Seed acak (alasan: reproduksi angka paper secara persis) -----------
SEED = 20261128
SEED_MONTE_CARLO = SEED + 208
SEED_FEDERASI = SEED + 5

# --- Geometri lapangan sintetis acuan (alasan: data acuan dibangkitkan
#     dengan geometri ini; mengubahnya berarti membuat lapangan lain) ----
PASIR_M = [(650, 825), (1200, 1425), (1750, 1950), (2250, 2475)]
KEDALAMAN_M = np.arange(100, 2501, 25)       # 97 titik per sumur
JUMLAH_SUMUR = 40
LUAS_LAPANGAN_M = 5000.0

# Sumber tekanan sintetis: id, jenis, x (m), y (m), laju acuan per lapisan
# (m3/s, negatif = produksi), hari mulai aktif, faktor penyelesaian.
SUMBER_TEKANAN = [
    ('P01', 'produksi', 700, 800, -0.0030, -730, 1.00),
    ('P02', 'produksi', 1150, 3100, -0.0035, -600, 0.85),
    ('P03', 'produksi', 1850, 1700, -0.0028, -450, 1.10),
    ('P04', 'produksi', 2300, 4100, -0.0027, -365, 0.90),
    ('P05', 'produksi', 3000, 900, -0.0020, -200, 0.75),
    ('P06', 'produksi', 3700, 3300, -0.0018, -100, 0.80),
    ('I01', 'injeksi', 4200, 1100, 0.0048, 0, 1.00),
    ('I02', 'injeksi', 4100, 4000, 0.0050, 100, 1.05),
    ('I03', 'injeksi', 3200, 2600, 0.0042, 250, 0.95),
]

# --- Protokol evaluasi (alasan: inti keabsahan uji; mengubahnya dapat
#     menimbulkan kebocoran data atau perbandingan yang tidak adil) ------
SUMUR_PEMANASAN = 10        # W01–W10 hanya menjadi data latih awal
URUTAN_UJI = range(11, 41)  # W11–W40 diuji berurutan, masing-masing hanya
                            # dari sumur yang dibor sebelumnya
TITIK_LABEL_PP_PER_PASIR = 3  # skenario label jarang (RFT/MDT)
AMBANG_DEPLESI_STICKING_SG = 0.03
MODEL_UTAMA = ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida', 'Oracle']
MODEL_HIBRIDA = ['RF_hibrida', 'XGB_hibrida']

# Fitur prediktor. Tidak boleh memuat kolom acuan (berakhiran _true) atau
# hasil keputusan masa lalu, agar tidak terjadi kebocoran informasi.
FITUR_DASAR = ['x_m', 'y_m', 'depth_m', 'time_day', 'sonic_pred_us_ft',
               'gamma_pred_api', 'is_sand', 'reservoir_id']
FITUR_HISTORI = FITUR_DASAR + ['eaton_sg', 'delta_prod_prior_sg',
                               'delta_inj_prior_sg', 'frac_static_sg']

# Skenario uji ketahanan: nama, data, label jarang, target terpisah.
SKENARIO = [
    ('kontrol', 'kontrol', False, False),
    ('label_jarang', 'kontrol', True, True),
    ('eksponen_3_5', 'eksponen', False, False),
    ('gabungan', 'eksponen', True, True),
    ('patahan_rapat', 'patahan', False, False),
    ('patahan_jarang', 'patahan', True, True),
    ('rapat_terpisah', 'kontrol', False, True),
]
