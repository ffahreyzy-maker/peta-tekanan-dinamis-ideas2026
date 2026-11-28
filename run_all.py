"""Satu perintah untuk mereproduksi seluruh tabel dan gambar paper.

Contoh:
    python run_all.py              # pakai config/parameter.toml
    python run_all.py --tanpa-mc   # lewati Monte Carlo (lebih cepat, untuk eksperimen)
    python run_all.py --gambar     # hanya buat ulang gambar dari CSV yang sudah ada

Seluruh data teknis SINTETIS; seluruh biaya ASUMSI.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR / 'src'))

from ptd import konstanta_tetap as K                       # noqa: E402
from ptd.konfigurasi import baca                            # noqa: E402
from ptd import fisika, skenario, ekonomi, monte_carlo, federasi  # noqa: E402
from ptd.keputusan import peta_seksi_layak                 # noqa: E402

NAMA_ACUAN = {'kontrol': 'v2_rapat', 'label_jarang': 'jarang', 'eksponen_3_5': 'eksponen35',
              'gabungan': 'gabungan', 'patahan_rapat': 'patahan_rapat', 'patahan_jarang': 'patahan_jarang',
              'rapat_terpisah': 'rapat_terpisah'}


def tulis(df, folder, nama):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / nama, index=False, float_format='%.9g')


def cocokkan(aktual, harapan, kunci, toleransi):
    a = aktual.set_index(kunci).sort_index()
    e = harapan.set_index(kunci).sort_index()
    a = a.loc[e.index]
    gagal = []
    for kolom in e.select_dtypes('number').columns:
        if kolom not in a.columns:
            continue
        if not np.allclose(a[kolom], e[kolom], atol=toleransi, rtol=1e-8, equal_nan=True):
            gagal.append(f'{kolom}: selisih maks {np.nanmax(np.abs(a[kolom] - e[kolom])):.3g}')
    return gagal


def main():
    arg = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg.add_argument('--tanpa-mc', action='store_true', help='lewati Monte Carlo')
    arg.add_argument('--tanpa-federasi', action='store_true', help='lewati simulasi federasi')
    arg.add_argument('--gambar', action='store_true', help='hanya buat ulang gambar')
    opt = arg.parse_args()
    cfg = baca()
    keluaran = AKAR / ('results' if cfg.sama_dengan_paper else 'results/eksperimen')
    detail, tabel = keluaran / 'detail', keluaran / 'tabel'
    if not cfg.sama_dengan_paper:
        print('Konfigurasi BERBEDA dari paper. Hasil ditulis ke results/eksperimen/ dan BUKAN angka paper.')
    if opt.gambar:
        from ptd.visual.gambar import buat_semua
        buat_semua(cfg, keluaran)
        return
    mulai = time.time()

    # 1. Data. Konfigurasi paper memakai data beku; konfigurasi lain membangkitkan ulang lapangan.
    if cfg.sama_dengan_paper:
        data = pd.read_csv(AKAR / 'data' / 'sumur_sintetis.csv')
    else:
        data = fisika.bangun_lapangan(cfg)
    tulis(fisika.tabel_sumber(), detail, 'sumber_tekanan_sintetis.csv')
    himpunan = {'kontrol': data, 'eksponen': fisika.skenario_eksponen(data),
                'patahan': fisika.skenario_patahan(cfg, data)}

    # 2. Evaluasi berurutan untuk setiap skenario.
    semua_sumur, model_kontrol, pred_kontrol = [], None, None
    for nama, sumber, jarang, terpisah in K.SKENARIO:
        print(f'Skenario {nama}')
        sumur, pred, model = skenario.jalankan(cfg, himpunan[sumber], nama, jarang, terpisah)
        semua_sumur.append(sumur)
        tulis(pred, detail, f'prediksi_{nama}.csv')
        if nama == 'kontrol':
            model_kontrol, pred_kontrol = model, pred
    sumur = pd.concat(semua_sumur, ignore_index=True)
    ringkas = skenario.ringkas(sumur)
    tulis(sumur, detail, 'metrik_per_sumur.csv')
    tulis(ringkas, tabel, 'tabel_hasil_semua_skenario.csv')
    tulis(ringkas[ringkas.scenario == 'kontrol'], tabel, 'tabel_hasil_kontrol.csv')

    # 3. Analisis pendukung.
    tulis(skenario.kurva_belajar(cfg, data), detail, 'kurva_belajar.csv')
    tulis(skenario.peta_hasil(cfg, data), detail, 'peta_tekanan_dinamis_1850m.csv')
    tulis(skenario.kasus_loss_baru(cfg, pred_kontrol), tabel, 'tabel_kasus_loss_baru.csv')
    layak = [dict(scenario=n, feasible_sections=sum(peta_seksi_layak(cfg, d.query('well_order >= 11')).values()),
                  total_sections=120) for n, d in [('kontrol', data), ('patahan', himpunan['patahan'])]]
    tulis(pd.DataFrame(layak), tabel, 'tabel_seksi_layak.csv')
    uji = data.query('well_order >= 11').drop_duplicates('well_id')[['well_id', 'x_m', 'y_m', 'time_day']].copy()
    uji['jarak_patahan_m'] = (uji.x_m - cfg['patahan']['posisi_x_m']).abs()
    tulis(uji, detail, 'posisi_sumur_uji.csv')
    peta = []
    xx, yy = np.meshgrid(np.arange(0, 5001, 50), np.arange(0, 5001, 50))
    for t in [365, 1095, 2190]:
        dp, di = fisika.difusi(cfg, xx, yy, np.full(xx.shape, 1850), np.full(xx.shape, t), acuan=True)
        peta.append(pd.DataFrame(dict(x_m=xx.ravel(), y_m=yy.ravel(), time_day=t, delta_sg=(dp + di).ravel())))
    tulis(pd.concat(peta, ignore_index=True), detail, 'peta_perubahan_tekanan_1850m.csv')

    # 4. Keekonomian (ASUMSI).
    baris = []
    for nama, g in ringkas.groupby('scenario', sort=False):
        dasar = g[g.model == 'Eaton'].iloc[0]
        for _, r in g.iterrows():
            for lingkup, kolom in [('total', ['npt_max_per_well', 'npt_additive']),
                                   ('seksi_layak', ['npt_feasible_sections_only', 'npt_additive_feasible'])]:
                for agg, k in zip(['maksimum', 'penjumlahan'], kolom):
                    for jad in ['dasar', 'pembanding']:
                        baris.append(dict(scenario=nama, model=r.model, scope=lingkup, aggregation=agg,
                                          **ekonomi.keuangan(cfg, (dasar[k] - r[k]) / 30, jad)))
    tulis(pd.DataFrame(baris), tabel, 'tabel_ekonomi.csv')
    kisi = [ekonomi.keuangan(cfg, 0, jad, inv, tarif) for inv in [250000., 500000., 1000000.]
            for tarif in [25000., 30000., 42000.] for jad in ['dasar', 'pembanding']]
    tulis(pd.DataFrame(kisi), tabel, 'tabel_sensitivitas_titik_impas.csv')
    dasar_npt = []
    kontrol = ringkas[ringkas.scenario == 'kontrol']
    eaton = float(kontrol[kontrol.model == 'Eaton'].npt_max_per_well.iloc[0])
    for _, r in kontrol.iterrows():
        for b in [0.5, 1.0, 2.0]:
            fraksi = (eaton - r.npt_max_per_well) / eaton
            dasar_npt.append(dict(model=r.model, baseline_npt_hari_per_sumur=b, fraksi_pengurangan=fraksi,
                                  **ekonomi.keuangan(cfg, b * fraksi)))
    tulis(pd.DataFrame(dasar_npt), tabel, 'tabel_sensitivitas_baseline_npt.csv')

    # 5. Monte Carlo dan federasi.
    mc = None
    if not opt.tanpa_mc:
        print('Monte Carlo')
        mc, mc_rinci, mc_masukan = monte_carlo.jalankan(cfg, data, pred_kontrol, model_kontrol)
        tulis(mc, tabel, 'tabel_monte_carlo.csv')
        tulis(mc_rinci, detail, 'monte_carlo_per_iterasi.csv')
        tulis(mc_masukan, detail, 'monte_carlo_masukan.csv')
    fl = None
    if not opt.tanpa_federasi:
        print('Federasi')
        fl = federasi.jalankan(cfg)
        tulis(fl, tabel, 'tabel_federasi.csv')

    # 6. Verifikasi terhadap angka paper (hanya bila konfigurasi = paper).
    if cfg.sama_dengan_paper:
        acuan = AKAR / 'tests' / 'acuan'
        r = ringkas.copy()
        r['scenario'] = r.scenario.map(NAMA_ACUAN)
        gagal = cocokkan(r, pd.read_csv(acuan / 'expected_scenario_metrics.csv'), ['scenario', 'model'], 2e-7)
        if mc is not None:
            m = mc.copy()
            m['schedule'] = m.schedule.map({'dasar': 'dasar_6bulan_prorata', 'pembanding': 'pembanding_50_setelah_6bulan'})
            gagal += cocokkan(m, pd.read_csv(acuan / 'expected_mc_summary.csv'),
                              ['model', 'scope', 'aggregation', 'schedule'], 0.05)
        if fl is not None:
            gagal += cocokkan(fl, pd.read_csv(acuan / 'expected_federated_metrics.csv'), ['region', 'model'], 2e-7)
        status = 'LULUS' if not gagal else 'GAGAL: ' + '; '.join(gagal)
        (keluaran / 'VERIFIKASI.txt').write_text(f'Verifikasi terhadap angka paper: {status}\n', encoding='utf-8')
        print('Verifikasi:', status)

    # 7. Gambar dan checksum.
    from ptd.visual.gambar import buat_semua
    buat_semua(cfg, keluaran)
    if cfg.sama_dengan_paper:
        # Akhir baris dinormalkan ke LF agar checksum sama di Windows dan di hasil clone (.gitattributes eol=lf).
        baris = [hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() + '  ' + p.relative_to(AKAR).as_posix()
                 for folder in ['data'] for p in sorted((AKAR / folder).rglob('*.csv'))]
        (AKAR / 'CHECKSUMS.sha256').write_text('\n'.join(baris) + '\n', encoding='utf-8')
    print(f'Selesai dalam {(time.time() - mulai) / 60:.1f} menit.')


if __name__ == '__main__':
    main()
