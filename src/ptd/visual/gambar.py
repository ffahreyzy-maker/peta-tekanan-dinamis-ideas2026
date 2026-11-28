"""Pembuat seluruh gambar paper dari CSV hasil run_all.py.

Nama berkas mengikuti nomor di paper: gambar_XX_* untuk isi, lampiran_XX_* untuk lampiran.
Data teknis SINTETIS; nilai uang ASUMSI (dinyatakan di caption paper).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from .. import konstanta_tetap as K
from ..fisika import geologi, tabel_sumber
from .gaya import (legenda_bawah, WARNA, GARIS, NAMA, NAMA_SKENARIO, cm, terapkan, koma_desimal, angka,
                   label_panel, simpan)

AKAR = Path(__file__).resolve().parents[3]
UTAMA = ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida', 'Oracle']


# ------------------------------------------------------------------ isi paper
def g02_lapangan(cfg, f, data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(cm(16), cm(8.2)), gridspec_kw=dict(width_ratios=[1.15, 1]))
    sumur = data.drop_duplicates('well_id')
    awal = sumur[sumur.well_order <= 10]
    uji = sumur[sumur.well_order > 10]
    a.scatter(awal.x_m / 1000, awal.y_m / 1000, s=14, c='#BBBBBB', ec='#777777', lw=0.4, label='Sumur awal W01–W10')
    sc = a.scatter(uji.x_m / 1000, uji.y_m / 1000, s=16, c=uji.well_order, cmap='viridis', ec='k', lw=0.3,
                   label='Sumur uji W11–W40')
    for _, s in tabel_sumber().iterrows():
        prod = s.kind == 'produksi'
        a.scatter(s.x_m / 1000, s.y_m / 1000, marker='v' if prod else '^', s=48,
                  c=WARNA['produksi'] if prod else WARNA['injeksi'], ec='white', lw=0.6, zorder=5)
    xf = cfg['patahan']['posisi_x_m'] / 1000
    a.axvline(xf, color='#555555', ls=(0, (6, 3)), lw=1)
    a.set(xlim=(0, 5), ylim=(0, 5), xlabel='Timur (km)', ylabel='Utara (km)', aspect='equal')
    cb = fig.colorbar(sc, ax=a, fraction=0.046, pad=0.03)
    cb.set_label('Urutan pengeboran sumur uji', fontsize=10.4)
    leg = [Line2D([0], [0], marker='v', ls='', color=WARNA['produksi'], label='Produsen'),
           Line2D([0], [0], marker='^', ls='', color=WARNA['injeksi'], label='Injektor'),
           Line2D([0], [0], marker='o', ls='', mfc='#BBBBBB', mec='#777777', label='Sumur awal W01–W10'),
           Line2D([0], [0], color='#555555', ls=(0, (6, 3)), label='Patahan (uji ketahanan)')]
    legenda_bawah(a, leg, ncol=2)
    label_panel(a, 'a', judul='Posisi sumur sintetis')
    z = K.KEDALAMAN_M
    rid, sv, pp0, nct, son, rek = geologi(np.full(len(z), 2500.), np.full(len(z), 2500.), z)
    for atas, bawah in K.PASIR_M:
        b.axhspan(atas, bawah, color=WARNA['pasir'], lw=0)
    b.plot(pp0, z, color=WARNA['acuan'], label='Tekanan pori awal')
    b.plot(rek, z, color=WARNA['abu'], ls=(0, (4, 2)), label='Fracture gradient awal')
    b.plot(sv, z, color='#555555', ls=(0, (1, 1.5)), label='Tegangan vertikal')
    b.plot(np.full(len(z), 1.03), z, color=WARNA['produksi'], lw=0.9, label='Hidrostatik')
    for c in cfg['keputusan']['kedalaman_casing_m'][:-1]:
        b.axhline(c, color='k', lw=0.6)
        b.text(2.0, c - 20, f'casing {angka(c, 0)} m', fontsize=8.5, ha='center', va='bottom',
               bbox=dict(fc='white', ec='none', pad=0.5))
    b.set(ylim=(2500, 100), xlim=(0.95, 2.35), xlabel='Densitas ekuivalen (SG)', ylabel='Kedalaman (m)')
    b.add_patch(Rectangle((0, 0), 0, 0, color=WARNA['pasir'], label='Lapisan pasir'))
    legenda_bawah(b, ncol=2)
    koma_desimal(b, sumbu='x')
    label_panel(b, 'b', judul='Tekanan awal dan casing')
    fig.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.0)
    simpan(fig, f, 'gambar_02_lapangan_sintetis')


def g03_peta(cfg, f, peta):
    fig, axes = plt.subplots(1, 3, figsize=(cm(16), cm(6.2)), sharey=True)
    batas = np.nanmax(np.abs(peta.delta_sg))
    for ax, t, h in zip(axes, [365, 1095, 2190], 'abc'):
        p = peta[peta.time_day == t]
        n = int(np.sqrt(len(p)))
        im = ax.pcolormesh(p.x_m.to_numpy().reshape(n, n) / 1000, p.y_m.to_numpy().reshape(n, n) / 1000,
                           p.delta_sg.to_numpy().reshape(n, n), cmap='RdBu_r', vmin=-batas, vmax=batas,
                           shading='auto', rasterized=True)
        for _, s in tabel_sumber().iterrows():
            prod = s.kind == 'produksi'
            ax.scatter(s.x_m / 1000, s.y_m / 1000, marker='v' if prod else '^', s=26, c='k' if prod else '#F0E442',
                       ec='k', lw=0.4)
        ax.set(aspect='equal', xlabel='Timur (km)', title=f'Tahun ke-{t // 365}')
        ax.grid(False)
        label_panel(ax, h, x=-0.05)
    axes[0].set_ylabel('Utara (km)')
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label('Perubahan tekanan (SG)')
    koma_desimal(cb.ax, sumbu='y')
    simpan(fig, f, 'gambar_03_peta_perubahan_tekanan')


def g04_profil(cfg, f, pred, sumur='W40'):
    d = pred[pred.well_id == sumur]
    acuan = d[d.model == 'Oracle'].sort_values('depth_m')
    z = acuan.depth_m.to_numpy()
    ecd = cfg['keputusan']['tambahan_ECD_SG']
    fig, (a, b) = plt.subplots(1, 2, figsize=(cm(16), cm(10.5)), sharey=True)
    for ax in (a, b):
        for atas, bawah in K.PASIR_M:
            ax.axhspan(atas, bawah, color=WARNA['pasir'], lw=0, zorder=0)
        for c in cfg['keputusan']['kedalaman_casing_m'][:-1]:
            ax.axhline(c, color='k', lw=0.5, zorder=1)
    a.plot(acuan.pp_true_sg, z, color=WARNA['acuan'], lw=1.8, label='Acuan sintetis')
    for m in ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida']:
        g = d[d.model == m].sort_values('depth_m')
        a.plot(g.pp_pred_sg, z, color=WARNA[m], ls=GARIS[m], label=NAMA[m])
    a.set(xlabel='Tekanan pori (SG)', ylabel='Kedalaman (m)', ylim=(2500, 100))
    legenda_bawah(a, ncol=2)
    label_panel(a, 'a', judul='Prediksi tekanan pori W40')
    rf = d[d.model == 'RF_hibrida'].sort_values('depth_m')
    b.fill_betweenx(z, acuan.pp_true_sg, acuan.frac_true_sg - ecd, color=WARNA['jendela'], lw=0,
                    label='Mud weight window acuan', zorder=1)
    b.plot(acuan.pp_true_sg, z, color=WARNA['acuan'], lw=1.3, label='Tekanan pori acuan')
    b.plot(acuan.frac_true_sg - ecd, z, color=WARNA['abu'], ls=(0, (4, 2)), label='Fracture gradient − ECD')
    b.plot(rf.mud_sg, z, color=WARNA['lumpur'], lw=2, drawstyle='steps-post', label='Mud weight RF hibrida')
    b.set(xlabel='Densitas ekuivalen (SG)')
    legenda_bawah(b, ncol=2)
    label_panel(b, 'b', judul='Mud weight RF hibrida')
    koma_desimal(a, b, sumbu='x')
    fig.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.0)
    simpan(fig, f, 'gambar_04_profil_W40')


def g05_peta_hasil(cfg, f, pk):
    """Produk akhir: peta tekanan pori dinamis pada lapisan pasir 1.850 m, tahun ke-6."""
    n = int(np.sqrt(len(pk)))
    x = pk.x_m.to_numpy().reshape(n, n) / 1000
    y = pk.y_m.to_numpy().reshape(n, n) / 1000

    def grid(kolom):
        return pk[kolom].to_numpy().reshape(n, n)

    fig = plt.figure(figsize=(cm(16), cm(13.2)))
    gs = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 0.05], height_ratios=[1, 1, 0.07, 0.045],
                          hspace=0.36, wspace=0.22)
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)])
    lo, hi = np.percentile(np.r_[pk.pp_acuan_sg, pk.pp_Eaton_sg, pk.pp_RF_hibrida_sg], [1, 99])
    atas = [('pp_acuan_sg', 'Acuan sintetis'), ('pp_Eaton_sg', 'Eaton statis'),
            ('pp_RF_hibrida_sg', 'Peta tekanan dinamis')]
    for ax, (kol, judul) in zip(axes[0], atas):
        im1 = ax.pcolormesh(x, y, grid(kol), cmap='viridis', vmin=lo, vmax=hi, shading='auto', rasterized=True)
        ax.set_title(judul, fontsize=10.4)
    galat = np.nanmax(np.abs(np.r_[pk.pp_Eaton_sg - pk.pp_acuan_sg, pk.pp_RF_hibrida_sg - pk.pp_acuan_sg]))
    bawah = [('pp_Eaton_sg', 'Galat Eaton'), ('pp_RF_hibrida_sg', 'Galat peta dinamis')]
    for ax, (kol, judul) in zip(axes[1][:2], bawah):
        im2 = ax.pcolormesh(x, y, grid(kol) - grid('pp_acuan_sg'), cmap='RdBu_r', vmin=-galat, vmax=galat,
                            shading='auto', rasterized=True)
        ax.set_title(judul, fontsize=10.4)
    jw = grid('jendela_RF_hibrida_sg')
    im3 = axes[1][2].pcolormesh(x, y, jw, cmap='RdYlGn', vmin=0, vmax=np.nanpercentile(jw, 99), shading='auto',
                                rasterized=True)
    axes[1][2].contour(x, y, jw, levels=[0.10], colors='k', linewidths=0.6, linestyles='--')
    axes[1][2].set_title('Mud weight window', fontsize=10.4)
    for ax in axes.flat:
        for _, s in tabel_sumber().iterrows():
            prod = s.kind == 'produksi'
            ax.scatter(s.x_m / 1000, s.y_m / 1000, marker='v' if prod else '^', s=14, c='white', ec='k', lw=0.5,
                       zorder=5)
        ax.set(aspect='equal', xlim=(0, 5), ylim=(0, 5), xticks=range(0, 6), yticks=range(0, 6))
        ax.set_axisbelow(False)
        ax.grid(True, alpha=0.18, color='white', lw=0.4)
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 1:].flat:
        ax.tick_params(labelleft=False)
    for ax in axes[1]:
        ax.set_xlabel('Timur (km)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Utara (km)')
    for ax, h in zip(axes.flat, 'abcdef'):
        label_panel(ax, h, x=0.0, y=1.11)
    c1 = fig.colorbar(im1, cax=fig.add_subplot(gs[0, 3]))
    c1.set_label('Tekanan pori (SG)')
    c2 = fig.colorbar(im2, cax=fig.add_subplot(gs[3, 0:2]), orientation='horizontal')
    c2.set_label('Prediksi − acuan (SG)')
    c3 = fig.colorbar(im3, cax=fig.add_subplot(gs[3, 2]), orientation='horizontal')
    c3.set_label('Fracture gradient − ECD − PP (SG)')
    for c in (c1, c2, c3):
        c.ax.grid(False)
    koma_desimal(c1.ax, sumbu='y')
    koma_desimal(c2.ax, c3.ax, sumbu='x')
    simpan(fig, f, 'gambar_05_peta_tekanan_dinamis')


def g05_hasil(cfg, f, r):
    k = r[r.scenario == 'kontrol'].set_index('model').loc[UTAMA]
    fig, (a, b) = plt.subplots(1, 2, figsize=(cm(16), cm(6.8)))
    x = np.arange(len(UTAMA))
    a.bar(x - 0.2, k.mae_sg, 0.38, color=[WARNA[m] for m in UTAMA], label='Seluruh profil')
    a.bar(x + 0.2, k.mae_sand_sg, 0.38, color=[WARNA[m] for m in UTAMA], alpha=0.45, hatch='///',
          ec='white', label='Pasir')
    for i, (v1, v2) in enumerate(zip(k.mae_sg, k.mae_sand_sg)):
        a.text(i - 0.2, v1 + 0.002, angka(v1, 3), ha='center', fontsize=8.5, rotation=90, va='bottom')
        a.text(i + 0.2, v2 + 0.002, angka(v2, 3), ha='center', fontsize=8.5, rotation=90, va='bottom')
    a.set(xticks=x, xticklabels=[NAMA[m].replace(' ', '\n', 1) for m in UTAMA], ylabel='MAE tekanan pori (SG)',
          ylim=(0, 0.17))
    a.legend(fontsize=9.1)
    label_panel(a, 'a', judul='Akurasi prediksi')
    b.bar(x - 0.2, k.npt_max_per_well, 0.38, color=[WARNA[m] for m in UTAMA], label='Seluruh seksi')
    b.bar(x + 0.2, k.npt_feasible_sections_only, 0.38, color=[WARNA[m] for m in UTAMA], alpha=0.45,
          hatch='///', ec='white', label='Seksi layak (50 dari 120)')
    for i, (v1, v2) in enumerate(zip(k.npt_max_per_well, k.npt_feasible_sections_only)):
        b.text(i - 0.2, v1 + 0.8, angka(v1, 1), ha='center', fontsize=8.8)
        b.text(i + 0.2, v2 + 0.8, angka(v2, 1), ha='center', fontsize=8.8)
    b.set(xticks=x, xticklabels=[NAMA[m].replace(' ', '\n', 1) for m in UTAMA],
          ylabel='NPT skenario, 30 sumur (hari)', ylim=(0, 60))
    b.legend(fontsize=9.1, loc='upper right')
    label_panel(b, 'b', judul='NPT menurut lingkup')
    koma_desimal(a, b, sumbu='y')
    fig.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.0)
    simpan(fig, f, 'gambar_06_hasil_kontrol')


def g06_belajar(cfg, f, kb):
    fig, ax = plt.subplots(figsize=(cm(10), cm(6.5)))
    for m in ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida']:
        g = kb[kb.model == m]
        ax.plot(g.train_wells, g.mae_sg, color=WARNA[m], ls=GARIS[m], marker='o', ms=3.5, label=NAMA[m])
    ax.set(xlabel='Jumlah sumur latih', ylabel='MAE pada W36–W40 (SG)', ylim=(0, None))
    ax.legend(fontsize=9.1, ncol=2)
    koma_desimal(ax, sumbu='y')
    simpan(fig, f, 'lampiran_08_kurva_belajar')


def g07_ketahanan(cfg, f, r):
    sken = ['kontrol', 'label_jarang', 'eksponen_3_5', 'gabungan', 'patahan_rapat', 'patahan_jarang']
    model = ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida']
    fig, (a, b) = plt.subplots(1, 2, figsize=(cm(16), cm(7.8)))
    x = np.arange(len(sken))
    w = 0.2
    for i, m in enumerate(model):
        g = r[r.model == m].set_index('scenario').reindex(sken)
        a.bar(x + (i - 1.5) * w, g.mae_sg, w, color=WARNA[m], label=NAMA[m])
        b.bar(x + (i - 1.5) * w, g.kick, w, color=WARNA[m], label=NAMA[m])
    for ax, lab in ((a, 'MAE tekanan pori (SG)'), (b, 'Sumur berindikator kick (dari 30)')):
        ax.set_xticks(x, [NAMA_SKENARIO[s].replace('\n', ' ') for s in sken], fontsize=9.1, rotation=35, ha='right',
                      rotation_mode='anchor')
        ax.set_ylabel(lab)
        ax.axvspan(3.5, 5.5, color='#F2F2F2', zorder=0)
    a.set_ylim(0, 0.13)
    b.set_ylim(0, 24)
    h, l = a.get_legend_handles_labels()
    h.append(Rectangle((0, 0), 1, 1, color='#F2F2F2'))
    l.append('Skenario dengan patahan')
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=9.1)
    label_panel(a, 'a', judul='Akurasi prediksi')
    label_panel(b, 'b', judul='Indikator kick')
    koma_desimal(a, sumbu='y')
    fig.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.0)
    simpan(fig, f, 'gambar_07_uji_ketahanan')


def g08_ekonomi(cfg, f, eko, kisi):
    from ..ekonomi import keuangan, titik_impas
    fig, (a, b) = plt.subplots(1, 2, figsize=(cm(16), cm(6.8)), gridspec_kw=dict(width_ratios=[1.35, 1]))
    # Dot plot: waktu rig dihemat per sumur tiap model dibandingkan titik impas; NPV ditulis di atas tiap titik.
    m0 = titik_impas(cfg, 'dasar') * 1440
    k = eko[(eko.scenario == 'kontrol') & (eko.schedule == 'dasar')]
    urutan = ['XGB_hibrida', 'RF_hibrida', 'Fisika']
    a.axvspan(0, m0, color='#BDBDBD', alpha=0.35, lw=0)
    a.axvline(m0, color='k', lw=0.8, ls=(0, (1.5, 1.5)))
    a.text(m0 + 25, 2.62, f'Titik impas {angka(m0, 1)} menit/sumur', fontsize=9.1, va='center', ha='left')
    for y, m in enumerate(urutan):
        nilai = {agg: k[(k.model == m) & (k.scope == 'total') & (k.aggregation == agg)].iloc[0]
                 for agg in ('maksimum', 'penjumlahan')}
        xs = [nilai[agg].days_saved_per_well * 1440 for agg in ('maksimum', 'penjumlahan')]
        a.plot(xs, [y, y], color='#BBBBBB', lw=1.2, zorder=2)
        for agg, x in zip(('maksimum', 'penjumlahan'), xs):
            isi = agg == 'maksimum'
            a.scatter(x, y, s=46, zorder=5, c=WARNA[m] if isi else 'white', ec=WARNA[m], lw=1.3)
            a.text(x, y + 0.2, f'USD {angka(nilai[agg].npv_usd / 1e6, 1)} jt', fontsize=8.6, ha='center',
                   va='bottom', color='#333333')
    a.set_yticks(range(len(urutan)), [NAMA[m] for m in urutan])
    a.set(xlabel='Waktu rig dihemat per sumur (menit)', xlim=(0, 1500), ylim=(-0.5, 2.9))
    a.grid(axis='y', visible=False)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0)
    tanda = [Line2D([0], [0], marker='o', ls='', ms=6.5, mfc='#555555', mec='#555555', label='Agregasi maksimum'),
             Line2D([0], [0], marker='o', ls='', ms=6.5, mfc='white', mec='#555555', label='Agregasi penjumlahan')]
    legenda_bawah(a, tanda, ncol=2)
    label_panel(a, 'a', judul='Waktu hemat dan NPV')
    g = kisi[kisi.schedule == 'dasar'].pivot(index='capex_usd', columns='rig_usd_day', values='break_even_minutes_per_well')
    im = b.imshow(g.to_numpy(), cmap='YlOrBr', origin='lower', aspect='auto')
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            b.text(j, i, angka(g.iloc[i, j], 1), ha='center', va='center', fontsize=9.8)
    b.set_xticks(range(g.shape[1]), [angka(v / 1000, 0) for v in g.columns])
    b.set_yticks(range(g.shape[0]), [angka(v / 1000, 0) for v in g.index])
    b.set(xlabel='Tarif rig (ribu USD/hari)', ylabel='Investasi awal (ribu USD)')
    b.grid(False)
    cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.03)
    cb.set_label('Titik impas (menit/sumur)')
    koma_desimal(a, sumbu='x')
    label_panel(b, 'b', judul='Titik impas (menit/sumur)')
    fig.tight_layout(pad=1.2, w_pad=2.5, h_pad=2.0)
    simpan(fig, f, 'gambar_08_ekonomi')


# ------------------------------------------------------------------ lampiran
def l01_berurutan(cfg, f):
    fig, ax = plt.subplots(figsize=(cm(16), cm(5.2)))
    ax.set_xlim(0.5, 40.5)
    ax.set_ylim(-0.6, 4.6)
    ax.axis('off')
    contoh = [11, 12, 25, 40]
    for baris, n in enumerate(contoh[::-1]):
        for w in range(1, 41):
            warna = '#2E7D67' if w < n else ('#D55E00' if w == n else '#E6E6E6')
            ax.add_patch(Rectangle((w - 0.45, baris + 0.1), 0.9, 0.8, color=warna, lw=0))
        ax.text(0.2, baris + 0.5, f'Uji W{n:02d}', ha='right', va='center', fontsize=9.8)
    ax.text(20.5, 4.25, '... diulang untuk setiap sumur W11–W40 ...', ha='center', fontsize=9.8, color='#555555')
    leg = [Rectangle((0, 0), 1, 1, color='#2E7D67', label='Data latih (sumur yang sudah dibor)'),
           Rectangle((0, 0), 1, 1, color='#D55E00', label='Sumur uji'),
           Rectangle((0, 0), 1, 1, color='#E6E6E6', label='Belum dibor, tidak dipakai')]
    ax.legend(handles=leg, loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=9.8)
    simpan(fig, f, 'lampiran_01_evaluasi_berurutan')


def l02_cdf(cfg, f, mc_rinci):
    fig, ax = plt.subplots(figsize=(cm(12), cm(7)))
    for m in ['RF_hibrida', 'XGB_hibrida']:
        g = mc_rinci[(mc_rinci.model == m) & (mc_rinci.scope == 'total') & (mc_rinci.aggregation == 'maksimum')
                     & (mc_rinci.schedule == 'dasar')].npv_usd.sort_values() / 1e6
        y = np.arange(1, len(g) + 1) / len(g)
        ax.plot(g, y, color=WARNA[m], ls=GARIS[m], label=NAMA[m])
        for q in (0.1, 0.5, 0.9):
            v = np.quantile(g, q)
            ax.plot(v, q, 'o', color=WARNA[m], ms=3.5)
    ax.axvline(0, color='k', lw=0.8)
    ax.text(0.5, 0.97, 'NPV = 0', fontsize=9.1, va='top')
    ax.set(xlabel='NPV lima tahun (juta USD)', ylabel='Proporsi kumulatif skenario', ylim=(0, 1), xlim=(-20, 70))
    ax.legend(fontsize=9.1, loc='lower right')
    koma_desimal(ax)
    simpan(fig, f, 'lampiran_02_cdf_npv')


def l03_tornado(cfg, f, mc_rinci, masukan):
    g = mc_rinci[(mc_rinci.model == 'RF_hibrida') & (mc_rinci.scope == 'total') & (mc_rinci.aggregation == 'maksimum')
                 & (mc_rinci.schedule == 'dasar')].sort_values('iteration')
    label = {'pengali_difusivitas': 'Pengali difusivitas', 'pengali_laju_produksi': 'Pengali laju produksi',
             'pengali_laju_injeksi': 'Pengali laju injeksi', 'koefisien_stress_path': 'Koefisien stress path',
             'durasi_loss_hari': 'Durasi loss', 'durasi_kick_hari': 'Durasi kick',
             'durasi_sticking_hari': 'Durasi sticking', 'investasi_awal_USD': 'Investasi awal',
             'tarif_rig_USD_per_hari': 'Tarif rig'}
    rho = {label[k]: spearmanr(masukan[k], g.npv_usd.to_numpy())[0] for k in label}
    s = pd.Series(rho).sort_values(key=np.abs)
    fig, ax = plt.subplots(figsize=(cm(12), cm(7)))
    ax.barh(s.index, s.values, color=[WARNA['RF_hibrida'] if v > 0 else WARNA['Eaton'] for v in s.values])
    for i, v in enumerate(s.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, angka(v, 2), va='center', ha='left' if v >= 0 else 'right', fontsize=9.1)
    ax.axvline(0, color='k', lw=0.6)
    ax.set(xlabel='Korelasi peringkat Spearman terhadap NPV', xlim=(-0.8, 0.8))
    koma_desimal(ax, sumbu='x')
    simpan(fig, f, 'lampiran_03_tornado_spearman')
    pd.DataFrame({'masukan': s.index, 'rho_spearman': s.values}).to_csv(Path(f).parent / 'tabel' / 'tabel_spearman_npv.csv', index=False)


def l04_federasi(cfg, f, fl):
    metode = ['Lokal', 'FedAvg', 'Personalized_FedAvg']
    nama = {'Lokal': 'Model lokal', 'FedAvg': 'FedAvg bersama', 'Personalized_FedAvg': 'FedAvg + intersep lokal'}
    warna = {'Lokal': WARNA['Eaton'], 'FedAvg': WARNA['XGB_hibrida'], 'Personalized_FedAvg': WARNA['RF_hibrida']}
    fig, ax = plt.subplots(figsize=(cm(12), cm(6.5)))
    x = np.arange(3)
    for i, m in enumerate(metode):
        g = fl[fl.model == m].set_index('region').loc[['R1', 'R2', 'R3']]
        ax.bar(x + (i - 1) * 0.26, g.mae_sg, 0.25, color=warna[m], label=nama[m])
        for xi, v in zip(x, g.mae_sg):
            ax.text(xi + (i - 1) * 0.26, v + 0.0004, angka(v, 3), ha='center', fontsize=8.5)
    ax.set_xticks(x, ['Regional 1', 'Regional 2', 'Regional 3'])
    ax.set(ylabel='MAE tekanan pori (SG)', ylim=(0, 0.034))
    ax.legend(fontsize=9.1, ncol=3, loc='upper center')
    koma_desimal(ax, sumbu='y')
    simpan(fig, f, 'lampiran_04_federasi')


def l05_gantt(cfg, f):
    p = pd.read_csv(AKAR / 'data' / 'rencana_pilot.csv')
    fig, ax = plt.subplots(figsize=(cm(16), cm(5.8)))
    warna = ['#56B4E9', '#56B4E9', '#009E73', '#009E73', '#E69F00', '#CC79A7']
    for i, r in p.iloc[::-1].reset_index(drop=True).iterrows():
        ax.barh(i, r.selesai_bulan - r.mulai_bulan, left=r.mulai_bulan, color=warna[len(p) - 1 - i], height=0.6)
        if r.selesai_bulan < 30:
            ax.text(r.selesai_bulan + 0.4, i, r.tahap, va='center', fontsize=9.4, color='k')
        else:
            ax.text(r.mulai_bulan + 0.4, i, r.tahap, va='center', fontsize=9.4, color='white')
    ax.set_yticks([])
    ax.set(xlabel='Bulan sejak dimulai', xlim=(0, 36))
    ax.set_xticks(range(0, 37, 6))
    for x, t in ((6, 'TRL 4'), (12, 'TRL 6'), (24, 'TRL 7')):
        ax.axvline(x, color='#555555', lw=0.6, ls=(0, (3, 2)))
        ax.text(x, len(p) - 0.35, t, ha='center', fontsize=9.1, color='#555555')
    simpan(fig, f, 'lampiran_05_jadwal_pilot')


def l06_risiko(cfg, f):
    r = pd.read_csv(AKAR / 'data' / 'matriks_risiko.csv')
    fig, axes = plt.subplots(1, 2, figsize=(cm(16), cm(7.2)), sharey=True)
    tingkat = np.add.outer(np.arange(1, 6), np.arange(1, 6))
    for ax, kol, judul, h in ((axes[0], ('kemungkinan_awal', 'dampak_awal'), 'Sebelum mitigasi', 'a'),
                              (axes[1], ('kemungkinan_sisa', 'dampak_sisa'), 'Sesudah mitigasi', 'b')):
        ax.imshow(tingkat, cmap='RdYlGn_r', origin='lower', extent=(0.5, 5.5, 0.5, 5.5), alpha=0.55, vmin=2, vmax=10)
        for (kem, dam), g in r.groupby(list(kol)):
            ax.text(dam, kem, '\n'.join(g.kode), ha='center', va='center', fontsize=9.1, fontweight='bold')
        ax.set(xticks=range(1, 6), yticks=range(1, 6), xlabel='Dampak (1–5)', title=judul)
        ax.grid(False)
        label_panel(ax, h, x=-0.1)
    axes[0].set_ylabel('Kemungkinan (1–5)')
    simpan(fig, f, 'lampiran_06_matriks_risiko')


def l07_baseline(cfg, f, bl):
    fig, ax = plt.subplots(figsize=(cm(11), cm(6.3)))
    for m in ['Fisika', 'RF_hibrida', 'XGB_hibrida']:
        g = bl[bl.model == m]
        ax.plot(g.baseline_npt_hari_per_sumur, g.npv_usd / 1e6, color=WARNA[m], ls=GARIS[m], marker='o', ms=3.5,
                label=NAMA[m])
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xlabel='Asumsi NPT geologi awal (hari/sumur)', ylabel='NPV lima tahun (juta USD)', xticks=[0.5, 1, 2])
    ax.legend(fontsize=9.1)
    koma_desimal(ax)
    simpan(fig, f, 'lampiran_07_sensitivitas_baseline_npt')


def buat_semua(cfg, keluaran):
    terapkan()
    keluaran = Path(keluaran)
    t, d, f = keluaran / 'tabel', keluaran / 'detail', keluaran / 'gambar'
    data = pd.read_csv(AKAR / 'data' / 'sumur_sintetis.csv')
    r = pd.read_csv(t / 'tabel_hasil_semua_skenario.csv')
    pred = pd.read_csv(d / 'prediksi_kontrol.csv')
    g02_lapangan(cfg, f, data)
    g03_peta(cfg, f, pd.read_csv(d / 'peta_perubahan_tekanan_1850m.csv'))
    g04_profil(cfg, f, pred)
    g05_peta_hasil(cfg, f, pd.read_csv(d / 'peta_tekanan_dinamis_1850m.csv'))
    g05_hasil(cfg, f, r)
    g06_belajar(cfg, f, pd.read_csv(d / 'kurva_belajar.csv'))
    g07_ketahanan(cfg, f, r)
    g08_ekonomi(cfg, f, pd.read_csv(t / 'tabel_ekonomi.csv'), pd.read_csv(t / 'tabel_sensitivitas_titik_impas.csv'))
    l01_berurutan(cfg, f)
    if (d / 'monte_carlo_per_iterasi.csv').exists():
        mc = pd.read_csv(d / 'monte_carlo_per_iterasi.csv')
        l02_cdf(cfg, f, mc)
        l03_tornado(cfg, f, mc, pd.read_csv(d / 'monte_carlo_masukan.csv'))
    if (t / 'tabel_federasi.csv').exists():
        l04_federasi(cfg, f, pd.read_csv(t / 'tabel_federasi.csv'))
    l05_gantt(cfg, f)
    l06_risiko(cfg, f)
    l07_baseline(cfg, f, pd.read_csv(t / 'tabel_sensitivitas_baseline_npt.csv'))
    print(f'Gambar ditulis ke {f}')
