"""Aturan keputusan berat lumpur, indikator kejadian, dan agregasi NPT.

Keputusan lumpur TIDAK memakai data acuan. Data acuan hanya dipakai sesudah
keputusan dibuat, untuk menilai indikator kejadian (evaluasi retrospektif).
"""
import numpy as np
import pandas as pd

from . import konstanta_tetap as K

JENIS = ['loss', 'kick', 'sticking']


def _k(cfg):
    k = cfg['keputusan']
    return k['setengah_lebar_pita_SG'], k['margin_keselamatan_SG'], k['tambahan_ECD_SG'], k['batas_overbalance_SG']


def pilih_lumpur(cfg, d):
    """Satu berat lumpur per seksi casing dari jendela prediksi.

    Batas bawah = PP atas pita tertinggi + margin. Batas atas = rekah bawah pita
    terendah − ECD − margin, dan PP bawah pita di pasir + batas overbalance − margin.
    Bila jendela tidak ada, batas bawah dipakai (kendali sumur didahulukan).
    """
    _, margin, ecd, ob = _k(cfg)
    posisi = cfg['keputusan']['posisi_lumpur_dalam_jendela']
    mw = np.zeros(len(d))
    tak_layak = np.zeros(len(d), bool)
    for _, idx in d.groupby('section', sort=True).indices.items():
        s = d.iloc[idx]
        bawah = float(s.pp_hi_sg.max() + margin)
        atas = float(s.frac_lo_sg.min() - ecd - margin)
        pasir = s[s.is_sand == 1]
        if len(pasir):
            atas = min(atas, float(pasir.pp_lo_sg.min() + ob - margin))
        layak = bawah <= atas
        mw[idx] = bawah + posisi * (atas - bawah) if layak else bawah
        tak_layak[idx] = not layak
    return mw, tak_layak


def bingkai_prediksi(cfg, d, titik):
    """Tambahkan prediksi, pita, dan keputusan lumpur ke data uji."""
    pita = cfg['keputusan']['setengah_lebar_pita_SG']
    d = d.copy().reset_index(drop=True)
    d['pp_pred_sg'], d['frac_pred_sg'] = titik[:, 0], titik[:, 1]
    d['pp_lo_sg'], d['pp_hi_sg'] = titik[:, 0] - pita, titik[:, 0] + pita
    d['frac_lo_sg'], d['frac_hi_sg'] = titik[:, 1] - pita, titik[:, 1] + pita
    d['mud_sg'], d['infeasible'] = pilih_lumpur(cfg, d)
    return d


def seksi_layak_acuan(cfg, s):
    """Seksi layak menurut acuan + margin, tanpa pita ketidakpastian (evaluasi retrospektif)."""
    _, margin, ecd, ob = _k(cfg)
    bawah = s.pp_true_sg.max() + margin
    atas = s.frac_true_sg.min() - ecd - margin
    pasir = s[s.is_sand == 1]
    if len(pasir):
        atas = min(atas, pasir.pp_true_sg.min() + ob - margin)
    return bool(bawah <= atas)


def peta_seksi_layak(cfg, acuan):
    return {(w, int(s)): seksi_layak_acuan(cfg, g) for (w, s), g in acuan.groupby(['well_id', 'section'])}


def indikator_titik(cfg, d):
    """Indikator deterministik per titik kedalaman (bukan model probabilitas insiden)."""
    _, _, ecd, ob = _k(cfg)
    return pd.DataFrame({
        'loss': d.mud_sg.to_numpy() + ecd > d.frac_true_sg.to_numpy(),
        'kick': d.mud_sg.to_numpy() < d.pp_true_sg.to_numpy(),
        'sticking': ((d.is_sand.to_numpy() == 1)
                     & ((d.pp_true_sg - d.pp_initial_true_sg).to_numpy() < -K.AMBANG_DEPLESI_STICKING_SG)
                     & ((d.mud_sg - d.pp_true_sg).to_numpy() > ob))}, index=d.index)


def nilai_sumur(cfg, d, layak):
    """Ringkasan satu sumur: indikator, NPT (maksimum dan penjumlahan), galat."""
    f = indikator_titik(cfg, d)
    masker = np.array([layak[(d.well_id.iloc[0], s)] for s in d.section])
    penuh, baik = f.any(), f.loc[masker].any()
    durasi = np.array([cfg['durasi_npt_hari'][k] for k in JENIS])
    per_seksi = f.assign(section=d.section.to_numpy()).groupby('section').any()
    pasir = d.is_sand == 1
    return {
        **{k: int(penuh[k]) for k in JENIS},
        **{k + '_feasible': int(baik[k]) for k in JENIS},
        'npt_max_per_well': float(np.max(penuh.to_numpy() * durasi)),
        'npt_additive': float(np.sum(penuh.to_numpy() * durasi)),
        'npt_sum_section_max': float(np.max(per_seksi.to_numpy() * durasi, axis=1).sum()),
        'npt_feasible_sections_only': float(np.max(baik.to_numpy() * durasi)),
        'npt_additive_feasible': float(np.sum(baik.to_numpy() * durasi)),
        'predicted_infeasible_sections': int(d.groupby('section').infeasible.any().sum()),
        'mae_sg': float((d.pp_pred_sg - d.pp_true_sg).abs().mean()),
        'mae_sand_sg': float((d.loc[pasir, 'pp_pred_sg'] - d.loc[pasir, 'pp_true_sg']).abs().mean()),
        'frac_mae_sg': float((d.frac_pred_sg - d.frac_true_sg).abs().mean()),
    }


def indikator_vektor(cfg, d, titik, masker):
    """Versi vektor untuk Monte Carlo: titik berdimensi (realisasi, kedalaman, 2)."""
    pita, margin, ecd, ob = _k(cfg)
    posisi = cfg['keputusan']['posisi_lumpur_dalam_jendela']
    mw = np.zeros(titik.shape[:2])
    for seksi in sorted(d.section.unique()):
        idx = np.flatnonzero(d.section.to_numpy() == seksi)
        pasir = idx[d.is_sand.to_numpy()[idx] == 1]
        bawah = np.max(titik[:, idx, 0] + pita, axis=1) + margin
        atas = np.min(titik[:, idx, 1] - pita, axis=1) - ecd - margin
        if len(pasir):
            atas = np.minimum(atas, np.min(titik[:, pasir, 0] - pita, axis=1) + ob - margin)
        mw[:, idx] = np.where(bawah <= atas, bawah + posisi * (atas - bawah), bawah)[:, None]
    pp = d.pp_true_sg.to_numpy()[None, :]
    rekah = d.frac_true_sg.to_numpy()[None, :]
    deplesi = ((d.is_sand == 1) & (d.pp_true_sg - d.pp_initial_true_sg < -K.AMBANG_DEPLESI_STICKING_SG)).to_numpy()[None, :]
    larik = [mw + ecd > rekah, mw < pp, deplesi & (mw - pp > ob)]
    penuh = np.stack([a.any(axis=1) for a in larik], axis=-1)
    baik = np.stack([a[:, masker].any(axis=1) for a in larik], axis=-1)
    return penuh, baik
