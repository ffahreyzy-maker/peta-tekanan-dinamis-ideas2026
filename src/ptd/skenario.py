"""Evaluasi berurutan per sumur (walk-forward) untuk setiap skenario."""
import numpy as np
import pandas as pd

from . import konstanta_tetap as K
from .model import latih, prediksi, latih_prediksi_terpisah
from .keputusan import bingkai_prediksi, nilai_sumur, peta_seksi_layak

KOLOM_RATA = ['mae_sg', 'mae_sand_sg', 'frac_mae_sg']
KOLOM_JUMLAH = ['kick', 'loss', 'sticking', 'kick_feasible', 'loss_feasible', 'sticking_feasible',
                'npt_max_per_well', 'npt_additive', 'npt_feasible_sections_only', 'npt_additive_feasible']


def jalankan(cfg, data, nama, jarang=False, terpisah=False, log=print):
    """Setiap sumur uji ke-n hanya dilatih dari sumur 1..n-1. Kembalikan metrik, prediksi, model."""
    layak = peta_seksi_layak(cfg, data.query('well_order >= 11'))
    baris, prediksi_semua, model_terlatih = [], [], {}
    for urutan in K.URUTAN_UJI:
        latih_df = data[data.well_order < urutan].reset_index(drop=True)
        uji_df = data[data.well_order == urutan].reset_index(drop=True)
        assert latih_df.time_day.max() < uji_df.time_day.min(), 'Kebocoran waktu.'
        for model in K.MODEL_UTAMA:
            if terpisah and model in K.MODEL_HIBRIDA:
                titik = latih_prediksi_terpisah(cfg, latih_df, uji_df, model, jarang)
            else:
                est = latih(cfg, latih_df, model)
                model_terlatih[(urutan, model)] = est
                titik = prediksi(cfg, est, uji_df, model)
            d = bingkai_prediksi(cfg, uji_df, titik)
            # Masker seksi layak hanya dipakai SETELAH keputusan lumpur ditetapkan.
            baris.append(dict(scenario=nama, model=model, well_id=uji_df.well_id.iloc[0],
                              well_order=urutan, **nilai_sumur(cfg, d, layak)))
            prediksi_semua.append(d.assign(scenario=nama, model=model))
        log(f'  {nama}: W{urutan:02d}')
    return pd.DataFrame(baris), pd.concat(prediksi_semua, ignore_index=True), model_terlatih


def ringkas(sumur):
    agg = {**dict.fromkeys(KOLOM_RATA, 'mean'), **dict.fromkeys(KOLOM_JUMLAH, 'sum')}
    return sumur.groupby(['scenario', 'model'], sort=False).agg(agg).reset_index()


def kurva_belajar(cfg, data, ukuran=(5, 10, 15, 20, 25, 30, 35)):
    """MAE pada sumur uji tetap W36–W40 untuk jumlah sumur latih yang bertambah."""
    uji = data[data.well_order >= 36].reset_index(drop=True)
    baris = []
    for n in ukuran:
        latih_df = data[data.well_order <= n].reset_index(drop=True)
        for model in ['Eaton', 'Fisika', 'RF_hibrida', 'XGB_hibrida']:
            titik = prediksi(cfg, latih(cfg, latih_df, model), uji, model)
            baris.append(dict(train_wells=n, model=model,
                              mae_sg=float(np.mean(np.abs(titik[:, 0] - uji.pp_true_sg.to_numpy())))))
    return pd.DataFrame(baris)


def peta_hasil(cfg, data, kedalaman=1850.0, hari=2190.0, n=61):
    """Produk akhir: peta tekanan pori pada satu kedalaman dari model yang dilatih dengan seluruh 40 sumur.

    Fitur di setiap titik grid dibangkitkan dengan cara yang sama seperti log pra-bor sintetis.
    """
    from .fisika import bangun_sumur
    sumbu = np.linspace(0, 5000, n)
    xx, yy = np.meshgrid(sumbu, sumbu)
    g = bangun_sumur(cfg, xx.ravel(), yy.ravel(), np.full(xx.size, kedalaman), np.full(xx.size, hari))
    ecd = cfg['keputusan']['tambahan_ECD_SG']
    hasil = pd.DataFrame({'x_m': g.x_m, 'y_m': g.y_m, 'pp_acuan_sg': g.pp_true_sg, 'frac_acuan_sg': g.frac_true_sg})
    for model in ['Eaton', 'Fisika', 'RF_hibrida']:
        titik = prediksi(cfg, latih(cfg, data, model), g, model)
        hasil[f'pp_{model}_sg'], hasil[f'frac_{model}_sg'] = titik[:, 0], titik[:, 1]
        hasil[f'jendela_{model}_sg'] = titik[:, 1] - ecd - titik[:, 0]
    hasil['jendela_acuan_sg'] = hasil.frac_acuan_sg - ecd - hasil.pp_acuan_sg
    return hasil


def kasus_loss_baru(cfg, pred):
    """Diagnosis indikator loss hibrida di seksi layak yang tidak muncul pada model Fisika."""
    ecd = cfg['keputusan']['tambahan_ECD_SG']
    layak = peta_seksi_layak(cfg, pred.query("model == 'Oracle'"))
    baris = []
    for model in K.MODEL_HIBRIDA:
        for w in pred.well_id.unique():
            d = pred[(pred.model == model) & (pred.well_id == w)].sort_values('depth_m').reset_index(drop=True)
            f = pred[(pred.model == 'Fisika') & (pred.well_id == w)].sort_values('depth_m').reset_index(drop=True)
            for seksi, g in d.groupby('section'):
                if not layak[(w, seksi)]:
                    continue
                gf = f[f.section == seksi]
                titik_loss = g[g.mud_sg + ecd > g.frac_true_sg]
                if len(titik_loss) == 0 or (gf.mud_sg + ecd > gf.frac_true_sg).any():
                    continue
                kendali = g.loc[g.pp_pred_sg.idxmax()]
                baris.append(dict(model=model, well_id=w, section=int(seksi),
                                  first_loss_depth_m=float(titik_loss.depth_m.min()),
                                  last_loss_depth_m=float(titik_loss.depth_m.max()), loss_points=len(titik_loss),
                                  controlling_pp_depth_m=float(kendali.depth_m),
                                  controlling_pp_error_sg=float(kendali.pp_pred_sg - kendali.pp_true_sg)))
    return pd.DataFrame(baris)
