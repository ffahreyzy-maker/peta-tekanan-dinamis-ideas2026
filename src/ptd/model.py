"""Model Eaton, Fisika, dan hibrida (koreksi residual RF/XGBoost)."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from . import konstanta_tetap as K
from .fisika import prior_fisika


def buat_estimator(cfg, model):
    """Random Forest atau XGBoost dengan hiperparameter dari konfigurasi."""
    if model.startswith('RF_'):
        return RandomForestRegressor(**cfg['random_forest'], random_state=K.SEED, n_jobs=4)
    return XGBRegressor(**cfg['xgboost'], objective='reg:squarederror', tree_method='hist',
                        multi_strategy='one_output_per_tree', random_state=K.SEED, n_jobs=4, verbosity=0)


def latih(cfg, latih_df, model):
    """Latih koreksi residual [PP, rekah] terhadap prior fisika (target multi-keluaran)."""
    if model in ('Eaton', 'Fisika', 'Oracle'):
        return None
    assert not any('true' in c for c in K.FITUR_HISTORI), 'Fitur tidak boleh memuat kolom acuan.'
    target = latih_df[['pp_true_sg', 'frac_true_sg']].to_numpy() - prior_fisika(cfg, latih_df)
    est = buat_estimator(cfg, model)
    est.fit(latih_df[K.FITUR_HISTORI].to_numpy(), target)
    return est


def prediksi(cfg, est, d, model):
    """Prediksi titik [PP, rekah] dalam SG."""
    if model == 'Oracle':
        return d[['pp_true_sg', 'frac_true_sg']].to_numpy()
    if model == 'Eaton':
        return d[['eaton_sg', 'frac_static_sg']].to_numpy()
    if model == 'Fisika':
        return prior_fisika(cfg, d)
    return est.predict(d[K.FITUR_HISTORI].to_numpy()) + prior_fisika(cfg, d)


def masker_label(cfg, d):
    """Label jarang: PP di 3 titik per pasir (RFT/MDT), rekah hanya di sepatu casing (LOT/FIT)."""
    pp = np.zeros(len(d), bool)
    for _, idx in d.groupby(['well_id', 'reservoir_id']).indices.items():
        g = d.iloc[idx]
        if g.reservoir_id.iloc[0] == 0:
            continue
        urut = g.sort_values('depth_m').index.to_numpy()
        posisi = np.rint(np.linspace(0, len(urut) - 1, K.TITIK_LABEL_PP_PER_PASIR)).astype(int)
        pp[urut[posisi]] = True
    rekah = np.isin(d.depth_m.to_numpy(), cfg['keputusan']['kedalaman_casing_m'])
    return pp, rekah


def latih_prediksi_terpisah(cfg, latih_df, uji_df, model, jarang=False):
    """Satu estimator per target (PP dan rekah), dengan label rapat atau jarang."""
    latih_df = latih_df.reset_index(drop=True)
    m_pp, m_rekah = masker_label(cfg, latih_df)
    prior_latih, prior_uji = prior_fisika(cfg, latih_df), prior_fisika(cfg, uji_df)
    y = latih_df[['pp_true_sg', 'frac_true_sg']].to_numpy() - prior_latih
    keluaran = []
    for j in range(2):
        m = (m_pp if j == 0 else m_rekah) if jarang else np.ones(len(latih_df), bool)
        est = buat_estimator(cfg, model)
        est.fit(latih_df.loc[m, K.FITUR_HISTORI].to_numpy(), y[m, j])
        keluaran.append(est.predict(uji_df[K.FITUR_HISTORI].to_numpy()) + prior_uji[:, j])
    return np.column_stack(keluaran)
