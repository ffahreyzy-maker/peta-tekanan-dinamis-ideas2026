"""Monte Carlo 10.000 realisasi bersama: ketidakpastian prior, durasi, biaya (ASUMSI).

Acuan geologi kontrol tetap. Proporsi NPV positif adalah frekuensi di dalam
skenario asumsi, bukan peluang keberhasilan lapangan.
"""
import numpy as np
import pandas as pd

from . import konstanta_tetap as K
from .fisika import prior_monte_carlo
from .keputusan import indikator_vektor, peta_seksi_layak
from .ekonomi import keuangan_vektor


def jalankan(cfg, data, prediksi_kontrol, model_terlatih, log=print):
    mc = cfg['monte_carlo']
    n = mc['iterasi']
    rng = np.random.default_rng(K.SEED_MONTE_CARLO)
    # Urutan pengambilan acak mengikuti urutan kunci di parameter.toml (jangan diacak ulang).
    p = {k: rng.uniform(*v, n) for k, v in mc.items() if k != 'iterasi'}
    indeks = rng.integers(0, 30, size=(n, 30))
    layak = peta_seksi_layak(cfg, data.query('well_order >= 11'))
    lingkup = ['total', 'seksi_layak']
    tanda = {m: {s: np.zeros((n, 30, 3), bool) for s in lingkup} for m in K.MODEL_HIBRIDA + ['Eaton']}
    for wi, urutan in enumerate(K.URUTAN_UJI):
        uji = data[data.well_order == urutan].reset_index(drop=True)
        masker = np.array([layak[(f'W{urutan:02d}', int(s))] for s in uji.section])
        prior, prod, inj = prior_monte_carlo(cfg, uji, p)
        dasar = prediksi_kontrol[(prediksi_kontrol.model == 'Eaton') & (prediksi_kontrol.well_id == f'W{urutan:02d}')]
        dasar = dasar.sort_values('depth_m')[['pp_pred_sg', 'frac_pred_sg']].to_numpy()[None, :, :]
        tanda['Eaton']['total'][:, wi], tanda['Eaton']['seksi_layak'][:, wi] = indikator_vektor(cfg, uji, dasar, masker)
        for model in K.MODEL_HIBRIDA:
            x = np.tile(uji[K.FITUR_HISTORI].to_numpy(dtype=np.float32), (n, 1))
            x[:, K.FITUR_HISTORI.index('delta_prod_prior_sg')] = prod.ravel()
            x[:, K.FITUR_HISTORI.index('delta_inj_prior_sg')] = inj.ravel()
            titik = model_terlatih[(urutan, model)].predict(x).reshape(n, len(uji), 2) + prior
            tanda[model]['total'][:, wi], tanda[model]['seksi_layak'][:, wi] = indikator_vektor(cfg, uji, titik, masker)
        log(f'  Monte Carlo W{urutan:02d}')
    durasi = np.column_stack([p['durasi_loss_hari'], p['durasi_kick_hari'], p['durasi_sticking_hari']])
    ringkasan, uji_rinci = [], []
    for model in K.MODEL_HIBRIDA:
        for s in lingkup:
            a, b = tanda['Eaton'][s], tanda[model][s]
            for agg in ['maksimum', 'penjumlahan']:
                da, db = a * durasi[:, None, :], b * durasi[:, None, :]
                na = da.max(axis=2) if agg == 'maksimum' else da.sum(axis=2)
                nb = db.max(axis=2) if agg == 'maksimum' else db.sum(axis=2)
                hari = np.take_along_axis(na - nb, indeks, axis=1).mean(axis=1)
                for nama in ['dasar', 'pembanding']:
                    e = keuangan_vektor(cfg, hari, p['investasi_awal_USD'], p['tarif_rig_USD_per_hari'], nama)
                    uji_rinci.append(pd.DataFrame(dict(iteration=np.arange(1, n + 1), model=model, scope=s,
                                                       aggregation=agg, schedule=nama, days_saved_per_well=hari, **e)))
                    baris = dict(model=model, scope=s, aggregation=agg, schedule=nama, iterations=n,
                                 fraction_npv_positive_in_assumed_scenarios=float((e['npv_usd'] > 0).mean()),
                                 fraction_no_payback_by_year5=float(np.isnan(e['payback_end_year']).mean()))
                    for metrik, nilai in dict(days_saved_per_well=hari, **e).items():
                        hingga = nilai[np.isfinite(nilai)]
                        q = np.quantile(hingga, [.1, .5, .9], method='inverted_cdf' if 'payback' in metrik else 'linear')
                        baris.update({f'{metrik}_{k}': float(v) for k, v in zip(['p10', 'p50', 'p90'], q)})
                    ringkasan.append(baris)
    masukan = pd.DataFrame({'iteration': np.arange(1, n + 1), **p})
    return pd.DataFrame(ringkasan), pd.concat(uji_rinci, ignore_index=True), masukan
