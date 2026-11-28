"""Fisika lapangan sintetis: geologi, Eaton, superposisi difusi, patahan.

Fungsi berawalan `acuan_` membangkitkan "kebenaran" sintetis yang tidak
diketahui prediktor. Fungsi `prior_` adalah pengetahuan prediktor yang
sengaja tidak sempurna.
"""
import numpy as np
import pandas as pd
from scipy.special import exp1

from . import konstanta_tetap as K


def tabel_sumber():
    """Tabel sumur produksi dan injeksi sintetis (lihat konstanta_tetap)."""
    return pd.DataFrame(K.SUMBER_TEKANAN, columns=[
        'source_id', 'kind', 'x_m', 'y_m', 'rate_m3_s', 'start_day', 'completion_factor'])


def geologi(x, y, z):
    """Geologi acuan: id pasir, Sv, PP awal, tren sonik normal, sonik, rekah awal (SG)."""
    x, y, z = np.broadcast_arrays(x, y, z)
    rid = np.zeros(z.shape, dtype=int)
    for j, (atas, bawah) in enumerate(K.PASIR_M, start=1):
        rid[(z >= atas) & (z <= bawah)] = j
    sv = 2.15 + 0.16 * (1 - np.exp(-z / 1500))
    over = 0.10 / (1 + np.exp(-(z - 1100) / 150))
    over += 0.28 / (1 + np.exp(-(z - 1800) / 160))
    over += 0.025 * np.sin(x / 1100) * np.cos(y / 950) * (z / 2500)
    pp0 = K.GRADIEN_HIDROSTATIK_SG + over
    nct = 58 + 125 * np.exp(-z / 900)
    sonik0 = nct * ((sv - K.GRADIEN_HIDROSTATIK_SG) / (sv - pp0)) ** (1 / 3)
    rekah0 = pp0 + 0.25 + 0.015 * np.cos(z / 250)
    return rid, sv, pp0, nct, sonik0, rekah0


def eaton(sv, nct, sonik, eksponen=K.EKSPONEN_EATON_PRIOR):
    """Persamaan Eaton (persamaan 1 paper), dalam SG."""
    return sv - (sv - K.GRADIEN_HIDROSTATIK_SG) * (nct / sonik) ** eksponen


def _parameter_difusi(cfg):
    d = cfg['difusi']
    k = d['permeabilitas_mD'] * K.MD_KE_M2
    mu, phi, ct, h = d['viskositas_Pa_s'], d['porositas'], d['kompresibilitas_total_per_Pa'], d['ketebalan_m']
    return k, mu, h, k / (phi * mu * ct), np.array([0.0] + list(d['bobot_lapisan']))


def difusi(cfg, x, y, z, hari, acuan=False):
    """Superposisi sumber garis (persamaan 2 paper). Hasil: (ΔP produksi, ΔP injeksi) dalam SG.

    acuan=True memakai heterogenitas yang tidak diketahui prediktor.
    """
    x, y, z, t = np.broadcast_arrays(x, y, z, hari)
    rid = geologi(x, y, z)[0]
    k, mu, h, alpha, bobot = _parameter_difusi(cfg)
    bobot = bobot[rid]
    prod, inj = np.zeros(x.shape), np.zeros(x.shape)
    for j, s in tabel_sumber().iterrows():
        umur = np.maximum((t - s.start_day) * K.DETIK_PER_HARI, 1.0)
        r2 = (x - s.x_m) ** 2 + (y - s.y_m) ** 2 + K.JARAK_REGULARISASI_M ** 2
        if acuan:
            hetero = 1 + 0.22 * np.sin(x / 1300 + j * 0.7) * np.cos(y / 1000)
            alpha_lokal = alpha * hetero
            amplitudo = (1 + 0.12 * np.cos(j * 1.9)) / hetero
            amplitudo *= s.completion_factor * (1 + 0.07 * np.sin(z / 200 + j))
        else:
            alpha_lokal = alpha * cfg['prior']['faktor_difusivitas']
            amplitudo = cfg['prior']['faktor_amplitudo']
        dp = s.rate_m3_s * mu / (4 * np.pi * k * h)
        dp = dp * exp1(r2 / (4 * alpha_lokal * umur)) / 1e6
        dp *= bobot * amplitudo * (t > s.start_day)
        if s.kind == 'produksi':
            prod += dp
        else:
            inj += dp
    penyebut = np.where(z > 0, K.MPA_PER_M_PER_SG * z, 1.0)
    return prod / penyebut, inj / penyebut


def bangun_sumur(cfg, x, y, z, hari, rng=None):
    """Bangun satu profil sumur sintetis lengkap (acuan + fitur pra-bor)."""
    x, y, z, t = np.broadcast_arrays(x, y, z, hari)
    rid, sv, pp0, nct, sonik0, rekah0 = geologi(x, y, z)
    prod, inj = difusi(cfg, x, y, z, t, acuan=True)
    pprod, pinj = difusi(cfg, x, y, z, t, acuan=False)
    residu = 0.012 * np.sin(x / 600 + z / 300) * np.cos(y / 750) * (rid > 0)
    pp = pp0 + prod + inj + residu
    stress = 0.68 + 0.07 * np.sin(x / 1700) * np.cos(y / 1300)
    rekah = rekah0 + stress * (prod + inj) + 0.008 * np.sin(z / 190 + x / 1100)
    galat_log = 0.35 * np.sin(x / 800 + y / 650 + z / 170)  # log pra-bor kasar, bukan tekanan terkini
    if rng is not None:
        galat_log = galat_log + rng.normal(0, 0.25, size=z.shape)
        pp = pp + rng.normal(0, 0.006, size=z.shape)
        rekah = rekah + rng.normal(0, 0.005, size=z.shape)
    sonik = sonik0 + galat_log
    pp_eaton = eaton(sv, nct, sonik)
    d = pd.DataFrame({
        'x_m': x.ravel(), 'y_m': y.ravel(), 'depth_m': z.ravel(), 'time_day': t.ravel(),
        'is_sand': (rid > 0).astype(int).ravel(), 'reservoir_id': rid.ravel(),
        'sonic_pred_us_ft': sonik.ravel(), 'gamma_pred_api': np.where(rid > 0, 35, 105).ravel(),
        'eaton_sg': pp_eaton.ravel(), 'frac_static_sg': (pp_eaton + 0.25 + 0.015 * np.cos(z / 250)).ravel(),
        'delta_prod_prior_sg': pprod.ravel(), 'delta_inj_prior_sg': pinj.ravel(),
        'pp_initial_true_sg': pp0.ravel(), 'pp_true_sg': pp.ravel(), 'frac_true_sg': rekah.ravel(),
        'delta_prod_true_sg': prod.ravel(), 'delta_inj_true_sg': inj.ravel(), 'stress_path_true': stress.ravel()})
    d['pp_true_mpa'] = d.pp_true_sg * d.depth_m * K.MPA_PER_M_PER_SG
    d['section'] = np.searchsorted(cfg['keputusan']['kedalaman_casing_m'], d.depth_m, side='left') + 1
    return d


def bangun_lapangan(cfg):
    """Bangkitkan ulang 40 sumur sintetis (sama persis dengan data paper bila konfigurasi tidak diubah)."""
    rng = np.random.default_rng(K.SEED)
    xy = rng.uniform(350, 4650, (K.JUMLAH_SUMUR, 2))
    profil = []
    for i, ((x, y), t) in enumerate(zip(xy, np.linspace(180, 2190, K.JUMLAH_SUMUR)), 1):
        n = len(K.KEDALAMAN_M)
        d = bangun_sumur(cfg, np.full(n, x), np.full(n, y), K.KEDALAMAN_M, np.full(n, t), rng)
        d.insert(0, 'well_id', f'W{i:02d}')
        d.insert(1, 'well_order', i)
        profil.append(d)
    return pd.concat(profil, ignore_index=True)


def prior_fisika(cfg, d):
    """Prediksi model Fisika: [PP, rekah] = Eaton + ΔP prior; rekah + A·ΔP (persamaan 1–3)."""
    delta = d.delta_prod_prior_sg.to_numpy() + d.delta_inj_prior_sg.to_numpy()
    a = cfg['prior']['koefisien_stress_path']
    return np.column_stack([d.eaton_sg.to_numpy() + delta, d.frac_static_sg.to_numpy() + a * delta])


def skenario_eksponen(data, eksponen_acuan=3.5):
    """Acuan sonik memakai eksponen 3,5; prediktor tetap memakai Eaton eksponen 3."""
    d = data.copy()
    x, y, z = [d[c].to_numpy() for c in ['x_m', 'y_m', 'depth_m']]
    _, sv, pp0, nct, sonik, _ = geologi(x, y, z)
    galat = d.sonic_pred_us_ft.to_numpy() - sonik
    d['sonic_pred_us_ft'] = nct * ((sv - K.GRADIEN_HIDROSTATIK_SG) / (sv - pp0)) ** (1 / eksponen_acuan) + galat
    d['eaton_sg'] = eaton(sv, nct, d.sonic_pred_us_ft)
    d['frac_static_sg'] = d.eaton_sg + 0.25 + 0.015 * np.cos(z / 250)
    return d


def difusi_patahan(cfg, data):
    """Patahan kedap pada x = posisi_x_m: sumber nyata + sumber bayangan, hanya dalam blok yang sama.

    Pendekatan sumber bayangan dengan koefisien heterogen lokal dibekukan;
    bukan solusi persamaan diferensial heterogen eksak.
    """
    xf = cfg['patahan']['posisi_x_m']
    x, y, z, t = [data[c].to_numpy() for c in ['x_m', 'y_m', 'depth_m', 'time_day']]
    k, mu, h, alpha, bobot = _parameter_difusi(cfg)
    bobot = bobot[data.reservoir_id.to_numpy()]
    prod, inj = np.zeros(len(data)), np.zeros(len(data))
    for j, s in tabel_sumber().iterrows():
        umur = np.maximum((t - s.start_day) * K.DETIK_PER_HARI, 1.0)
        hetero = 1 + 0.22 * np.sin(x / 1300 + j * 0.7) * np.cos(y / 1000)
        amp = (1 + 0.12 * np.cos(j * 1.9)) / hetero * s.completion_factor * (1 + 0.07 * np.sin(z / 200 + j))
        nyata = (x - s.x_m) ** 2 + (y - s.y_m) ** 2 + K.JARAK_REGULARISASI_M ** 2
        bayangan = (x - (2 * xf - s.x_m)) ** 2 + (y - s.y_m) ** 2 + K.JARAK_REGULARISASI_M ** 2
        blok_sama = (x < xf) == (s.x_m < xf)
        kernel = exp1(nyata / (4 * alpha * hetero * umur)) + exp1(bayangan / (4 * alpha * hetero * umur))
        dp = s.rate_m3_s * mu / (4 * np.pi * k * h) / 1e6 * kernel * bobot * amp * (t > s.start_day) * blok_sama
        if s.kind == 'produksi':
            prod += dp
        else:
            inj += dp
    return prod / (K.MPA_PER_M_PER_SG * z), inj / (K.MPA_PER_M_PER_SG * z)


def skenario_patahan(cfg, data):
    """Acuan dengan patahan; fitur pra-bor dan prior tidak mengetahui patahan."""
    d = data.copy()
    prod, inj = difusi_patahan(cfg, d)
    delta = prod + inj - d.delta_prod_true_sg.to_numpy() - d.delta_inj_true_sg.to_numpy()
    d['pp_true_sg'] = d.pp_true_sg + delta
    d['frac_true_sg'] = d.frac_true_sg + d.stress_path_true * delta
    d['delta_prod_true_sg'], d['delta_inj_true_sg'] = prod, inj
    d['pp_true_mpa'] = d.pp_true_sg * d.depth_m * K.MPA_PER_M_PER_SG
    return d


def prior_monte_carlo(cfg, d, p):
    """Prior fisika untuk banyak realisasi sekaligus (vektor parameter p)."""
    n = len(p['koefisien_stress_path'])
    z = d.depth_m.to_numpy()[None, :]
    x, y, t = [d[c].to_numpy()[None, :] for c in ['x_m', 'y_m', 'time_day']]
    k, mu, h, alpha, bobot = _parameter_difusi(cfg)
    bobot = bobot[d.reservoir_id.to_numpy()][None, :]
    alpha = alpha * cfg['prior']['faktor_difusivitas'] * p['pengali_difusivitas'][:, None]
    prod, inj = np.zeros((n, len(d))), np.zeros((n, len(d)))
    for _, s in tabel_sumber().iterrows():
        umur = np.maximum((t - s.start_day) * K.DETIK_PER_HARI, 1)
        r2 = (x - s.x_m) ** 2 + (y - s.y_m) ** 2 + K.JARAK_REGULARISASI_M ** 2
        dp = s.rate_m3_s * mu / (4 * np.pi * k * h) / 1e6
        dp = dp * exp1(r2 / (4 * alpha * umur)) * bobot * cfg['prior']['faktor_amplitudo'] * (t > s.start_day)
        if s.kind == 'produksi':
            prod += dp * p['pengali_laju_produksi'][:, None]
        else:
            inj += dp * p['pengali_laju_injeksi'][:, None]
    prod /= K.MPA_PER_M_PER_SG * z
    inj /= K.MPA_PER_M_PER_SG * z
    delta = prod + inj
    prior = np.stack([d.eaton_sg.to_numpy()[None, :] + delta,
                      d.frac_static_sg.to_numpy()[None, :] + p['koefisien_stress_path'][:, None] * delta], axis=-1)
    return prior, prod, inj
