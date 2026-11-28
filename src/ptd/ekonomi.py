"""Keekonomian (seluruh biaya ASUMSI): NPV, payback akhir tahun, titik impas."""
import numpy as np


def jadwal(cfg, nama):
    return np.array(cfg['ekonomi']['adopsi_dasar' if nama == 'dasar' else 'adopsi_pembanding'], float)


def faktor_diskonto(cfg):
    return 1 / (1 + cfg['ekonomi']['diskonto']) ** np.arange(1, 6)


def titik_impas(cfg, nama='dasar', investasi=None, tarif=None):
    """Hari hemat per sumur agar NPV = 0 (persamaan 6 paper)."""
    e = cfg['ekonomi']
    investasi = e['investasi_awal_USD'] if investasi is None else investasi
    tarif = e['tarif_rig_USD_per_hari'] if tarif is None else tarif
    df = faktor_diskonto(cfg)
    return (investasi + e['biaya_operasi_USD_per_tahun'] * df.sum()) / (tarif * np.dot(jadwal(cfg, nama), df))


def keuangan(cfg, hari, nama='dasar', investasi=None, tarif=None):
    """NPV (persamaan 5), payback akhir tahun, dan titik impas untuk hari hemat per sumur."""
    e = cfg['ekonomi']
    investasi = e['investasi_awal_USD'] if investasi is None else investasi
    tarif = e['tarif_rig_USD_per_hari'] if tarif is None else tarif
    df = faktor_diskonto(cfg)
    kas = jadwal(cfg, nama) * hari * tarif - e['biaya_operasi_USD_per_tahun']
    kumulatif = -investasi + np.cumsum(kas)
    kena = np.flatnonzero(kumulatif >= 0)
    impas = titik_impas(cfg, nama, investasi, tarif)
    return {'schedule': nama, 'days_saved_per_well': float(hari), 'capex_usd': float(investasi),
            'rig_usd_day': float(tarif), 'npv_usd': float(-investasi + (kas * df).sum()),
            'payback_end_year': int(kena[0] + 1) if len(kena) else np.nan,
            'break_even_days_per_well': float(impas), 'break_even_minutes_per_well': float(impas * 1440)}


def keuangan_vektor(cfg, hari, investasi, tarif, nama='dasar'):
    """Versi vektor untuk Monte Carlo."""
    e = cfg['ekonomi']
    df = faktor_diskonto(cfg)
    n = jadwal(cfg, nama)
    kas = n[None, :] * hari[:, None] * tarif[:, None] - e['biaya_operasi_USD_per_tahun']
    kena = (-investasi[:, None] + np.cumsum(kas, axis=1)) >= 0
    impas = (investasi + e['biaya_operasi_USD_per_tahun'] * df.sum()) / (tarif * np.dot(n, df))
    return {'npv_usd': -investasi + (kas * df[None, :]).sum(axis=1),
            'payback_end_year': np.where(kena.any(axis=1), kena.argmax(axis=1) + 1, np.nan),
            'break_even_days_per_well': impas, 'break_even_minutes_per_well': impas * 1440}


def emisi_t_co2(cfg, hari_rig, konsumsi_solar_m3_per_hari):
    """Pengurangan emisi = hari rig hemat × konsumsi solar × faktor emisi (persamaan 7)."""
    return hari_rig * konsumsi_solar_m3_per_hari * cfg['ekonomi']['faktor_emisi_t_CO2_per_m3_solar']
