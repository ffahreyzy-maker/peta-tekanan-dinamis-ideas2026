"""Membaca dan memvalidasi config/parameter.toml."""
from dataclasses import dataclass
from pathlib import Path
import json
import tomllib

AKAR = Path(__file__).resolve().parents[2]
BERKAS_KONFIG = AKAR / 'config' / 'parameter.toml'
BERKAS_KONFIG_PAPER = AKAR / 'tests' / 'acuan' / 'parameter_paper.json'

# Rentang wajar untuk memberi peringatan bila pengguna memasukkan nilai ekstrem.
RENTANG_WAJAR = {
    ('difusi', 'permeabilitas_mD'): (0.1, 5000),
    ('difusi', 'viskositas_Pa_s'): (1e-4, 0.1),
    ('difusi', 'porositas'): (0.01, 0.45),
    ('difusi', 'ketebalan_m'): (1, 300),
    ('prior', 'koefisien_stress_path'): (0.0, 1.2),
    ('keputusan', 'setengah_lebar_pita_SG'): (0.0, 0.2),
    ('keputusan', 'margin_keselamatan_SG'): (0.0, 0.2),
    ('keputusan', 'tambahan_ECD_SG'): (0.0, 0.2),
    ('keputusan', 'posisi_lumpur_dalam_jendela'): (0.0, 1.0),
    ('ekonomi', 'diskonto'): (0.0, 0.5),
}


@dataclass
class Konfigurasi:
    data: dict
    sama_dengan_paper: bool

    def __getitem__(self, kunci):
        return self.data[kunci]


def baca(berkas=BERKAS_KONFIG):
    """Baca konfigurasi, periksa rentang, dan tandai apakah sama dengan paper."""
    with open(berkas, 'rb') as f:
        data = tomllib.load(f)
    peringatan = []
    for (bagian, kunci), (lo, hi) in RENTANG_WAJAR.items():
        nilai = data[bagian][kunci]
        if not lo <= nilai <= hi:
            peringatan.append(f'{bagian}.{kunci} = {nilai} di luar rentang wajar [{lo}, {hi}]')
    if len(data['ekonomi']['adopsi_dasar']) != 5 or len(data['ekonomi']['adopsi_pembanding']) != 5:
        raise ValueError('adopsi_dasar dan adopsi_pembanding harus berisi 5 angka (tahun 1–5).')
    if len(data['keputusan']['kedalaman_casing_m']) != 4:
        raise ValueError('kedalaman_casing_m harus berisi 4 kedalaman.')
    for p in peringatan:
        print('PERINGATAN:', p)
    paper = json.loads(BERKAS_KONFIG_PAPER.read_text(encoding='utf-8')) if BERKAS_KONFIG_PAPER.exists() else None
    return Konfigurasi(data, paper == data)


def simpan_sebagai_paper(berkas=BERKAS_KONFIG):
    """Dipakai sekali oleh pemelihara untuk membekukan nilai paper."""
    with open(berkas, 'rb') as f:
        data = tomllib.load(f)
    BERKAS_KONFIG_PAPER.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
