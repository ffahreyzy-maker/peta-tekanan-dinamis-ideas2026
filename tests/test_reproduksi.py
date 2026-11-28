"""Uji otomatis. Jalankan: python -m pytest -q

- test_konstanta: memastikan berkas JANGAN DIUBAH tidak berubah.
- test_tanpa_kebocoran: fitur prediktor tidak memuat kolom acuan.
- test_titik_impas: rumus ekonomi sesuai angka paper.
- test_hasil_paper: tabel hasil (bila sudah dibuat run_all.py) sama dengan angka paper.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR / 'src'))

from ptd import konstanta_tetap as K       # noqa: E402
from ptd.konfigurasi import baca            # noqa: E402
from ptd.ekonomi import titik_impas, keuangan  # noqa: E402

HASH_KONSTANTA = (AKAR / 'tests' / 'acuan' / 'hash_konstanta_tetap.txt')


def test_konstanta():
    teks = (AKAR / 'src' / 'ptd' / 'konstanta_tetap.py').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(teks).hexdigest() == HASH_KONSTANTA.read_text().strip(), \
        'konstanta_tetap.py berubah. Kembalikan ke versi paper atau jangan klaim hasil sebagai angka paper.'


def test_tanpa_kebocoran():
    assert not any('true' in c or 'historical' in c for c in K.FITUR_HISTORI)
    assert K.SUMUR_PEMANASAN == 10 and list(K.URUTAN_UJI) == list(range(11, 41))


def test_titik_impas():
    cfg = baca()
    if not cfg.sama_dengan_paper:
        pytest.skip('Konfigurasi berbeda dari paper.')
    assert titik_impas(cfg, 'dasar') * 1440 == pytest.approx(24.02279, abs=1e-4)
    assert titik_impas(cfg, 'pembanding') * 1440 == pytest.approx(23.59615, abs=1e-4)
    assert keuangan(cfg, 11 / 30)['npv_usd'] / 1e6 == pytest.approx(13.1975, abs=1e-3)


def test_hasil_paper():
    berkas = AKAR / 'results' / 'tabel' / 'tabel_hasil_kontrol.csv'
    if not berkas.exists():
        pytest.skip('Jalankan python run_all.py terlebih dahulu.')
    r = pd.read_csv(berkas).set_index('model')
    assert r.loc['Eaton', 'npt_max_per_well'] == 50
    assert r.loc['RF_hibrida', 'npt_max_per_well'] == 39
    assert r.loc['Oracle', 'npt_max_per_well'] == 41
    assert r.loc['RF_hibrida', 'kick'] == 0
    assert np.isclose(r.loc['RF_hibrida', 'mae_sg'], 0.0110630716, atol=1e-8)
