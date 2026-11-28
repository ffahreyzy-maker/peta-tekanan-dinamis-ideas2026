"""Membuat notebooks/demo.ipynb (jalankan sekali oleh pemelihara)."""
import json
from pathlib import Path

sel = [
    ('markdown', """# Demo Peta Tekanan Dinamis

Notebook ini menunjukkan cara kerja inti model tanpa menjalankan seluruh pipeline.

**Seluruh data sintetis; seluruh biaya adalah asumsi.**

Yang bisa dicoba:
1. Melihat profil tekanan satu sumur dan prediksi tiga model.
2. Mengubah asumsi ekonomi dan melihat titik impas berubah.

Parameter yang boleh diubah ada di `config/parameter.toml`. Isi `src/ptd/konstanta_tetap.py` jangan diubah."""),
    ('code', """import sys
from pathlib import Path
AKAR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(AKAR / 'src'))

import pandas as pd
import matplotlib.pyplot as plt
from ptd.konfigurasi import baca
from ptd.model import latih, prediksi
from ptd.keputusan import bingkai_prediksi
from ptd.ekonomi import titik_impas, keuangan
from ptd.visual.gaya import terapkan, WARNA, NAMA

cfg = baca()
terapkan()
data = pd.read_csv(AKAR / 'data' / 'sumur_sintetis.csv')
print('Konfigurasi sama dengan paper:', cfg.sama_dengan_paper)"""),
    ('markdown', '## 1. Prediksi tekanan pori satu sumur uji\nUbah `SUMUR` (11–40). Model hanya dilatih dari sumur yang dibor sebelumnya.'),
    ('code', """SUMUR = 40
latih_df = data[data.well_order < SUMUR].reset_index(drop=True)
uji = data[data.well_order == SUMUR].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(uji.pp_true_sg, uji.depth_m, color='k', lw=2, label='Acuan sintetis')
for m in ['Eaton', 'Fisika', 'RF_hibrida']:
    titik = prediksi(cfg, latih(cfg, latih_df, m), uji, m)
    ax.plot(titik[:, 0], uji.depth_m, color=WARNA[m], label=NAMA[m])
ax.invert_yaxis(); ax.set_xlabel('Tekanan pori (SG)'); ax.set_ylabel('Kedalaman (m)'); ax.legend()"""),
    ('markdown', '## 2. Titik impas ekonomi\nUbah investasi dan tarif rig (asumsi), lalu lihat berapa menit per sumur yang harus dihemat.'),
    ('code', """for investasi in [250_000, 500_000, 1_000_000]:
    for tarif in [25_000, 30_000, 42_000]:
        menit = titik_impas(cfg, 'dasar', investasi, tarif) * 1440
        print(f'Investasi USD {investasi:>9,} | tarif USD {tarif:,}/hari -> impas {menit:5.1f} menit/sumur')

print('NPV bila hemat 0,37 hari/sumur:', round(keuangan(cfg, 0.3667)['npv_usd'] / 1e6, 2), 'juta USD')"""),
]
nb = {'cells': [], 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, (jenis, isi) in enumerate(sel):
    c = {'cell_type': jenis, 'metadata': {}, 'source': isi.splitlines(keepends=True), 'id': f'c{i}'}
    if jenis == 'code':
        c.update(outputs=[], execution_count=None)
    nb['cells'].append(c)
Path(__file__).with_name('demo.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
