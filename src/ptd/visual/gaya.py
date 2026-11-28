"""Standar visual tunggal untuk seluruh gambar paper.

- Huruf serif (Times New Roman bila tersedia) agar serasi dengan naskah.
- Label bahasa Indonesia dengan koma desimal.
- Palet Okabe–Ito yang ramah buta warna, ditambah gaya garis berbeda.
- Tanpa judul di dalam gambar; keterangan ditulis di caption paper.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

WARNA = {
    'Eaton': '#C36B31', 'Fisika': '#777777', 'RF_hibrida': '#008B80',
    'XGB_hibrida': '#316896', 'Oracle': '#252525',
    'acuan': '#202A35', 'abu': '#777777', 'produksi': '#202A35', 'injeksi': '#E3A21A',
    'pasir': '#F3EAD3', 'serpih': '#E6E6E6', 'jendela': '#DCEFEC', 'lumpur': '#BA5681',
}
GARIS = {'Eaton': (0, (5, 2)), 'Fisika': (0, (1, 1.5)), 'RF_hibrida': '-', 'XGB_hibrida': (0, (6, 1.5, 1, 1.5)),
         'Oracle': '-'}
NAMA = {'Eaton': 'Eaton statis', 'Fisika': 'Fisika', 'RF_hibrida': 'RF hibrida',
        'XGB_hibrida': 'XGB hibrida', 'Oracle': 'Oracle'}
NAMA_SKENARIO = {'kontrol': 'Kontrol', 'label_jarang': 'Label\njarang', 'eksponen_3_5': 'Eksponen\n3,5',
                 'gabungan': 'Gabungan', 'patahan_rapat': 'Patahan,\nrapat',
                 'patahan_jarang': 'Patahan,\njarang'}
LEBAR_PENUH_CM, LEBAR_SETENGAH_CM = 16.0, 8.0


SKALA_KANVAS = 1.6  # kanvas dibuat lebih besar lalu diperkecil di dokumen agar komponen berjarak lega


def cm(x):
    return x / 2.54 * SKALA_KANVAS


def terapkan():
    # Gaya sederhana: DejaVu Sans, sumbu terbuka, grid tipis, legenda tanpa bingkai.
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11, 'legend.fontsize': 9,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
        'axes.grid': True, 'grid.alpha': 0.18, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
        'axes.titleweight': 'normal', 'axes.titlepad': 7,
        'legend.frameon': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'lines.linewidth': 1.4,
    })


def _koma(x, _pos=None):
    teks = f'{x:,.6g}'.replace(',', ' ').replace('.', ',').replace(' ', '.')
    return teks


def koma_desimal(*axes, sumbu='xy'):
    """Format angka sumbu dengan koma desimal dan titik ribuan."""
    for ax in axes:
        if 'x' in sumbu:
            ax.xaxis.set_major_formatter(FuncFormatter(_koma))
        if 'y' in sumbu:
            ax.yaxis.set_major_formatter(FuncFormatter(_koma))


def angka(x, desimal=2):
    """Format angka untuk label di dalam gambar (koma desimal)."""
    return f'{x:,.{desimal}f}'.replace(',', ' ').replace('.', ',').replace(' ', '.')


JUDUL_PANEL = {}  # diisi gambar.py: (nama_gambar, huruf) -> judul


def label_panel(ax, huruf, x=None, y=None, judul=None):
    """Judul panel bergaya '(a) Judul' di tengah atas panel."""
    teks = judul or ax.get_title()
    ax.set_title(f'({huruf}) {teks}'.strip())


def simpan(fig, folder, nama):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{nama}.png', dpi=300, bbox_inches='tight')
    fig.savefig(folder / f'{nama}.pdf', bbox_inches='tight')
    plt.close(fig)


def legenda_bawah(ax, handles=None, labels=None, ncol=2, jarak_pt=40, **kw):
    """Legenda di bawah sumbu dengan jarak tetap (poin) dari tepi bawah sumbu, sama untuk semua gambar."""
    from matplotlib.transforms import offset_copy
    tr = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=-jarak_pt, units='points')
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None:
        labels = [h.get_label() for h in handles]
    kw.setdefault('fontsize', 9)
    return ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0), bbox_transform=tr, ncol=ncol,
                     columnspacing=1.5, handlelength=2.2, **kw)
