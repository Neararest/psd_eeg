# Analisis Sinyal EEG: Perbandingan Filter Digital FIR vs IIR

Dashboard interaktif berbasis Streamlit untuk membandingkan kinerja filter bandpass digital FIR (jendela Hamming) dan IIR (Butterworth Second-Order Sections) pada sinyal EEG dari dataset PhysioNet EEGMMIDB.

Demo online: https://eeg-filter-dashboard.streamlit.app

## Ruang Lingkup Analisis

Proyek ini memproses rekaman EEG 20 subjek (`S001`-`S020`) pada frekuensi sampling 160 Hz dengan pra-pemrosesan notch 60 Hz untuk tiga kondisi: Mata Tertutup (EC), Mata Terbuka (EO), dan Motor Imagery (MI). Inspeksi domain waktu dan spektrum memakai 5 kanal ROI (`O1, Oz, O2` untuk EO/EC; `C3, C4` untuk MI), sedangkan peta topografi menggunakan data prahitung 64 kanal standar 10-10.

Dashboard (`app.py`) terdiri dari 6 tab:

1. **Sinyal & Spektrum**: sinyal domain waktu, kurva residual FIR vs IIR, spektrum FFT berjendela, estimasi PSD Welch, dekomposisi 5 sub-pita (Delta 0.5-4 Hz, Theta 4-8 Hz, Alpha 8-13 Hz, Beta 13-30 Hz, Gamma 30-45 Hz), serta perbandingan daya pita. Mendukung mode sesi tunggal dan kombinasi 3 kondisi.
2. **Respons Filter & Bidang-Z**: respons magnitudo (0-80 Hz dan zoom 0-10 Hz), respons fase dan group delay 1 arah vs zero-phase 2 arah, verifikasi titik kritis dB, diagram pole-zero, impulse response `h[n]`, dan benchmark waktu komputasi on-demand.
3. **Statistik & Lateralisasi**: distribusi populasi 20 subjek (Alpha/Beta relatif), uji Wilcoxon signed-rank antar-kondisi dan antar-filter, lateralisasi Motor Imagery pada kanal `C3` dan `C4`, serta tabel evaluasi per subjek.
4. **Simulasi Rule-Based**: sebaran rasio Alpha/Beta (ABR), confusion matrix 4x4 (kesepakatan FIR vs IIR dan kesesuaian operasional), indikator subjek terpilih (`NASA_EI`, `TBR`), dan tabel perbandingan label.
5. **Ringkasan Dataset**: audit durasi rekaman 20 subjek dan verifikasi kelengkapan event anotasi Run 4 (`T0`, `T1`, `T2`) beserta jumlah epoch aktif.
6. **Topografi 64 Kanal**: peta topografi kulit kepala untuk 4 pita (Delta-Beta) dengan mode perbandingan `EC vs EO`, `MI vs EO`, `EC vs MI`, dan `FIR vs IIR`, lengkap dengan korelasi spasial dan ekspor PNG 300 DPI.

## Parameter Default

Konfigurasi awal diambil dari `dashboard_data/dashboard_config.json` (selaras dengan notebook inti) dan dapat diubah langsung lewat sidebar:

| Parameter | Nilai Default |
|---|---|
| Frekuensi sampling (`SFREQ`) | 160 Hz |
| Bandpass | 0.5-45 Hz (Zero-Phase 2 arah) |
| Orde filter | FIR Hamming orde 48, IIR Butterworth orde 4 (SOS) |
| PSD Welch | Jendela Hann, `nperseg=320`, `noverlap=160` |
| Epoch Motor Imagery | `0-4 s` (event T1/T2) |
| Ambang rule-based | `T_rileks=1.2`, `T_aktif=1.65`, `T_theta=25%` |

## Struktur Folder

```text
.
├── app.py                   # Entrypoint Streamlit
├── analisis_eeg.ipynb       # Notebook utama pengolahan sinyal dan ekspor artefak
├── requirements.txt         # Dependensi Python untuk lokal dan Streamlit Cloud
├── .streamlit/config.toml   # Tema dan konfigurasi antarmuka Streamlit
├── dashboard_data/          # Data sinyal mentah (.npz), topomap 64ch, dan konfigurasi JSON
├── image/                   # Gambar hasil ekspor dari notebook
└── src/
    ├── assets/style.css     # Stylesheet responsif dan token warna WCAG AA
    ├── core/                # Loader data, manajemen state, dan mesin komputasi DSP
    ├── tabs/                # Modul tampilan untuk 6 tab analisis
    └── ui/                  # Komponen header, sidebar, helper Plotly, dan renderer topomap
```

## Menjalankan Secara Lokal

Pastikan Python 3.11+ sudah terpasang, lalu jalankan perintah berikut dari direktori proyek:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Jika berkas di dalam `dashboard_data/` belum tersedia atau ingin diregenerasi dari awal, jalankan seluruh sel pada `analisis_eeg.ipynb` terlebih dahulu.
