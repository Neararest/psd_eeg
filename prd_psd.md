# Product Requirements Document (PRD — Final): Pipeline Analisis & Perbandingan Filter Digital FIR dan IIR pada Sinyal EEG

## 1. Ringkasan Proyek

| Atribut | Detail |
| :--- | :--- |
| **Judul Proyek** | Analisis dan Perbandingan Filter Digital FIR dan IIR pada Sinyal EEG untuk Deteksi Kondisi Mental |
| **Mata Kuliah / Institusi** | Proyek Akhir Pengolahan Sinyal Digital (DSP) — S1 Sains Data, FMIPA UNESA (2026) |
| **Tim Penyusun** | Ibnu A. Zahran Latua (25031554053), Muhammad Alvian Alpha Romeo (25031554080), Mochammad Fawwaz Muslih (25031554126) |
| **Target Deliverable Utama** | Satu file Jupyter Notebook: `analisis_eeg.ipynb` (Python 3) |
| **Tech Stack** | Python 3, `mne`, `numpy`, `scipy.signal`, `pandas`, `matplotlib`, `collections`, `os`, `time` |
| **Pendekatan** | **100% DSP Murni (Tanpa Machine Learning)** dan **evaluasi visual + rata-rata/variasi (tanpa uji statistik inferensial lanjutan)** |

Dokumen ini merupakan panduan implementasi final untuk merefaktor dan menuntaskan `analisis_eeg.ipynb` agar sepenuhnya selaras dengan 8 tahap alur DSP, 8 visualisasi wajib, standar metodologi sinyal yang valid (tanpa *double-filtering* dan tanpa *stitching artifact*), serta standar penulisan kode Python yang bersih, ringkas, dan idiomatik.

## 2. Rumusan Masalah & Tujuan yang Harus Dijawab Notebook

Notebook wajib menjawab secara langsung 3 Rumusan Masalah (RM):

1. **RM 01 — Perbandingan Karakteristik & Kinerja Filter Digital:** Membandingkan **FIR (Hamming Window, orde 48 / 49 taps)** vs **IIR (Butterworth, orde 4 bandpass $\rightarrow$ 8 *poles* & 8 *zeros*)** pada rentang **0,5–45 Hz** ($f_s = 160\text{ Hz}$) ditinjau dari 4 ukuran: Respons Magnitudo, Respons Fase, Diagram *Pole-Zero*, dan Waktu Komputasi.
2. **RM 02 — Pola Power Spectral Density (PSD) Antar Kondisi Mental:** Memetakan sebaran nilai PSD metode Welch ($\mu\text{V}^2/\text{Hz}$) pada 5 pita EEG (**Delta, Theta, Alpha, Beta, Gamma**) untuk kondisi **Mata Terbuka (Run 1)**, **Mata Tertutup (Run 2)**, dan **Motor Imagery (Run 4, hanya segmen `T1` & `T2`)**.
3. **RM 03 — Efektivitas Deteksi Rule-Based & Konsistensi Multi-Subjek:** Mengevaluasi konsistensi aturan deteksi *rule-based* berbasis rasio pita PSD untuk membedakan 4 kondisi mental (**Rileks, Fokus, Aktif, Mengantuk**) secara transparan pada **20 subjek** (`S001`–`S020`).

## 3. Aturan Penulisan Kode (*Coding Style & Pythonic Guidelines*)

Seluruh kode di dalam `analisis_eeg.ipynb` wajib mengikuti prinsip **KISS (*Keep It Simple, Stupid*)** dan **9 standar penulisan kode Python yang rapi & efisien** berikut:

### A. Arsitektur Notebook
* **Prosedural Langsung per Sel:** Tulis alur analisis secara linier dari atas ke bawah dalam **satu file `analisis_eeg.ipynb`**. Dilarang membuat *class* OOP, *pipeline wrapper*, atau file `.py` terpisah.
* **Minimalisasi `def`:** Gunakan fungsi `def` hanya untuk blok logika yang benar-benar dipakai berulang (maksimal 2–3 helper pendek dan *self-contained*, seperti ekstraksi PSD 5 pita dan klasifikasi *rule-based*).
* **Idiomatik Library:** Manfaatkan fungsi bawaan `mne`, `scipy.signal`, `numpy`, dan `pandas` (termasuk *fallback* kompatibilitas NumPy: `trapezoid = getattr(np, "trapezoid", np.trapz)`).

### B. 9 Standar Penulisan Kode Python Wajib
1. **Gunakan *F-String* untuk Format Teks:** Wajib gunakan `f"..."` (bukan `.format()` atau `%`) untuk seluruh *logging*, `print`, dan judul/label grafik agar teks lebih bersih, cepat, dan mudah dibaca.
2. **Gunakan *Multiple Assignment* untuk Deklarasi Variabel:** Inisialisasi variabel terkait dalam satu baris (misal `low_cut, high_cut = 0.5, 45.0` atau `start, end = int(5 * sfreq), int(10 * sfreq)`) agar kode lebih ringkas.
3. **Gunakan *List Comprehension* untuk Loop Singkat:** Utamakan *list comprehension* (dan *dict comprehension*) untuk iterasi sederhana atau pembuatan daftar hasil agar lebih padat dan efisien dibanding loop `for` + `.append()` yang panjang.
4. **Gunakan `enumerate()` daripada `range(len(...))`:** Saat membutuhkan indeks dan elemen sekaligus (misalnya saat iterasi subplot atau daftar kondisi), gunakan `enumerate()` untuk mencegah kesalahan indeks dan meningkatkan keterbacaan.
5. **Gunakan `zip()` untuk Menggabungkan List:** Saat mengiterasi dua atau lebih daftar secara paralel (misalnya pasangan sumbu subplot, judul, dan data sinyal), gunakan `zip()` tanpa pengindeksan manual.
6. **Gunakan `lambda` untuk Fungsi Sederhana:** Gunakan ekspresi `lambda` untuk operasi satu baris yang ringkas (misalnya pada pengurutan, pemetaan kolom `DataFrame`, atau perhitungan rasio cepat) agar tidak memenuhi notebook dengan deklarasi `def` kecil.
7. **Gunakan `set()` untuk Menghilangkan Duplikasi:** Manfaatkan `set()` saat memverifikasi keunikan nilai (misalnya memastikan seluruh subjek memiliki `sfreq` tunggal atau mengecek daftar anotasi unik pada Run 4) tanpa loop tambahan.
8. **Gunakan `defaultdict` untuk Penghitungan & Pengelompokan Otomatis:** Import `from collections import defaultdict` untuk pelacakan hitungan (misalnya rekap jumlah deteksi kondisi mental per kategori atau pengelompokan hasil lintas subjek) tanpa pengecekan manual kunci awal.
9. **Gunakan `try-except` untuk Penanganan Error:** Tangani potensi kegagalan secara fleksibel menggunakan blok `try-except` alih-alih pengecekan `if` berlapis yang kaku.

## 4. Audit Kode Lama & Perbaikan Wajib (*Refactor Existing Cells*)

Sebelum melanjutkan ke Tahap 04–08, lakukan **6 perbaikan wajib** pada sel yang sudah ada di `analisis_eeg.ipynb`:

1. **Perbaikan Bug Kritis `signal.butter`:**
   * Lama: `a_iir, b_iir = signal.butter(...)` *(urutan return tertukar)*.
   * Baru: `b_iir, a_iir = signal.butter(N=4, Wn=[0.5, 45.0], btype='bandpass', fs=sfreq)`.
2. **Sinkronisasi Rentang Cutoff Perbandingan Filter (Tahap 03):**
   * Ubah `low_cut, high_cut` dari `8.0, 13.0` menjadi **`0.5, 45.0`** ($f_s = 160.0\text{ Hz}$) agar sesuai spesifikasi Slide 8.
3. **Hilangkan *Double-Filtering* pada Tahap 02:**
   * Lama: `clean_data` menerapkan `notch_filter(60.0)` **dan** `filter(0.5, 45.0)` bawaan MNE.
   * Baru: Tahap 02 hanya menerapkan **Notch Filter 60 Hz** (`notched_data`). Selanjutnya, bandpass **0,5–45 Hz** diterapkan secara paralel menggunakan **FIR Hamming (48)** dan **IIR Butterworth (4)** dari `scipy.signal` agar komparasi PSD FIR vs IIR benar-benar adil.
4. **Perbaikan Visualisasi 1 (Sinyal Mentah) & Ringkasan Dataset:**
   * Ambil sinyal langsung dari **`raw_data`** (bukan `clean_data`).
   * Tampilkan sebagai **3 subplot vertikal terpisah** (`open` kanal `O1`, `closed` kanal `O1`, `mi` kanal `C3`, potongan 5 detik `5–10 s`) agar perbedaan *DC offset* pada sinyal mentah tidak saling menindih.
   * Perbaiki typo `"Amlitudo (uV)"` $\rightarrow$ `"Amplitudo (uV)"`, encoding `8-13 Hz`, dan lengkapi `print` ringkasan Tahap 01 agar turut menampilkan `dur_mi`.
5. **Segmentasi `T1` & `T2` Run 4 Tanpa *Stitching Artifact*:**
   * Terapkan Notch 60 Hz + Bandpass 0,5–45 Hz pada sinyal Run 4 yang masih **utuh terlebih dahulu**.
   * Simpan array hasil filter kembali ke salinan objek `Raw` (dalam satuan asli **Volt**) agar anotasi `T1`/`T2` tetap menempel, lalu potong menggunakan `mne.Epochs` dengan parameter terkunci: **`tmin=0.0, tmax=4.0, baseline=None, preload=True`** ($641$ sampel per epoch).
   * **Dilarang** menyambung (*concatenate*) potongan non-kontinu sebelum FFT/Welch karena memicu *spectral leakage*. Hitung FFT dan PSD Welch **per epoch**, lalu rata-ratakan antar epoch.
6. **Penataan Ulang Urutan Cell:**
   * Pindahkan sel Spektrum FFT (**Visualisasi 4**) ke **Tahap 05** (setelah Pemisahan 5 Pita) agar urutan notebook 100% mengikuti 8 tahap di Slide 7 dan Slide 11.

## 5. Spesifikasi Dataset & Pemetaan Kanal Fokus

* **Sumber Dataset:** PhysioNet `eegmmidb v1.0.0` via `mne.datasets.eegbci.load_data`.
* **Sampling Rate:** $f_s = 160.0\text{ Hz}$, format `EDF+`.
* **Jumlah Subjek:** 20 subjek (`S001`–`S020`), disimpan lokal di `os.path.join(os.getcwd(), 'data')` dengan mekanisme *retry* 3x (`try-except`) tanpa mengunduh ulang file lokal yang sudah ada.
* **Pemetaan Kanal Fokus (Sistem 10-10 — 5 Kanal):**

| Kondisi / Sesi | Run | Segmen Data | Kanal Fokus | Tujuan Pengamatan |
| :--- | :--- | :--- | :--- | :--- |
| **Mata Terbuka** | Run 1 | Rekaman dasar (~1 menit) | `O1, Oz, O2` (Oksipital) | Baseline visual aktif (*alpha blocking*) |
| **Mata Tertutup** | Run 2 | Rekaman dasar (~1 menit) | `O1, Oz, O2` (Oksipital) | Peningkatan dominasi Alpha (8–13 Hz) |
| **Motor Imagery** | Run 4 | **Epoch `T1` & `T2` (`0.0–4.0 s`)** tanpa `T0` | `C3, C4` (Motorik) | Aktivitas imajinasi gerak & dinamika Beta/Alpha |

## 6. Spesifikasi Fungsional: 8 Tahap Alur Eksekusi Notebook

### Tahap 01 — Load Data EEG & Ringkasan Dataset
* Muat `S001`–`S020` untuk Run `[1, 2, 4]`, jalankan `eegbci.standardize(raw)`, dan `raw.pick(['O1', 'Oz', 'O2', 'C3', 'C4'])`.
* Cetak tabel verifikasi ringkas menggunakan *f-string* (termasuk durasi `open`, `closed`, dan `mi`) serta verifikasi keunikan `sfreq` menggunakan `set()`.
* **Output Wajib — Visualisasi 1:** 3 subplot vertikal sinyal EEG **mentah** (`raw_data`) potongan 5 detik (`5–10 s`, satuan $\mu\text{V}$) untuk subjek sampel `S001`: `open (O1)`, `closed (O1)`, dan `mi (C3)`.

### Tahap 02 — Preprocessing (Notch 60 Hz) & Verifikasi Anotasi Run 4
* Terapkan `notch_filter(freqs=60.0)` pada seluruh 20 subjek dan simpan ke `notched_data`.
* Periksa anotasi pada Run 4 (`T0`, `T1`, `T2`) menggunakan `mne.events_from_annotations()` dan cetak jumlah event aktif `T1` & `T2` per subjek untuk verifikasi.

### Tahap 03 — Perancangan & Perbandingan Filter Digital (FIR vs IIR)
* Rancang kedua filter bandpass **0,5–45,0 Hz** ($f_s = 160.0\text{ Hz}$):
  * **FIR Hamming (Orde 48):** `b_fir = signal.firwin(49, [0.5, 45.0], window='hamming', pass_zero=False, fs=sfreq)`, `a_fir = np.array([1.0])`.
  * **IIR Butterworth (Orde 4):** `b_iir, a_iir = signal.butter(4, [0.5, 45.0], btype='bandpass', fs=sfreq)`.
* Verifikasi dan cetak: jumlah koefisien (`b`, `a`), jumlah *zeros* & *poles*, nilai maksimum $\vert p_{\text{IIR}} \vert < 1.0$ (bukti stabilitas BIBO), serta benchmark waktu komputasi 200 iterasi `signal.lfilter` menggunakan `time.perf_counter()`.
* Terapkan kedua filter (`signal.filtfilt` untuk *zero-phase*) ke `raw.get_data()` (satuan asli **Volt**) dari `notched_data` secara paralel, lalu simpan kembali ke salinan objek `Raw` (`raw_filt = raw.copy(); raw_filt._data = filtered_data`) agar anotasi tetap terjaga. *(Jangan gunakan `units='uV'` saat menyimpan kembali ke `_data` untuk menghindari konversi satuan ganda; panggil `get_data(units='uV')` hanya saat ekstraksi untuk plotting, FFT, dan Welch PSD).*
* Potong epoch aktif `T1` & `T2` pada Run 4 yang sudah terfilter menggunakan `mne.Epochs(..., tmin=0.0, tmax=4.0, baseline=None, preload=True)` sehingga menghasilkan $641$ sampel per epoch (epoch terakhir yang terpotong di ujung rekaman akan otomatis dibuang oleh MNE).
* **Output Wajib — Visualisasi 2:** Subplot perbandingan **Respons Magnitudo (dB, 0–80 Hz)** dan **Respons Fase Passband (*unwrapped* radian, 0–45 Hz)** antara FIR Hamming (48) vs IIR Butterworth (4).
* **Output Wajib — Visualisasi 3:** Diagram **Pole-Zero** berdampingan (`FIR All-Zero` vs `IIR Butterworth`) lengkap dengan *Unit Circle*.

### Tahap 04 — Pemisahan 5 Pita Frekuensi EEG
* Definisikan kamus 5 pita standar EEG (Chaddad et al., 2023; batas atas Gamma 45 Hz):

| Pita EEG | Rentang Frekuensi | Kondisi Mental Utama | Kanal Fokus |
| :--- | :--- | :--- | :--- |
| **Delta** | 0,5 – 4 Hz | Tidur dalam & aktivitas otak lambat | Oksipital / Motorik |
| **Theta** | 4 – 8 Hz | Mengantuk, relaksasi dalam, meditasi | Oksipital / Motorik |
| **Alpha** | 8 – 13 Hz | Rileks saat mata tertutup (*alpha blocking*) | `O1, Oz, O2` |
| **Beta** | 13 – 30 Hz | Fokus aktif & imajinasi gerak (*motor imagery*) | `C3, C4` |
| **Gamma** | 30 – 45 Hz | Pemrosesan kognitif & konsentrasi tinggi | Oksipital / Motorik |

* Pisahkan sinyal terfilter pada subjek sampel (`S001`) ke dalam 5 sub-pita tersebut menggunakan **IIR Butterworth orde 4 dalam bentuk SOS** (`signal.butter(4, [low, high], btype='bandpass', fs=sfreq, output='sos')` + `signal.sosfiltfilt`) agar numerik tetap stabil pada pita sempit seperti Delta ($0{,}5\text{–}4\text{ Hz}$) — *karena FIR orde 48 pada $f_s=160\text{ Hz}$ memiliki transition band $\approx 11\text{ Hz}$ yang terlalu lebar untuk sub-pita sempit*. Tampilkan 1 plot verifikasi domain waktu untuk kelima pita (Delta–Gamma).

### Tahap 05 — Transformasi Fourier (FFT)
* Hitung spektrum amplitudo satu sisi (`np.fft.rfft`, `np.fft.rfftfreq`, normalisasi $(2/N) \cdot \vert \text{FFT} \vert$) pada subjek sampel `S001` (input dalam $\mu\text{V}$):
  * `open` & `closed`: rata-rata spektrum kanal oksipital (`O1, Oz, O2`).
  * `mi`: rata-rata spektrum antar epoch `T1`/`T2` pada kanal motorik (`C3, C4`).
* **Output Wajib — Visualisasi 4:** Grafik spektrum amplitudo FFT (0–45 Hz) ketiga kondisi dengan *highlight* pita Alpha (8–13 Hz) dan Beta (13–30 Hz).

### Tahap 06 — Perhitungan PSD Welch & Kekuatan Pita Frekuensi
* Hitung **PSD Welch** menggunakan `scipy.signal.welch` dengan parameter terkunci dan seragam untuk semua kondisi:
  * `fs = 160.0`, `window = 'hann'`, **`nperseg = 256`**, **`noverlap = 128`** (**overlap 50%**, resolusi $\Delta f = 0{,}625\text{ Hz}$).
  * Parameter ini menjamin terbentuknya **4 segmen overlap 50%** di dalam setiap epoch Run 4 ($641$ sampel) serta sumbu frekuensi yang 100% seragam untuk Run 1, Run 2, dan Run 4 di Visualisasi 5.
  * Input wajib dalam satuan $\mu\text{V}$ (`get_data(units='uV')`) agar output PSD bersatuan $\mu\text{V}^2/\text{Hz}$.
  * Untuk `mi`, hitung Welch PSD **per epoch `T1`/`T2`** lalu rata-ratakan hasilnya antar epoch dan antar kanal (`C3, C4`).
* Hitung integrasi daya absolut (`trapezoid(psd[mask], freqs[mask])`), rata-rata PSD pita, dan daya relatif (%) untuk 5 pita pada hasil filter **FIR** dan **IIR**.
* **Output Wajib — Visualisasi 5:** Kurva **PSD Welch gabungan 3 kondisi** (0–45 Hz, $\mu\text{V}^2/\text{Hz}$) dalam satu grafik perbandingan dengan *shading* 5 pita EEG.
* **Output Wajib — Visualisasi 6:** *Grouped bar chart* **kekuatan daya 5 pita (Delta–Gamma)** untuk ketiga kondisi (disertai ringkasan komparasi FIR vs IIR).

### Tahap 07 — Deteksi Kondisi Mental Berbasis Aturan (*Rule-Based*)
* Definisikan konfigurasi ambang batas secara eksplisit di satu dictionary `RULES_CONFIG` di awal sel agar 100% transparan dan mudah dikalibrasi berdasarkan distribusi rasio aktual 20 subjek.
* **Urutan Prioritas Evaluasi `if-elif-else` (Terkunci agar tidak tumpang tindih):**
  1. **`if` Mengantuk (Indikator Tambahan):** `Theta_rel >= T_theta` **dan** `Theta > Alpha` (dikalibrasi agar tidak keliru menimpa kondisi *Rileks*/*Fokus* pada data normal).
  2. **`elif` Rileks:** `Alpha / Beta >= T_rileks` (khas dominasi Alpha pada kanal oksipital saat Mata Tertutup).
  3. **`elif` Aktif (Motor Imagery):** `Beta / Alpha >= T_aktif` (dominasi/peningkatan relatif daya Beta terhadap Alpha pada kanal motorik `C3, C4`).
  4. **`else` Fokus:** Kondisi supresi Alpha (*alpha blocking*) dengan rasio `Alpha / Beta` berada di antara $1 / T_{\text{aktif}}$ dan $T_{\text{rileks}}$ (khas Mata Terbuka).
* **Syarat Matematis Pengaman:** Pastikan nilai ambang batas di `RULES_CONFIG` memenuhi $T_{\text{rileks}} \times T_{\text{aktif}} > 1$ (ekuivalen $T_{\text{rileks}} > 1 / T_{\text{aktif}}$) agar zona *Rileks*, *Fokus*, dan *Aktif* saling lepas.
* Gunakan `defaultdict(int)` untuk menghitung distribusi label hasil deteksi dan cetak fitur rasio (`Alpha/Beta`, `Beta/Alpha`, `Theta_rel`) serta status prediksi.
* **Output Wajib — Visualisasi 7:** Grafik **indikator kondisi mental *rule-based*** yang memplot skor rasio fitur PSD terhadap garis ambang batas (*threshold*) beserta label status yang terdeteksi (`Rileks`, `Fokus`, `Aktif`, `Mengantuk`).

### Tahap 08 — Validasi Multi-Subjek (20 Subjek) & Ringkasan Akhir
* Jalankan ekstraksi Welch PSD (FIR & IIR) serta deteksi *rule-based* untuk seluruh **20 subjek** (`S001`–`S020`) dan simpan ke `df_results` (`pandas.DataFrame`).
* Tampilkan 2 tabel ringkasan akhir:
  1. Rata-rata (`mean`) dan standar deviasi (`std`) daya 5 pita EEG pada 3 kondisi (FIR vs IIR).
  2. Persentase konsistensi deteksi *rule-based* antar 20 subjek (termasuk berapa % subjek yang mengalami lonjakan Alpha saat Mata Tertutup vs Mata Terbuka, serta perbandingan konsistensi FIR vs IIR).
* **Output Wajib — Visualisasi 8:** Grafik **perbandingan hasil antar 20 subjek (`S001`–`S020`)** yang menampilkan sebaran daya/rasio Alpha–Beta lintas subjek beserta garis rata-rata dan rekap konsistensi deteksi *rule-based*.

## 7. Checklist 8 Visualisasi Wajib & Standar Kualitas Plot

Setiap plot wajib memiliki judul bernomor (`Visualisasi 1`–`Visualisasi 8`), label sumbu bersatuan ($\mu\text{V}$, Hz, dB, rad, $\mu\text{V}^2/\text{Hz}$), legenda rapi, grid tipis (`alpha=0.3`), dan palet warna konsisten dengan PPT (*navy* `#1B365D`, *crimson* `#9E2A2B`, *steel blue* `#4A7C9B`, *slate gray* `#64748B`):

| No | Nama Visualisasi | Tahap | Isi Utama |
| :--- | :--- | :--- | :--- |
| **Visualisasi 1** | Grafik Sinyal Mentah (Domain Waktu) | Tahap 01 | 3 subplot vertikal `raw_data` (`open` O1, `closed` O1, `mi` C3), 5 detik, $\mu\text{V}$ |
| **Visualisasi 2** | Grafik Respons Frekuensi & Fase | Tahap 03 | Magnitudo (dB, 0–80 Hz) & Fase Passband (rad, 0–45 Hz) FIR vs IIR pada 0,5–45 Hz |
| **Visualisasi 3** | Diagram Pole-Zero FIR vs IIR | Tahap 03 | Bidang-Z + Unit Circle: FIR (48 zeros, poles di 0,0) vs IIR (8 zeros, 8 poles) |
| **Visualisasi 4** | Spektrum Amplitudo FFT | Tahap 05 | Spektrum FFT (0–45 Hz) 3 kondisi dengan highlight pita Alpha & Beta |
| **Visualisasi 5** | Kurva PSD Welch Gabungan | Tahap 06 | Kurva PSD Welch ($\mu\text{V}^2/\text{Hz}$, 0–45 Hz, `nperseg=256`) 3 kondisi dalam 1 grafik |
| **Visualisasi 6** | Grafik Batang Daya 5 Pita | Tahap 06 | *Grouped bar chart* kekuatan daya Delta–Gamma antar 3 kondisi |
| **Visualisasi 7** | Indikator Kondisi Mental Rule-Based | Tahap 07 | Skor rasio PSD vs ambang batas & klasifikasi 4 status mental |
| **Visualisasi 8** | Grafik Perbandingan Antar Subjek | Tahap 08 | Sebaran & rata-rata hasil 20 subjek (`S001`–`S020`) untuk validasi konsistensi |

## 8. Batasan Ruang Lingkup & Kriteria Penerimaan (*Acceptance Criteria*)

* **Batasan:** Tidak menggunakan *Machine Learning/Deep Learning*, tidak menggunakan uji statistik inferensial lanjutan (cukup visual, `mean`, `std`, dan % konsistensi), serta dashboard web interaktif bersifat opsional di luar scope notebook utama.
* **Kriteria Penerimaan:**
  1. Seluruh sel di `analisis_eeg.ipynb` berjalan mulus dengan *Restart & Run All* tanpa error.
  2. Kode mematuhi prinsip **KISS prosedural per sel** serta menerapkan **9 standar penulisan kode Python** (*f-string*, *multiple assignment*, *list comprehension*, `enumerate()`, `zip()`, `lambda`, `set()`, `defaultdict`, `try-except`).
  3. Bug `b_iir, a_iir` diperbaiki, seluruh *pole* IIR berada di dalam *unit circle* ($\vert p \vert < 1$), dan tidak ada *double-filtering* antara MNE dan `scipy.signal`.
  4. Run 4 difilter utuh dulu (dalam satuan Volt), disimpan ke salinan `Raw`, lalu dipotong menjadi epoch `T1` & `T2` (`tmin=0.0, tmax=4.0, baseline=None, preload=True`) tanpa `T0` dan tanpa *stitching artifact*.
  5. Welch PSD menggunakan `nperseg=256, noverlap=128` secara seragam di semua kondisi, dan pemisahan 5 sub-pita Tahap 04 menggunakan IIR Butterworth orde 4 (`sosfiltfilt`).
  6. Klasifikasi *rule-based* Tahap 07 mengikuti urutan prioritas terkunci (`Mengantuk` $\rightarrow$ `Rileks` $\rightarrow$ `Aktif` $\rightarrow$ `Fokus`) dengan $T_{\text{rileks}} \times T_{\text{aktif}} > 1$.
  7. Kedelapan visualisasi wajib tampil rapi, bersatuan lengkap, dan bebas kesalahan encoding/typo.
  8. Ringkasan 20 subjek menyajikan perbandingan FIR vs IIR dan konsistensi deteksi *rule-based* secara transparan.