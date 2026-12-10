# Dokumentasi Dataset Kualitas Air Minum (`02-Dataset/`)

## 1. Sumber dan Identitas Dataset
- **Nama Dataset:** Water Potability (`Watera.csv`)
- **Sumber Publik:** Kaggle — [`developerghost/water-potability`](https://www.kaggle.com/datasets/developerghost/water-potability)
- **File Mentah:** `water_quality_raw.csv` (diunduh langsung dari `Watera.csv` tanpa modifikasi)
- **File Bersih (Pra-Imputasi):** `water_quality_clean.csv` (tervalidasi tipe numerik, bebas duplikat, disimpan sebelum imputasi/skala guna mencegah *data leakage* saat *train-val-test split*)
- **Lisensi / Penggunaan:** Sumber terbuka publik untuk keperluan riset akademik non-komersial.

## 2. Ringkasan Audit Kualitas Data
Berdasarkan audit otomatis melalui `03-Code/01_eda_preprocessing.py`:

| Metrik Audit | Nilai |
|---|---|
| Total Baris (Observasi) | **100.000** (memenuhi syarat mutlak >= 10.000 baris) |
| Jumlah Fitur Prediktor | **9 parameter fisik-kimia air** |
| Variabel Target | `potability` (Biner: `0` = Tidak Layak Minum, `1` = Layak Minum) |
| Jumlah Duplikat Eksak | **0 baris (0,00%)** |
| Total Sel *Missing Values* | **7.916 sel** pada 4 kolom fitur |
| Kelas `0` (Tidak Layak Minum) | **92.384 baris (92,38%)** |
| Kelas `1` (Layak Minum) | **7.616 baris (7,62%)** |
| Rasio Ketimpangan Kelas (*Imbalance Ratio*) | **12,13 : 1** |

## 3. Deskripsi Fitur, Missing Values, dan Statistik Deskriptif

| Fitur | Satuan / Keterangan | Acuan WHO | Missing (n / %) | Min | Median | Mean | Max | Std |
|---|---|---|---|---:|---:|---:|---:|---:|
| `ph` | Derajat keasaman (0–14) | 6,5 – 8,5 | 3.121 (3,12%) | 5,00 | 7,24 | 7,25 | 9,99 | 1,00 |
| `hardness` | Kesadahan air (mg/L CaCO3) | <= 500 mg/L | 0 (0,00%) | 0,00 | 271,08 | 309,21 | 1099,99 | 222,32 |
| `tds` | Total Dissolved Solids (ppm / mg/L) | <= 1.000 mg/L (ideal <= 600) | 2.384 (2,38%) | 0,03 | 270,16 | 330,22 | 1099,99 | 246,04 |
| `chlorine` | Kadar klorin/disinfektan (ppm / mg/L) | <= 5 mg/L (ideal <= 4) | 0 (0,00%) | 0,00 | 2,41 | 2,50 | 8,99 | 1,62 |
| `sulfate` | Kadar sulfat terlarut (mg/L) | <= 250 mg/L | 813 (0,81%) | 0,00 | 237,05 | 252,96 | 799,97 | 152,96 |
| `conductivity` | Konduktivitas listrik (µS/cm) | <= 400 µS/cm (WHO) | 1.598 (1,60%) | 0,04 | 1438,57 | 2008,13 | 39961,99 | 4028,65 |
| `organic_carbon` | Total Organic Carbon (ppm / mg/L) | <= 2–4 mg/L (air olahan) | 0 (0,00%) | 0,00 | 7,30 | 7,20 | 17,99 | 3,51 |
| `trihalomethanes` | Trihalometana (µg/L) | <= 80 µg/L | 0 (0,00%) | 0,00 | 68,01 | 72,74 | 229,96 | 50,39 |
| `turbidity` | Kekeruhan air (NTU) | <= 5 NTU (ideal <= 1 NTU) | 0 (0,00%) | 0,00 | 2,66 | 3,14 | 13,99 | 2,42 |

## 4. Kebijakan Anti-Data Leakage
File `water_quality_clean.csv` **sengaja mempertahankan nilai kosong (*missing values*)** agar proses imputasi (`SimpleImputer(strategy='median')`), standardisasi (`StandardScaler`), dan *oversampling* (`SMOTE`) hanya dilakukan (*fit*) pada **Train Set (70%)** setelah *Stratified Split* (70/15/15). Dengan demikian, tidak ada informasi distribusi dari Validation Set maupun Test Set yang bocor ke proses pelatihan model.
