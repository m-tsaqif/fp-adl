# Analisis & Perbaikan: Exogenous-Aware Learnable-Boundary Adaptive PatchTST

Dokumen ini memuat analisis untuk rencana Final Project ADL, *"Learnable Adaptive PatchTST for Global Long-Term Solar Energy Forecasting with Exogenous Variables"*.

**File yang dihasilkan**

| File | Isi |
|---|---|
| `adaptive_patchtst_architecture_improved_a.svg` | Gambar detail (a): overview input–output |
| `adaptive_patchtst_architecture_improved_b.svg` | Gambar detail (b): 6 tahap, objective, legenda, notasi |
| `adaptive_patchtst_architecture_simple_improved.svg` | Gambar sederhana dengan alur vertikal ala paper |

---

## 1. Ringkasan

1. **Arsitektur awal bisa dibangun, tetapi tidak akan belajar seperti yang diklaim.** Ada dua cacat utama.
   - Jalur gradien ke *boundary predictor* putus, karena segmentasi dari `b` yang biner tidak dapat diturunkan.
   - Variabel eksogen hanya masuk ke penentu batas patch. Variabel itu tidak pernah sampai ke Transformer atau ke head peramalan.
2. **Perbaikan inti ada tiga.**
   - Gumbel + STE diganti dengan **batas monoton yang dapat diturunkan (inverse-CDF dari densitas terbatas)**.
   - Variabel eksogen dimasukkan ke jalur peramalan lewat **fusi eksogen yang sejajar per patch**.
   - Ditambahkan **decoder horizon** yang memakai **kovariat masa depan** (NWP/kalender) sebagai *query*.
3. **Dataset SolarMagix cukup hanya untuk konfigurasi kecil (±0,17 M parameter).** Konfigurasi itu sebaiknya dilatih di **level inverter** sebagai model global, lalu dievaluasi di level inverter dan stasiun. Konfigurasi bawaan PatchTST (0,6 M sampai 2,3 M parameter) terlalu besar, terutama di level stasiun. Disarankan juga dataset kedua yang mencakup 2 tahun penuh (lihat §5.5).
4. **Peringatan riset.** Zucchi dkk. (arXiv 2606.04074, v2 Okt 2026) melaporkan bahwa adaptive patching *"no consistent advantage"* dibanding patch seragam yang sudah di-tuning. Desain perbaikan sudah mengantisipasi hal ini (lihat §3.6). Namun hampir pasti peningkatan terbesar akan datang dari mekanisme eksogen dan kovariat masa depan, bukan dari batas adaptif. Narasi kontribusi perlu disesuaikan.

---

## 2. Analisis Kelayakan Arsitektur Awal

| # | Masalah | Tingkat | Penjelasan |
|---|---|---|---|
| K1 | **Gradien ke boundary predictor putus** | Kritis | `b ∈ {0,1}` lalu `A = one-hot(cumsum(b))`. Operasi indeks/one-hot punya turunan nol hampir di mana-mana, sehingga ∂ℒ_forecast/∂u ≈ 0. STE hanya bekerja jika ada jalur pengganti yang dapat diturunkan dari `b` ke loss, dan di gambar jalur itu tidak ada. Akibatnya predictor hanya belajar dari ℒ_budget/ℒ_boundary, bukan dari akurasi ramalan. |
| K2 | **Length limits P_min ≤ p_n ≤ P_max dengan threshold** | Tinggi | Menegakkan panjang minimum/maksimum pada Bernoulli per-timestep butuh *scan* sekuensial pasca-threshold, yang tidak dapat diturunkan. Akibatnya `b̃` saat training berbeda dengan `b` yang dipakai, dan bias STE makin besar. |
| K3 | **Eksogen tidak sampai ke peramalan** | Kritis (klaim riset) | Tahap 4–6 hanya menerima `x̃^(y)`. Informasi cuaca hanya berpengaruh lewat *posisi* N batas, yaitu kanal informasi beberapa bit saja. Research gap "PatchTST tidak memodelkan pengaruh eksogen" jadi **tidak terjawab**. |
| K4 | **N variabel + pad + Flatten-Linear head** | Tinggi | Pada patch adaptif, slot ke-n mewakili rentang waktu yang berbeda di tiap sampel, sehingga bobot head linear per slot tidak konsisten secara semantik. Parameternya juga meledak (D·N_max·T): 0,9 M untuk T=168 dan 1,8 M untuk L=336. |
| K5 | **Masked pooling** | Sedang | Jika berupa *mean*, bentuk di dalam patch hilang (padahal itu keunggulan utama patching). Jika berupa zero-pad ke P_max, indeks ke-j berarti posisi relatif yang berbeda untuk patch dengan panjang berbeda. |
| K6 | **Position embedding berbasis indeks n** | Sedang | Untuk patch dengan panjang bervariasi, patch ke-n tidak berada pada waktu yang sama antar-sampel. Posisi seharusnya berbasis waktu kontinu (pusat patch), dan untuk PV juga fase jam-harian. |
| K7 | **RevIN pada eksogen; tanpa kovariat masa depan; tanpa normalisasi kapasitas** | Tinggi (akurasi) | RevIN menghapus level absolut iradiansi, padahal minggu cerah dan mendung harus dapat dibedakan. Prediktor terkuat untuk PV adalah *ramalan cuaca untuk horizon* (NWP), dan itu belum ada. Model global lintas stasiun/inverter butuh target dibagi kapasitas (kWp). |
| K8 | **Banyak hyperparameter stokastik** | Sedang | τ (annealing), threshold, P_min, P_max, λ_budget, dan λ_boundary pada data kecil membuat varians antar-seed tinggi dan sulit direplikasi. |

**Kesimpulan kelayakan:** secara teknis bisa diimplementasikan (PyTorch). Namun bentuk saat ini praktis setara dengan PatchTST yang posisi patch-nya acak, dan eksogennya hampir tidak berpengaruh. Perbaikan di §3 diperlukan sebelum eksperimen.

---

## 3. Arsitektur yang Diperbaiki

Lihat `adaptive_patchtst_architecture_improved_a.svg` dan `adaptive_patchtst_architecture_improved_b.svg` (detail) dan `adaptive_patchtst_architecture_simple_improved.svg` (sederhana).

### 3.1 Tahap 1: Input & Normalisasi
- Target: `x^(y) = P / kWp` (capacity factor), lalu **RevIN** (μ, σ disimpan untuk tahap 6).
- Eksogen masa lalu `X^(e)` (6 variabel cuaca) dan kovariat masa depan `X^(f)`: **z-score global** dengan statistik train. Level absolut tetap terjaga, dan statistik yang sama dipakai untuk masa lalu dan masa depan.
- Fitur kalender/surya `C` (deterministik, dihitung dengan pvlib): sin/cos jam, sin/cos hari-dalam-tahun, elevasi matahari, GHI clear-sky.

### 3.2 Tahap 2: Exogenous-Aware Boundary Predictor
- Dua encoder 1D-CNN (target; eksogen + C), lalu **gated cross-attention**: `H_f = H^(y) + g ⊙ Attn(Q=H^(y), K,V=H^(e))`, dengan `g = σ(W_g[H^(y);H^(e)])`.
- Head 1×1 Conv menghasilkan `u ∈ ℝ^{1×L}`. Ini tetap sama seperti desain awal, tetapi `u` kini ditafsirkan sebagai **intensitas resolusi**, bukan logit Bernoulli.

### 3.3 Tahap 3: Monotone Differentiable Boundaries (pengganti Gumbel + STE)

```
d_t = a + σ(u_t)                       (a > 0, densitas terbatas)
F(t) = Σ_{s≤t} d_s / Σ_s d_s            (CDF, linear sepotong-sepotong)
e_n = F⁻¹(n/N),  n = 0..N               (0 = e_0 < e_1 < … < e_N = L)
ℓ_n = e_n − e_{n−1}
```

Sifat yang **dijamin secara konstruksi** (tanpa threshold atau aturan pasca-proses):
- **Monoton dan menutup penuh:** tidak ada celah, tidak ada tumpang tindih, dan jumlah panjang = L.
- **Batas panjang:** karena `a ≤ d_t ≤ a+1`, maka `(L/N)·a/(a+1) ≤ ℓ_n ≤ (L/N)·(a+1)/a`.
  Contoh: L=168, N=14, a=1 memberi ℓ_n ∈ [6, 24] jam.
- **Nested PatchTST:** u ≡ 0 berarti patch seragam L/N. Dengan inisialisasi head = 0, model **mulai tepat dari PatchTST** dan hanya menyimpang jika data mendukung.
- **Sepenuhnya dapat diturunkan:** e_n adalah fungsi halus dari u, sehingga tidak perlu noise Gumbel, STE, atau annealing τ.
- Interpretasi PV: malam hari (datar 0) dan hari cerah mendapat patch panjang, sedangkan transisi berawan, sunrise, dan sunset mendapat patch pendek. Gambar (b) tahap 3 menunjukkan contoh ini.

### 3.4 Tahap 4: Patch-Aligned Exogenous Fusion
- **Resampling yang dapat diturunkan:** setiap patch [e_{n−1}, e_n] diambil ulang menjadi P_r titik dengan *area interpolation* (rata-rata sub-interval via integral kumulatif). Cara ini *anti-aliasing*, dan gradien mengalir ke e_n seperti pada Spatial Transformer Networks.
- **Batas yang sama dipakai untuk target dan semua kanal eksogen**, sehingga token sejajar dalam waktu.
- Token: `z_n = W_y x_p,n + γ_n ⊙ Σ_j α_{n,j} W_j X_p,n,j`, dengan α = *variable selection* (softmax, gaya TFT). α juga memberi **interpretabilitas pentingnya tiap variabel cuaca per patch**, yang menarik untuk analisis statistik.
- Ditambah **duration embedding MLP(ℓ_n)** (kontinu, ikut mengalirkan gradien) dan **time PE kontinu** (pusat c_n + fase jam). Token seri **[S]** (ID inverter/stasiun, kWp) ditambahkan di depan agar menjadi model global.
- N tetap, sehingga tidak perlu padding atau key-padding mask.

### 3.5 Tahap 5–6: Encoder + Exogenous-Aware Horizon Decoder
- Encoder: Transformer pre-LN dengan N_e lapis atas N+1 token, yang menghasilkan memory Z.
- Decoder: horizon dipecah menjadi M = T/P_out patch tetap. Query `Q_0` = embedding dari `X^(f)` + `C_fut` masa depan. Lalu N_d × [self-attention, **cross-attention ke Z**, FFN], diikuti linear D→P_out (dipakai bersama).
- Head ini menggantikan Flatten-Linear, sehingga **tidak bergantung pada slot**. Jumlah parameternya juga tidak tumbuh dengan T.
- Pasca-proses: inverse RevIN, lalu **batasan fisik** (ŷ ≥ 0, dan ŷ = 0 saat elevasi matahari ≤ 0).
- Tanpa NWP (setting LTSF murni), query dibangun dari `C_fut` saja, dan arsitektur tetap berjalan.

### 3.6 Objective

```
ℒ = ℒ_forecast + λ1·ℒ_TV + λ2·ℒ_prior
ℒ_forecast : MSE/Huber (opsional dibobot jam siang)
ℒ_TV       : mean_t |u_{t+1} − u_t|        → batas stabil, tidak "bergetar"
ℒ_prior    : KL(d̄ ‖ Uniform)               → membatasi redistribusi resolusi
```

ℒ_budget tidak diperlukan lagi karena N tetap. ℒ_prior dan `a` secara eksplisit mengendalikan **seberapa banyak resolusi diredistribusi**, yaitu mode kegagalan yang diidentifikasi Zucchi dkk. (2026): alokasi yang benar urutannya pun bisa memperburuk loss jika redistribusinya terlalu besar.

### 3.7 Sketsa implementasi inti (PyTorch)

```python
def monotone_boundaries(u, N, a=1.0):           # u: (B, L)
    d = a + torch.sigmoid(u)                     # (B, L)
    cdf = F.pad(torch.cumsum(d, -1), (1, 0))     # (B, L+1), cdf[:,0]=0
    cdf = cdf / cdf[:, -1:]
    q = torch.linspace(0, 1, N + 1, device=u.device).expand(u.size(0), -1).contiguous()
    k = torch.searchsorted(cdf, q, right=True).clamp(1, cdf.size(1) - 1)
    c0, c1 = cdf.gather(1, k - 1), cdf.gather(1, k)
    e = (k - 1) + (q - c0) / (c1 - c0 + 1e-8)    # dapat diturunkan thd d via c0, c1
    return e                                      # (B, N+1), e[:,0]=0, e[:,-1]=L

def area_resample(x, e, Pr):                     # x: (B, C, L), e: (B, N+1)
    X = F.pad(torch.cumsum(x, -1), (1, 0))       # integral kumulatif (B, C, L+1)
    s = torch.linspace(0, 1, Pr + 1, device=x.device)
    t = e[:, :-1, None] + (e[:, 1:] - e[:, :-1])[..., None] * s      # (B, N, Pr+1)
    Xt = interp1d(X, t)                          # interpolasi linear pada X (B, C, N, Pr+1)
    return (Xt[..., 1:] - Xt[..., :-1]) / (t[..., 1:] - t[..., :-1]).unsqueeze(1)  # (B,C,N,Pr)
```

---

## 4. Evaluasi Gambar Arsitektur Awal

| Lokasi | Temuan | Status di gambar baru |
|---|---|---|
| (a) vs (b) | Overview menggambar eksogen masuk ke *backbone*, tetapi detail (b) hanya ke boundary predictor. Ini **tidak konsisten**. | Eksogen ditampilkan eksplisit ke encoder (tahap 4) dan decoder (tahap 6) |
| Tahap 3→4 | Hanya `b` yang mengalir; tidak ada jalur gradien ke predictor, sementara panah loss menunjuk ke tahap 3 (seolah-olah ℒ_forecast melatih batas) | Jalur gradien ditulis di kotak objective: ŷ → token → e_n → d → u |
| Tahap 4 | `A ∈ {0,1}^{N×L}` dan `x_p ∈ ℝ^{P_max×N}` dengan N berbeda per sampel, sehingga dimensi tensor batch tidak terdefinisi. Masked pooling ambigu. | N tetap, `x_p ∈ ℝ^{N×P_r}`, resampling eksplisit |
| Tahap 6 | Label masuk `Z ∈ ℝ^{D×N_max}` *sebelum* "Pad to N_max", sehingga urutannya salah | Decoder berbasis query, tanpa padding |
| Tahap 5 | Position embedding berbasis indeks | Time PE kontinu (pusat c_n) + duration |
| Routing | Panah `b` (x=600) masuk ke dalam kotak tahap 4 lalu berbelok ke dalam. Label berada di dalam area tahap lain. | Jalur lewat celah antar-baris dengan label sendiri |
| Objective | ℒ_budget dan ℒ_boundary tidak didefinisikan secara matematis | Setiap suku didefinisikan |
| Gambar simple | Tidak ada training objective atau kovariat masa depan. RevIN diterapkan juga ke eksogen. | Notasi + objective + tiga aliran input |
| Slide 4 (Metode) | Diagram "Exogenous-Aware Adaptive PatchTST Backbone" hanya menerima histori | Ditambah input future-known |

---

## 5. Evaluasi Dataset (SolarMagix, Daskalov & Zdravevski, 2026)

### 5.1 Fakta terverifikasi
Sumber: Mendeley Data API, DOI 10.17632/4zgsckxpdy.2, lisensi CC BY 4.0.
- 13 file, termasuk `hourly_pv_weather_station.csv` (4,1 MB), `hourly_pv_weather_inverter.csv` (25,6 MB), `energy_production_hourly_{station,inverter}.csv`, `stations.csv`, `devices.csv`, `inverter_state_*.csv`, dan file mentah FusionSolar/Solis (65–100 MB).
- Station view **13.193 baris**, inverter view **88.285 baris**, telemetry **>1,2 juta baris**.
- Artikel Data in Brief dan isi file tidak dapat diunduh otomatis (403 / Cloudflare challenge). Cakupan per stasiun **perlu dicek manual** (skrip di §5.4).

### 5.2 Hitungan kecukupan

Periode 27 Jun 2024 – 1 Jun 2025 ≈ 340 hari ≈ **8.160 jam per seri** jika lengkap.

| Level | Seri | Baris/seri | Window (L=168, T=24, stride 1) | Window train (70%) | Hari-seri unik (24 jam) |
|---|---|---|---|---|---|
| Stasiun | 7 | ≈ 1.885 | ≈ 11.900 | ≈ 8.300 | ≈ 550 |
| Inverter | 50 | ≈ 1.766 | ≈ 78.700 | ≈ 55.100 | ≈ 3.680 |

**1.885 baris per stasiun jauh di bawah 8.160 jam.** Artinya data hanya berisi jam produksi (siang) dan/atau cakupan antar-stasiun tidak seragam (ada stasiun yang mulai belakangan atau punya celah). Ini harus dipastikan dulu, karena window dengan L=168 butuh deret yang kontinu.

| Konfigurasi | Parameter (T=24) | Parameter (T=168) |
|---|---|---|
| Desain awal, default PatchTST (D=128, 3 lapis, F=256, D_b=64, flatten head) | ≈ 0,61 M | ≈ 1,39 M (L=336: 2,30 M) |
| **Desain perbaikan, kompak** (D=64, N_e=2, N_d=1, 4 head, D_b=32, N=14, P_r=12) | **≈ 0,172 M** | **≈ 0,177 M** |

Sebagai acuan, PatchTST (Nie dkk., 2023) mengecilkan model untuk dataset kecil seperti ETTh1 (17.420 jam × 7 kanal) menjadi D=16 dan 4 head. Dataset per stasiun di sini bahkan lebih pendek dari ETTh1.

### 5.3 Rekomendasi level data

**Latih di level inverter sebagai model global, lalu evaluasi di level inverter dan stasiun.**
- 50 seri memberi window ±7× lebih banyak, dan variasi kapasitas, orientasi, serta merek (Huawei/Solis) membantu regularisasi.
- Ramalan inverter dijumlahkan menjadi ramalan stasiun, lalu dibandingkan dengan model yang dilatih langsung di level stasiun (eksperimen tambahan).

**Catatan wajib:**
1. Inverter dalam satu stasiun berbagi cuaca yang sama, jadi sampelnya berkorelasi. Informasi cuaca efektif tetap sekitar 7 lokasi. Split harus **berdasarkan waktu dengan cutoff yang sama untuk semua inverter** agar tidak bocor.
2. Bersihkan *outage*/fault memakai `inverter_state_*.csv`. Dataset ini juga dibuat untuk deteksi anomali, sehingga ada nol produksi yang **tidak dijelaskan cuaca**. Cara menanganinya: mask di loss, atau buang window yang terdampak.
3. Data < 1 tahun berarti siklus musiman tidak lengkap (misalnya train Jul–Feb lalu test Apr–Mei). Gunakan **rolling-origin evaluation** (beberapa fold), dan pertimbangkan target **clear-sky index** P/P_clearsky.
4. Cuaca Open-Meteo di dataset kemungkinan berupa data historis/observasi, bukan ramalan. Untuk `X^(f)` yang jujur, ambil arsip ramalan dari **Open-Meteo Historical Forecast API** pada koordinat stasiun. Jika cuaca observasi dipakai sebagai "ramalan sempurna", sebut secara eksplisit sebagai **batas atas (oracle)**.
5. "Long-term" untuk PV realistisnya T ∈ {24, 48, 96, 168} jam, karena NWP umumnya ≤ 16 hari.

### 5.4 Skrip cek cakupan (jalankan setelah mengunduh manual dari Mendeley)

```python
import pandas as pd
df = pd.read_csv("hourly_pv_weather_station.csv")
print(df.columns.tolist())
ts = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()][0]
sid = [c for c in df.columns if "station" in c.lower()][0]
df[ts] = pd.to_datetime(df[ts])
g = df.groupby(sid)[ts]
cov = pd.DataFrame({"start": g.min(), "end": g.max(), "rows": g.size()})
cov["expected_hours"] = ((cov.end - cov.start).dt.total_seconds() / 3600 + 1).astype(int)
cov["coverage"] = cov.rows / cov.expected_hours
cov["night_rows"] = df[df[ts].dt.hour.isin([0, 1, 2, 3, 22, 23])].groupby(sid).size()
print(cov)
```

### 5.5 Dataset pendamping (disarankan untuk generalisasi dan klaim "global")

| Dataset | Isi | Kegunaan |
|---|---|---|
| **State Grid Renewable Generation Forecasting** (Chen & Xu, *Scientific Data* 2022, DOI 10.1038/s41597-022-01696-6) | 8 PV station (+6 wind), 2019–2020, 15 menit, cuaca + daya; Figshare/GitHub | **Pilihan utama dataset kedua**: 2 tahun penuh, musim lengkap, ±70 rb titik per stasiun |
| **PVOD** (Yao dkk., *Solar Energy* 230, 2021) | 10 PV station di Hebei, **NWP (WRF)** + pengukuran lokal (LMD) | Satu-satunya yang punya **NWP asli** untuk menguji jalur `X^(f)`; datanya juga relatif pendek |
| **GEFCom2014 Solar** (Hong dkk., *IJF* 2016) | 3 solar farm, per jam, ±2 tahun, 12 variabel NWP ECMWF | Benchmark klasik dengan NWP |

---

## 6. Desain Eksperimen yang Disarankan

**Baseline:**
- Smart persistence (clear-sky)
- LightGBM/XGBoost dengan fitur cuaca. Baseline ini sangat kuat untuk PV, jadi **wajib**.
- DLinear, PatchTST (patch seragam yang **di-tuning**), iTransformer, **TimeXer** (Wang dkk., NeurIPS 2024; pembanding eksogen terdekat), TFT
- Adaptive patching: HDMixer (Huang dkk., AAAI 2024; *length-extendable patcher*), dan EntroPE jika kodenya tersedia

**Ablasi:**

| ID | Varian |
|---|---|
| A0 | PatchTST seragam (u ≡ 0, tanpa eksogen) |
| A1 | + patch-aligned exogenous fusion (patch tetap) |
| A2 | + horizon decoder dengan `X^(f)` |
| A3 | + batas adaptif **tanpa** conditioning eksogen |
| A4 | Model penuh |
| A5 | Varian Gumbel/STE (desain awal yang diperbaiki jalur gradiennya) |
| A6 | Sweep `a` dan λ2 (berapa banyak redistribusi) |

**Metrik dan uji:**
- nMAE dan nRMSE (dinormalisasi kWp), *skill score* vs smart persistence, metrik khusus jam siang
- **Uji Diebold–Mariano** antar-model, ≥ 3 seed, rolling-origin

**Hyperparameter awal:**

| Parameter | Nilai |
|---|---|
| L | 168 |
| T | {24, 48, 168} |
| N | 14 |
| a | 1 (ℓ ∈ [6, 24]) |
| P_r | 12 |
| P_out | 6 (T ≤ 48) / 12 |
| D / D_b | 64 / 32 |
| N_e / N_d | 2 / 1 |
| dropout | 0,2 |
| optimizer | AdamW, lr 1e-3, wd 1e-4 |
| λ1, λ2 | 1e-3 (di-tuning) |

**Positioning kontribusi (disarankan):**
1. Batas patch monoton yang dapat diturunkan, dikondisikan oleh eksogen, dengan jaminan panjang dan *nesting* PatchTST.
2. Fusi eksogen sejajar per patch + decoder kovariat masa depan untuk PV.
3. Analisis kapan batas adaptif membantu, misalnya per kondisi cerah vs berawan. Ini jujur terhadap temuan Zucchi dkk. (2026).

---

## Referensi utama
- Nie dkk. (2023). *A Time Series is Worth 64 Words* (PatchTST). ICLR.
- Wang dkk. (2024). *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*. NeurIPS.
- Lim dkk. (2021). *Temporal Fusion Transformers*. IJF.
- Huang dkk. (2024). *HDMixer: Hierarchical Dependency with Extendable Patch*. AAAI. https://ojs.aaai.org/index.php/AAAI/article/view/29155
- Zucchi dkk. (2026). *Adaptive Patching Is Harder Than It Looks For Time-Series Forecasting*. arXiv:2606.04074.
- Kim dkk. (2022). *RevIN*. ICLR. · Jaderberg dkk. (2015). *Spatial Transformer Networks*. NeurIPS.
- Chen & Xu (2022). *Solar and wind power data from the Chinese State Grid…*. Scientific Data. https://www.nature.com/articles/s41597-022-01696-6
- Yao dkk. (2021). *PVOD*. Solar Energy 230. https://research-collection.ethz.ch/handle/20.500.11850/515012
- Daskalov & Zdravevski (2026). SolarMagix. Data in Brief. https://data.mendeley.com/datasets/4zgsckxpdy/2
